"""Copy-compatible exact electron batches at the shared host transport boundary."""

from contextlib import nullcontext

import numpy as np

from ..._native_cpu import load_native_cpu
from ..._util.env import env_value
from ..realization import _FERRITE_COPY_CORE, required_transport_implementation
from . import _jit_cutoff_bound as cutoff_bound
from ._footprint import FOOTPRINT_CYLINDER
from ._host_array_claims import active_transport_reservation, host_array_claims
from ._host_reservations import ReservationInvariantError
from .cone_split import EXIT_CONE_SPLIT
from .mixed_elastic import SOFT_MOMENT_COEFFICIENTS


def selected_core(t):
    """Select the explicit Ferrite pilot within the scoped shell/BremsLib mode."""
    implementation = required_transport_implementation()
    forced = implementation == _FERRITE_COPY_CORE
    if not forced and (implementation is not None or env_value("PYRITE_FERRITE_TRANSPORT") != "1"):
        return None
    if (
        t.inputs.groove is not None
        or t.transport_lut is not None
        or t.controls.transport_core != "per-electron"
        or t.controls.footprint == FOOTPRINT_CYLINDER
        or t.inputs.elastic_model not in _ELASTIC_CODES
        or t.inputs.energy_model != "midpoint"
        or not t.controls.shell_mode
        or not t.controls.radiative_mode
        or t.shell_tables.projectile != "electron"
        or not t.sbethe_group[0]
    ):
        if forced:
            raise ValueError(
                "Ferrite transport realization requires exact ungrooved midpoint transport "
                "with electron SBETHE shell stopping and coupled BremsLib"
            )
        return None
    split = "cone" if t.inputs._cone_split is not None else None
    split = "mixed" if t.inputs.mixed_elastic is not None else split
    return _bind_core(load_native_cpu(force=True), t.sec_on, t.inputs.elastic_model, split)


def _bind_core(native, secondaries, elastic_model="elsepa", split=None):
    """Bind the native launch; ``split`` names the core's shared optional argument.

    Mixed elastic transport and detector-cone splitting exclude each other and
    arrive as the same trailing core argument (``"mixed"`` or ``"cone"``).
    """
    launch = getattr(native, "transport_electron_batch", None)
    if not callable(launch):
        raise RuntimeError("Ferrite transport requires a wheel with transport_electron_batch.")
    if elastic_model not in getattr(native, "transport_electron_elastic_models", ("elsepa",)):
        raise RuntimeError(
            f"Ferrite transport requires a wheel with elastic_model={elastic_model!r} support."
        )
    flags = {"mixed": "transport_electron_mixed_elastic", "cone": "transport_electron_cone_split"}
    if split is not None and getattr(native, flags[split], False) is not True:
        support = {"mixed": "mixed elastic", "cone": "detector-cone splitting"}[split]
        raise RuntimeError(f"Ferrite transport requires a wheel with {support} support.")
    owned = env_value("PYRITE_FERRITE_TRANSPORT_OWNED")
    if owned == "accounted":
        layout = getattr(native, "electron_scratch_row_bytes", None)
        if not callable(layout):
            raise RuntimeError("Accounted Ferrite columns require a wheel with native row layout.")
        return _make_core(
            launch, owned_secondaries=secondaries, owned_row_bytes=layout(), split=split
        )
    if owned == "1":
        if active_transport_reservation() is not None:
            raise ReservationInvariantError(
                "Ferrite owned-column qualification requires an unreserved CPU caller"
            )
        return _make_core(launch, owned_secondaries=secondaries, split=split)
    return _make_core(launch, split=split)


_ELASTIC_CODES = {"sr": 0, "mott": 1, "elsepa": 2}


def _analytic_layers(code, materials, mott, nel):
    """Per-element analytic SR/Mott inputs in the Numba core's operation order."""
    sr_numer, mott_numer, denom1, denom2, joy = materials[6:11]
    has_table, start, length, log_e, log_alpha = mott[:5]

    def element(layer, i):
        J = float(joy[layer][i])
        if code == 0:
            # ``_sr_stage_rate_over_joy``: numer/J, zero for a padded J.
            staged = float(sr_numer[layer][i]) / J if J > 0.0 else 0.0
            return 0, (staged, J, 0.0, 0.0), None
        table = None
        if has_table[layer, i]:
            rows = slice(start[layer, i], start[layer, i] + length[layer, i])
            table = (log_e[rows].tolist(), log_alpha[rows].tolist())
        coefficients = (
            float(mott_numer[layer][i]),
            float(denom1[layer][i]),
            float(denom2[layer][i]),
            J,
        )
        return 1, coefficients, table

    return [[element(layer, i) for i in range(n)] for layer, n in enumerate(nel)]


def _mixed_layers(mixed, mott, nel):
    """Per-element slices of :func:`.mixed_elastic.mixed_core_args` tables."""
    c2, limits, (hard, first, second) = mixed
    _, start, count = mott[5:8]
    width = SOFT_MOMENT_COEFFICIENTS

    def element(offset, length):
        cubics = slice(width * offset, width * (offset + length))
        return hard[offset : offset + length], first[cubics], second[cubics]

    return float(c2), [
        (float(limits[layer]), [element(start[layer, el], count[layer, el]) for el in range(n)])
        for layer, n in enumerate(nel)
    ]


def _elastic_layers(mott, nel):
    _, start, count, energy, rate, cdf, pdf, mu, guide = mott[5:]

    def element(offset, length):
        rows = slice(offset, offset + length)
        return energy[rows], rate[rows], cdf[rows], pdf[rows], guide[rows]

    return mu, [
        [element(start[layer, el], count[layer, el]) for el in range(n)]
        for layer, n in enumerate(nel)
    ]


def _shell_layers(args):
    _, cutoff, count, energy, hard_rate, omega2, n_channels, rates, *channels = args
    return [
        (
            cutoff,
            energy[i, :nodes],
            hard_rate[i, :nodes],
            omega2[i, :nodes],
            (rates[i, : n_channels[i]], *(column[i, : n_channels[i]] for column in channels)),
        )
        for i, nodes in enumerate(count)
    ]


def _radiative_layers(args):
    _, _, nel, n_incident, z, density, incident, nominal, top, sdcs, _ = args

    def element(layer, element):
        rows = slice(0, n_incident[layer, element])
        return (
            z[layer, element],
            density[layer, element],
            (
                incident[layer, element, rows],
                nominal[layer, element],
                top[layer, element, rows],
                sdcs[layer, element, rows],
            ),
        )

    return [[element(layer, el) for el in range(count)] for layer, count in enumerate(nel)]


def _layers(stack, materials, mott, shell, radiative, analytic):
    _, _, _, _, _, _, nel, tops, bottoms = stack
    _, n_stop, log_e, log_s = materials[-4:]
    if analytic:
        mu, elastic = np.zeros(2), [[] for _ in nel]
    else:
        mu, elastic = _elastic_layers(mott, nel)
    shell_layers = _shell_layers(shell)
    radiative_layers = _radiative_layers(radiative)
    layers = [
        (
            (tops[i], bottoms[i]),
            (log_e[i, :nodes], log_s[i, :nodes]),
            elastic[i],
            shell_layers[i],
            radiative_layers[i],
        )
        for i, nodes in enumerate(n_stop)
    ]
    return layers, mu


def _bounds(materials, cutoffs, radiative, straggle):
    if straggle:
        return None
    nel, plasma = radiative[2], radiative[-1]
    if plasma.size == nel.size:  # No node-maximum proof for exact quadrature.
        return None
    enabled, counts, _, log_stopping = materials[-4:]
    bound = np.zeros(nel.size)
    eligible = cutoff_bound.sbethe_cutoff_bound(bound, enabled, counts, log_stopping)
    eligible = cutoff_bound.add_soft_moment_bound(eligible, bound, nel, plasma, cutoffs)
    return bound if cutoff_bound.widen_cutoff_bound(eligible, bound) else None


def _native_array_bytes(args):
    """Upper bound for copied numeric inputs, without charging shared array views."""
    return sum(array.nbytes for array in args if isinstance(array, np.ndarray))


def _copy_launch_bytes(run, materials, mott, shell, radiative, *, bytes_per_slot=512, mixed=None):
    _, count, capacity, _ = run
    tables = (materials[-3:], mott[6:], shell[2:], radiative[2:])
    if mixed is not None:
        tables += ((mixed[1], *mixed[2]),)
    table_bytes = sum(_native_array_bytes(args) for args in tables)
    # Copied data, layer/member descriptors and one lane of interpolation scratch.
    # Staging includes native rows plus the corresponding compatibility columns.
    model_overhead = 2048 * (mott[5].size + radiative[4].size + radiative[2].size)
    return 2 * table_bytes + model_overhead + count * (512 + bytes_per_slot * capacity)


def _apply(native_rows, native_state, destination, state, status, straggling, indices):
    try:
        slot = native_rows[0]
        for target, source in zip(destination, native_rows[1:], strict=True):
            if target.size:
                target[slot] = source
        _apply_state(native_state, state, status, straggling, indices)
    finally:
        # A failing copy can preserve its traceback past the reservation's scope.
        native_rows = native_state = slot = source = None


def _apply_state(native_state, state, status, straggling, indices):
    try:
        counts, exits, positions, directions, energies, clocks, losses = native_state
        status[0][:], status[1][:] = counts, exits
        state[2][indices], state[3][indices] = positions, directions
        state[4][indices], state[1][indices] = energies, clocks
        if straggling[0]:
            straggling[1][indices] = losses
    finally:
        # A failing copy can preserve its traceback past the reservation's scope.
        native_state = None
        counts = exits = positions = directions = energies = clocks = losses = None


def _return_columns(native_rows, native_state, _destination, state, status, straggling, indices):
    try:
        _apply_state(native_state, state, status, straggling, indices)
        return native_rows[1:]
    finally:
        native_rows = native_state = None


def _allocate_columns(rows, secondaries):
    from .batching import _scratch_columns, _scratch_row_bytes

    size = rows * _scratch_row_bytes(True, True, True, secondaries)
    with host_array_claims(size, "Ferrite retained transport columns") as track:
        # The native binding borrows fully initialized, owning NumPy arrays.
        def allocate(shape, dtype):
            return track(np.zeros(shape, dtype=dtype))

        return _scratch_columns(np, rows, 1, True, True, True, secondaries, allocate)


class _OwnedColumnsLaunch:
    """Signal that this launch returns compact host columns instead of using scratch."""

    _ferrite_owned_columns = True

    def __init__(self, launch):
        self._launch = launch

    def __call__(self, *args):
        return self._launch(*args)


def _cone_input(args):
    """Native ``cone_split`` input from :meth:`.ConeSplit` core arguments."""
    nx, ny, nz, cos_c, sin_c, policy, keys, cap = args[:8]
    return (nx, ny, nz), cos_c, sin_c, tuple(float(v) for v in policy), int(cap), keys


def _scatter_copies(args, copies, exits, start):
    """Write native copies into the per-electron slots the Numba core fills."""
    cap, count, killed, pos, direction, energy, clock, weight, flight = args[7:]
    made, lane, slot, *columns = copies
    electrons = slice(start, start + made.size)
    count[electrons], killed[electrons] = made, exits == EXIT_CONE_SPLIT
    rows = (start + lane) * int(cap) + slot
    for target, column in zip(
        (pos, direction, energy, clock, weight, flight), columns, strict=True
    ):
        target[rows] = column


def _make_core(native, *, owned_secondaries=None, owned_row_bytes=None, split=None):
    deliver = _apply if owned_secondaries is None else _return_columns
    allocation = {} if owned_row_bytes is None else {"allocate_output": _allocate_columns}

    def launch(
        run,
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        status,
        straggling,
        shell,
        radiative,
        split_args=None,
    ):
        start, count, capacity, keys = run
        mixed = split_args if split == "mixed" else None
        secondaries = segments[14].shape[0] != 0 if owned_secondaries is None else owned_secondaries
        limits = (control[0], control[4], secondaries, straggling[0])
        reservation = active_transport_reservation()
        if reservation is None:
            claim = nullcontext()
        elif owned_row_bytes is not None:
            scratch_run = (start, count, min(capacity, int(control[0])), keys)
            claim = reservation.temporary(
                _copy_launch_bytes(
                    scratch_run,
                    materials,
                    mott,
                    shell,
                    radiative,
                    bytes_per_slot=owned_row_bytes,
                    mixed=mixed,
                ),
                "Ferrite owned launch scratch",
            )
        else:
            claim = reservation.temporary(
                _copy_launch_bytes(run, materials, mott, shell, radiative, mixed=mixed),
                "Ferrite compatibility launch copies",
            )
        with claim:
            code = int(control[2])
            layers, mu = _layers(geometry, materials, mott, shell, radiative, code != 2)
            elastic = {}
            if code != 2:
                elastic["analytic_elastic"] = _analytic_layers(code, materials, mott, geometry[6])
            if mixed is not None:
                elastic["mixed_elastic"] = _mixed_layers(mixed, mott, geometry[6])
            if split == "cone" and split_args is not None:
                elastic["cone_split"] = _cone_input(split_args)
            bound = _bounds(materials, state[-1], radiative, straggling[0])
            footprint = geometry[4:6] if geometry[3] else None
            native_rows, native_state, *copies = native(
                (start, count, capacity),
                limits,
                ((keys, shell[0], radiative[0]), *state),
                layers,
                geometry[1],
                footprint,
                mu,
                (radiative[1], radiative[-1]),
                bound,
                **allocation,
                **elastic,
            )
            if copies:
                _scatter_copies(split_args, copies[0], native_state[1], start)
                copies = None
            try:
                return deliver(
                    native_rows,
                    native_state,
                    segments,
                    state,
                    status,
                    straggling,
                    slice(start, start + count),
                )
            finally:
                # A failing copy can preserve its traceback past the reservation's scope.
                native_rows = native_state = None

    return launch if owned_secondaries is None else _OwnedColumnsLaunch(launch)
