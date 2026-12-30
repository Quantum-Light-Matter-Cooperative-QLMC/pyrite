"""Opt-in, fixed-history BremsLib omission certificates (#1570/#1939).

The certificate is collected inside the existing pruning call. CUDA and HIP
keep piece weights, brackets, histograms and envelopes on device; only the
small final spectrum is read back. This is an audit experiment, not an
automatic pruning policy or a population/statistical error certificate.

Validation: absorption-pruning-escape-bound
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class CertificateRefused(RuntimeError):
    """The requested omission certificate is outside its validated domain."""


def _coarsening(value):
    if len(value) != 2 or any(type(n) is not int or not 1 <= n <= 64 for n in value):
        raise ValueError("certificate coarsening must be two integers in [1, 64]")
    return tuple(value)


def _gamma(operations):
    # eps (rather than half-eps) also covers the calculation of this guard.
    error = operations * np.finfo(np.float64).eps
    if error >= 0.125:
        raise CertificateRefused("certificate accumulation exceeds its rounding domain")
    return np.nextafter(error / (1.0 - error), np.inf)


def _guards(count, cells, layers):
    depth_divisor = np.nextafter(1.0 + _gamma(2 * layers + 2), np.inf)
    padding = np.nextafter((1.0 + 1e-12) / (1.0 - _gamma(4 * count + 8 * cells + 128)), np.inf)
    return depth_divisor, padding


@dataclass(frozen=True, slots=True)
class _EnvelopeTable:
    maxima: Any
    inner: Any
    invalid: Any
    angle_groups: int
    coarsen: tuple[int, int]


def _table_axes(staged):
    from ..._bremslib_table import STAGED_RATIO_COUNT

    rows, angles, knots = staged.scaled_ddcs_mb_sr.shape
    axes = (
        staged.log_incident_energy,
        staged.theta_rad,
        staged.inner_reduced_energy,
        staged.top_reduced_energy,
        staged.nominal_reduced_energy,
    )
    sizes = rows, angles, knots - 2, rows, knots
    if knots != STAGED_RATIO_COUNT or any(
        axis.shape != (size,) or np.dtype(axis.dtype) != np.dtype(np.float64)
        for axis, size in zip(axes, sizes, strict=True)
    ):
        raise CertificateRefused("certificate table axes do not match FP64 staged nodes")
    return axes


def _host_axes_valid(axes):
    logs, angles, inner, top, nominal = axes
    ordered = all(
        np.all(np.isfinite(a)) and np.all(np.diff(a) > 0) for a in (logs, angles, nominal)
    )
    return (
        ordered
        and np.array_equal(inner, nominal[1:-1])
        and nominal[0] == 0
        and nominal[-1] == 1
        and np.all(np.isfinite(top) & (top > inner[-1]) & (top <= 1))
    )


def _prepare_table(staged, coarsen, xp):
    """Cache only the exact staged snapshot, whose case lifetime is immutable."""
    from ..._device_constants import case_constant

    values = staged.scaled_ddcs_mb_sr
    if np.dtype(values.dtype) != np.dtype(np.float64):
        raise CertificateRefused("certificate requires FP64 staged DDCS")
    if values.ndim != 3 or min(values.shape) < 2:
        raise CertificateRefused("certificate requires a complete DDCS table")
    axes = _table_axes(staged)
    device = int(xp.cuda.Device().id) if xp.__name__ == "cupy" else None

    def build():
        if xp.__name__ == "cupy":
            from ._brem_certificate_kernels import device_table

            maxima, invalid = device_table(xp.ascontiguousarray(values), coarsen, axes, xp)
        else:
            maxima, invalid = _host_table(values, coarsen)
            invalid[0] |= not _host_axes_valid(axes)
        return _EnvelopeTable(
            maxima,
            xp.ascontiguousarray(staged.inner_reduced_energy, dtype=xp.float64),
            invalid,
            (values.shape[1] - 2) // coarsen[1] + 1,
            coarsen,
        )

    return case_constant(
        "brem-absorption-envelope",
        (values, *axes, xp),
        (coarsen, device, values.shape, values.dtype.str),
        build,
    )


def _host_table(values, coarsen):
    rows, angles, knots = values.shape
    corners = []
    for r in range(0, rows - 1, coarsen[0]):
        for a in range(0, angles - 1, coarsen[1]):
            corners.append(values[r : r + coarsen[0] + 1, a : a + coarsen[1] + 1].max(axis=(0, 1)))
    corners = np.asarray(corners)
    maxima = np.zeros((len(corners), knots, knots))
    for lo in range(knots):
        maxima[:, lo, lo:] = np.maximum.accumulate(corners[:, lo:], axis=1)
    invalid = np.array([not np.all(np.isfinite(values) & (values >= 0))], dtype=np.int32)
    return maxima, invalid


def _transmission_upper(depth):
    """Outward positive Taylor bound, including deep-transmission underflow."""
    x = np.minimum(depth, 700.0)
    ln2_hi = float.fromhex("0x1.62e42fefa39f0p-1")
    n = np.ceil(x / ln2_hi).astype(np.int64)
    r = np.maximum(0.0, np.nextafter(np.nextafter(n * ln2_hi, np.inf) - x, np.inf))
    term, total = np.ones_like(r), np.ones_like(r)
    for j in range(1, 17):
        term = np.nextafter(np.nextafter(term * r, np.inf) / j, np.inf)
        total = np.nextafter(total + term, np.inf)
    result = np.ldexp(np.nextafter(total + 8.5e-15, np.inf), -n)
    return np.where(r <= 1.0, result, np.inf)


def _host_envelope(table, energy, cosine, length, keep, depth, row, angle, grid, guards):
    cells, knots = table.maxima.shape[:2]
    dropped = ~keep
    t, w, d = energy[dropped] * 1000.0, length[dropped], depth[dropped]
    # Normal reciprocals keep division/product bracket padding within its
    # rounding domain. Subnormal reciprocals need a different interval proof.
    valid = (
        np.isfinite(t)
        & (t >= 1e-30)
        & (t <= 1.0 / np.finfo(np.float64).tiny)
        & np.isfinite(w)
        & (w >= 0)
        & np.isfinite(d)
        & (d >= 0)
    )
    if table.invalid.any() or not (valid.all() and np.isfinite(cosine[dropped]).all()):
        return np.full(grid.shape, np.inf)
    if not np.all(np.isfinite(grid) & (grid > 0)):
        return np.full(grid.shape, np.inf)
    key = (row[dropped] // table.coarsen[0]) * table.angle_groups + angle[dropped] // table.coarsen[
        1
    ]
    weight = np.zeros(cells)
    low, high = np.full(cells, np.inf), np.zeros(cells)
    positive = w > 0
    lower = np.maximum(0, np.nextafter(d[positive] / guards[0], -np.inf))
    terms = np.nextafter(w[positive] * _transmission_upper(lower), np.inf)
    np.add.at(weight, key[positive], terms)
    np.minimum.at(low, key[positive], np.nextafter(t[positive], 0))
    np.maximum.at(high, key[positive], np.nextafter(t[positive], np.inf))
    out = np.zeros(grid.shape)
    for c in np.flatnonzero(weight):
        lo = np.maximum(
            0, np.searchsorted(table.inner, np.nextafter(grid / high[c], 0), side="right") - 1
        )
        hi = np.minimum(
            knots - 1,
            np.searchsorted(table.inner, np.nextafter(grid / low[c], np.inf), side="right") + 2,
        )
        bound = table.maxima[c, lo, hi]
        term = np.where((grid <= high[c]) & (bound > 0), np.nextafter(weight[c] * bound, np.inf), 0)
        out += term
    return np.where(out > 0, np.nextafter(out * guards[1], np.inf), out)


def cell_envelope(
    staged,
    T_keV,
    cos_theta,
    length_ang,
    keep,
    depth,
    k_eV,
    *,
    coarsen=(16, 16),
    layer_count=1,
    xp=np,
    prepared=None,
    _scale=None,
    _out=None,
    _element=None,
):
    """Upper bound on dropped depth-weighted DDCS times length [mb Å/sr].

    Inputs are the scorer's FP64 piece coordinates, effective lengths and
    screening mask/depth. The actual incident-energy extrema are grouped
    using the scorer's own brackets. Infinite output refuses certification.
    It is not a bound on floating-point differences between two scorers.

    Validation: absorption-pruning-escape-bound
    """
    from .brem_bremslib import _angular_brackets

    coarsen = _coarsening(coarsen)
    if xp.__name__ not in {"numpy", "cupy"}:
        raise CertificateRefused("certificate supports NumPy and CUDA/HIP CuPy only")
    if type(layer_count) is not int or layer_count < 1:
        raise ValueError("layer_count must be positive")
    table = prepared if prepared is not None else _prepare_table(staged, coarsen, xp)
    energy, cosine, length, lower, grid = (
        xp.ascontiguousarray(a, dtype=xp.float64)
        for a in (T_keV, cos_theta, length_ang, depth, k_eV)
    )
    keep = xp.ascontiguousarray(keep, dtype=bool)
    if (
        energy.ndim != 1
        or any(a.shape != energy.shape for a in (cosine, length, lower, keep))
        or grid.ndim != 1
    ):
        raise ValueError("certificate needs one-dimensional paired piece arrays and photon axis")

    def brackets():
        _, available, row, _, angle, _ = _angular_brackets(staged, energy, cosine)
        return available, row, angle

    if _element is None:
        available, row, angle = brackets()
    else:
        from ._brem_block_setup import certificate_setup

        available, row, angle = certificate_setup(f"certificate_brackets:{_element}", brackets)
    lower = xp.where(available, lower, xp.nan)
    guards = _guards(int(energy.size), int(table.maxima.shape[0]), layer_count)
    if xp.__name__ == "cupy":
        from ._brem_certificate_kernels import device_envelope

        return device_envelope(
            table,
            energy,
            cosine,
            length,
            keep,
            lower,
            xp.ascontiguousarray(row, dtype=xp.int64),
            xp.ascontiguousarray(angle, dtype=xp.int64),
            grid,
            guards,
            xp,
            scale=_scale,
            out=_out,
        )
    result = _host_envelope(table, energy, cosine, length, keep, lower, row, angle, grid, guards)
    if _scale is not None:
        positive = (result > 0) & (_scale > 0)
        scaled = np.where(positive, np.nextafter(result * _scale, np.inf), 0)
        scaled = np.where(positive, np.nextafter(scaled / grid, np.inf), 0)
        result = np.where(np.isfinite(result), scaled, np.inf)
    if _out is not None:
        total = _out + result
        _out[:] = np.where(total > 0, np.nextafter(total, np.inf), total)
        return _out
    return result


def _normalization_scale(density, atomic_number, Ne):
    """Upper n Z² 1e-11 / Ne; the scorer's 4π factors cancel."""
    density, z = float(density), float(atomic_number)
    if not np.isfinite(density) or density < 0 or not np.isfinite(z) or z <= 0:
        raise CertificateRefused(
            "certificate requires finite nonnegative density and normalization"
        )
    scale = density
    for factor in (z, z, np.nextafter(1e-11, np.inf), 1.0 / float(Ne)):
        scale = np.nextafter(scale * np.nextafter(factor, np.inf), np.inf) if density else 0.0
    if not np.isfinite(scale):
        raise CertificateRefused("certificate normalization overflow")
    return scale


def _block_indices(grid, axis, expected):
    """Place each captured node once, including across material layers."""
    if expected is not None:
        if not np.array_equal(axis, grid[expected]):
            raise CertificateRefused("unexpected certificate partition")
        return expected
    indices = np.searchsorted(grid, axis)
    # Separate layers can add to the same nodes. Repeated indices within
    # one assignment would silently overwrite a contribution.
    if np.any(indices[1:] <= indices[:-1]):
        raise CertificateRefused("certificate block photon axis must be increasing")
    if np.any(indices >= grid.size) or not np.array_equal(grid[indices], axis):
        raise CertificateRefused("certificate photon axis does not match the scored grid")
    return indices


@dataclass(slots=True)
class BremCertificate:
    """One final scoring request's matched-sample bounds, never monitor moments."""

    coarsen: tuple[int, int]
    scope: str = "matched_sample"
    stats: dict[str, int] = field(
        default_factory=lambda: dict(calls=0, elements=0, pieces=0, table_builds=0)
    )
    _parts: list = field(default_factory=list)
    _tables: dict = field(default_factory=dict)
    _failure: str | None = None
    _expected_calls: int = 0

    def refuse(self, reason):
        self._failure = reason
        raise CertificateRefused(reason)

    def add(self, staged, covers, comp, energy, cosine, length, keep, depth, grid, layers, Ne, xp):
        if any(el not in staged or not covers.get(el, False) for el, _ in comp):
            self.refuse("certificate requires complete BremsLib coverage before pruning")
        self.stats["calls"] += 1
        self.stats["pieces"] += int(energy.size)
        out = xp.zeros(grid.size, dtype=xp.float64)
        for el, density in comp:
            table = staged[el]
            key = (id(table.scaled_ddcs_mb_sr), *(id(a) for a in _table_axes(table)))
            if key not in self._tables:
                self._tables[key] = (table, _prepare_table(table, self.coarsen, xp))
                self.stats["table_builds"] += 1
            cell_envelope(
                table,
                energy,
                cosine,
                length,
                keep,
                depth,
                grid,
                coarsen=self.coarsen,
                layer_count=layers,
                xp=xp,
                prepared=self._tables[key][1],
                _scale=_normalization_scale(density, table.table.atomic_number, Ne),
                _out=out,
                _element=el,
            )
            self.stats["elements"] += 1
        self._parts.append((grid, out, xp))

    def spectrum(self, energy_eV, *, partition_stops=None):
        """Read back only completed node bounds and assemble blocks/layers.

        Call after the associated score, within the benchmark timing boundary.
        A missing capture or mismatched axis is never treated as a zero bound.
        When checking a single material, require each successive population
        block to cover the same ordered and disjoint photon partition.
        """
        if self._failure or not self._parts:
            raise CertificateRefused(self._failure or "no admitted pruning call was captured")
        if len(self._parts) != self._expected_calls:
            raise CertificateRefused("certificate is missing one or more scoring calls")
        grid = np.asarray(energy_eV, dtype=np.float64)
        if (
            grid.ndim != 1
            or not grid.size
            or not np.all(np.isfinite(grid) & (grid > 0))
            or np.any(np.diff(grid) <= 0)
        ):
            raise CertificateRefused("certificate axis must be finite, positive and increasing")
        out, seen = np.zeros_like(grid), np.zeros(grid.size, dtype=bool)
        expected = ()
        if partition_stops is not None:
            from ._brem_block_setup import partition_slices

            try:
                expected = partition_slices(grid.size, grid.size, partition_stops)
            except ValueError as error:
                raise CertificateRefused(str(error)) from error
            if len(self._parts) % len(expected):
                raise CertificateRefused("incomplete certificate partition")
        for i, (axis, values, xp) in enumerate(self._parts):
            host = (
                xp.asnumpy(xp.stack((axis, values)))
                if xp.__name__ == "cupy"
                else np.stack((axis, values))
            )
            block = expected[i % len(expected)] if expected else None
            indices = _block_indices(grid, host[0], block)
            if not np.all(np.isfinite(host[1]) & (host[1] >= 0)):
                raise CertificateRefused("nonfinite or invalid certificate source/domain")
            seen[indices] = True
            total = out[indices] + host[1]
            out[indices] = np.where(total > 0, np.nextafter(total, np.inf), 0)
        if not seen.all():
            raise CertificateRefused("certificate is missing scored photon blocks")
        return out


_ACTIVE: ContextVar[BremCertificate | None] = ContextVar(
    "brem_absorption_certificate", default=None
)


@contextmanager
def brem_certificate_scope(*, coarsen=(16, 16)):
    """Collect experimental omission bounds for one final, positive continuum."""
    result = BremCertificate(_coarsening(coarsen))
    token = _ACTIVE.set(result)
    try:
        yield result
    except Exception:
        result._failure = "certificate scope aborted; partial bounds are unusable"
        raise
    finally:
        _ACTIVE.reset(token)


def prepare_capture(segments, rows, energy, length, n_hat, comp, options, xp):
    """Build a lazy capture; normal scoring performs no additional array work."""
    collector = _ACTIVE.get()
    if collector is None:
        return None
    model, weights, shares, Ne = options
    if model != "bremslib" or weights is not None or shares:
        collector.refuse("certificate supports only the final atomic BremsLib spectrum")
    if segments.get("_brem_certificate_partition") == "soft-hard":
        collector.refuse("certificate excludes the soft/hard event partition")
    if segments.get("channeling_flux") is not None:
        collector.refuse("channeling flux needs a separately qualified certificate")
    if segments.get("cone_split") is not None:
        collector.refuse("cone splitting needs a separately qualified certificate")
    if np.dtype(energy.dtype) != np.dtype(np.float64) or not np.isfinite(Ne) or Ne <= 0:
        collector.refuse("certificate requires FP64 rows and positive normalization")
    collector._expected_calls += 1

    def piece_inputs(owner, fraction):
        directions = xp.asarray(segments["v_hat"], dtype=xp.float64)[rows][owner]
        nx, ny, nz = np.asarray(n_hat, dtype=np.float64).tolist()
        cosine = directions[:, 0] * nx + directions[:, 1] * ny + directions[:, 2] * nz
        effective = length[owner] * fraction
        # Effective source length is a positive product; preserve its upper ulp.
        effective = xp.where(
            (length[owner] > 0) & (fraction > 0), xp.nextafter(effective, xp.inf), effective
        )
        valid = (
            xp.isfinite(length[owner])
            & (length[owner] >= 0)
            & xp.isfinite(fraction)
            & (fraction >= 0)
        )
        effective = xp.where(valid, effective, xp.nan)
        return energy[owner], cosine, effective

    def capture(staged, covers, owner, fraction, keep, depth, layers, *, grid):
        from ._brem_block_setup import certificate_setup

        # Geometry and coverage already share the same sweep lifetime. Keep
        # the mask, optical depth and photon grid local to the current block.
        inputs = certificate_setup("certificate_pieces", lambda: piece_inputs(owner, fraction))
        collector.add(
            staged,
            covers,
            comp,
            *inputs,
            keep,
            depth,
            grid,
            layers,
            Ne,
            xp,
        )

    return capture


def refuse_partition():
    """Reject alternate coupled estimators even on their early-zero paths."""
    refuse_certificate("certificate excludes the soft/hard event partition")


def refuse_certificate(reason):
    """Outer adapters reject unsupported weighting before removing provenance."""
    collector = _ACTIVE.get()
    if collector is not None:
        collector.refuse(reason)
