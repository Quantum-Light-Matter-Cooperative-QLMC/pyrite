"""Same-machine bit parity for the fused CPU CXR block kernels.

Compares the two fused ``pyrite._native`` block kernels of the batched CXR line
scorer — ``spectrum_host_in_medium_kinematics`` (the in-medium resonance root
of ``cxr/_kernels.py::_in_medium_kinematics``) and
``spectrum_host_line_amplitudes`` (the two-polarization line amplitude of
``cxr/_batched.py::_line_amplitudes``) — with their NumPy reference loops bit
for bit on fixed-seed random and adversarial inputs: out-of-range and NaN
resonance energies, unsettled fixed-point rows, ``grad2`` present and absent,
``v_dot_grad`` omitted (the bulk default), every broadcast layout (``(nb, N_g)``
blocks, ``(nb, 1)`` columns, ``(1, N_g)`` rows, 1-D rows, scalars), with and
without the PXR/CBS components, and real blocks captured from the photon audit
case, whose full spectra are also checked bit-identical across backends.
Selector tests spy the dispatch: the fused kernels run under
``PYRITE_KERNEL_BACKEND=rust`` on the NumPy backend (with ``threads=numba``'s
count) and not under ``numba`` or on a non-float64 input, which keeps the
reference. ``threads=1`` against 4 is bit-identical, and malformed inputs
raise ``ValueError`` naming the argument.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from numba import get_num_threads

import pyrite._native as native
from pyrite._backend import REAL, xp
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum.cxr import _batched
from pyrite.montecarlo.spectrum.cxr._batched import _line_amplitudes
from pyrite.montecarlo.spectrum.cxr._kernels import _RESONANCE_ROOT_RTOL, _in_medium_kinematics
from pyrite.montecarlo.spectrum.cxr._recoil import _recoil_compton_ang
from tests.helpers.native_parity import assert_same_bits

BACKEND_ENV = "PYRITE_KERNEL_BACKEND"

#: Thread counts the parallel kernels are checked at: 1 (inline, no pool),
#: 2 and 7 (an odd count catches chunk-boundary errors).
THREAD_COUNTS = (1, 2, 7)

RTOL = float(_RESONANCE_ROOT_RTOL)
HBARC = float(HBARC_EV_ANG)

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused block kernels score the float64 NumPy backend only",
)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    """The expected values come from the NumPy reference loops (``numba``)."""
    monkeypatch.delenv(BACKEND_ENV, raising=False)


def _spy(monkeypatch, name, calls):
    reference = getattr(native, name)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return reference(*args, **kwargs)

    monkeypatch.setattr(native, name, spy)


# ---- the in-medium resonance root ---------------------------------------------


def _grid(n_tab=41):
    """An ascending tabulation-like grid with a knot cluster and a tail."""
    return np.unique(np.concatenate((np.linspace(1.0e3, 2.0e4, n_tab - 2), [2.0e4 + 1.0, 3.0e4])))


def _root_case(rng, nb=6, ng=9, n_tab=41):
    """Inputs the way `_batched_block` passes them, plus edge values."""
    grid = _grid(n_tab)
    delta_tab = rng.uniform(1.0e-7, 1.0e-5, grid.size)
    denom_vac = rng.uniform(0.8, 1.2, (nb, ng))
    denom_vac[0, 0] = np.nan  # NaN root: stays NaN through the NaN bracket
    denom_vac[1, 1] = 0.0
    v_dot_g = rng.uniform(3.0, 12.0, (nb, ng))
    v_dot_g[2, 2] = 1.0e12  # out-of-range E_res above the grid
    v_dot_g[3, 3] = -1.0e12  # out-of-range E_res below the grid
    v_dot_grad = rng.uniform(-0.5, 0.5, (nb, 1))
    grad2 = rng.uniform(0.0, 0.4, (nb, 1))
    grad2[2, 0] = 0.0
    grad2[4, 0] = np.nan
    return denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2


def _assert_root_same_bits(got, want):
    assert len(got) == len(want) == 2
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape and g.dtype == np.float64, (g.shape, w.shape, g.dtype)
        assert g.flags.c_contiguous
        assert_same_bits(g, w)


def test_in_medium_root_parity_random_and_edge():
    rng = np.random.default_rng(901)
    denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2 = _root_case(rng)
    layouts = [
        (denom_vac, v_dot_g, v_dot_grad, grad2),  # (nb, N_g) block, (nb, 1) columns
        (denom_vac, v_dot_g, v_dot_grad, None),  # grad2 absent
        (denom_vac, v_dot_g, None, grad2),  # v_dot_grad omitted: bulk default
        (denom_vac, v_dot_g, None, None),  # both omitted
        # (nb, 1) columns against (1, N_g) rows: the joint (nb, N_g) grid.
        (denom_vac[:, :1], v_dot_g[:1, :], v_dot_grad, grad2),
        # Scalars only.
        (0.999, 5.0, None, None),
        (0.999, 5.0, -0.01, 0.2),
    ]
    for args in layouts:
        want = _in_medium_kinematics(args[0], args[1], delta_tab, grid, args[2], args[3])
        for threads in THREAD_COUNTS:
            got = native.spectrum_host_in_medium_kinematics(
                *args, delta_tab, grid, HBARC, RTOL, threads=threads
            )
            _assert_root_same_bits(got, want)
    # 1-D rows (the _per_hkl.py pattern): every operand the same length.
    n = 37
    flat = (
        rng.uniform(0.8, 1.2, n),
        rng.uniform(3.0, 12.0, n),
        rng.uniform(-0.5, 0.5, n),
        rng.uniform(0.0, 0.4, n),
    )
    flat[3][5] = 0.0
    want = _in_medium_kinematics(flat[0], flat[1], delta_tab, grid, flat[2], flat[3])
    for threads in THREAD_COUNTS:
        got = native.spectrum_host_in_medium_kinematics(
            *flat, delta_tab, grid, HBARC, RTOL, threads=threads
        )
        _assert_root_same_bits(got, want)


def test_in_medium_root_parity_unsettled_rows():
    """A strongly energy-dependent `delta_tab` with a large `v_dot_grad` moves
    the fixed point per pass, so the settled test fails and `denom` is NaN."""
    rng = np.random.default_rng(902)
    grid = _grid()
    # Non-uniform decrement table: delta changes with E_res, so the root moves.
    delta_tab = np.geomspace(1.0e-6, 5.0e-2, grid.size)
    nb, ng = 4, 7
    denom_vac = rng.uniform(0.8, 1.2, (nb, ng))
    v_dot_g = rng.uniform(3.0, 12.0, (nb, ng))
    v_dot_grad = np.full((nb, 1), 8.0)
    grad2 = rng.uniform(0.0, 0.4, (nb, 1))
    want = _in_medium_kinematics(denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2)
    assert np.isnan(want[0]).any(), "the case must exercise unsettled rows"
    for threads in THREAD_COUNTS:
        got = native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, grid, HBARC, RTOL, threads=threads
        )
        _assert_root_same_bits(got, want)
    # The critical-angle guard alone (settled root, 2 |delta| grad2 >= 1).
    delta_tab = np.full(grid.size, 1.0e-3)
    grad2_big = np.full((nb, 1), 600.0)
    want = _in_medium_kinematics(denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2_big)
    assert np.isnan(want[0]).all()
    got = native.spectrum_host_in_medium_kinematics(
        denom_vac, v_dot_g, v_dot_grad, grad2_big, delta_tab, grid, HBARC, RTOL, threads=2
    )
    _assert_root_same_bits(got, want)


def test_in_medium_root_threads_1_against_4():
    rng = np.random.default_rng(903)
    args = _root_case(rng)
    denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2 = args
    got1 = native.spectrum_host_in_medium_kinematics(
        denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, grid, HBARC, RTOL, threads=1
    )
    got4 = native.spectrum_host_in_medium_kinematics(
        denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, grid, HBARC, RTOL, threads=4
    )
    _assert_root_same_bits(got4, got1)


def test_in_medium_root_routing(monkeypatch):
    """`_in_medium_kinematics` calls the fused twin once under ``rust`` and not
    under ``numba``; both backends agree bit for bit."""
    rng = np.random.default_rng(904)
    args = _root_case(rng)
    calls = []
    _spy(monkeypatch, "spectrum_host_in_medium_kinematics", calls)

    def run():
        return _in_medium_kinematics(*args)

    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = run()
    assert not calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = run()
    assert len(calls) == 1
    for _args, kwargs in calls:
        assert kwargs.get("threads") == get_num_threads(), kwargs
    _assert_root_same_bits(rust_result, numba_result)


def test_in_medium_root_falls_back_on_guard(monkeypatch):
    """A non-float64 operand keeps the NumPy reference under ``rust``."""
    rng = np.random.default_rng(905)
    denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2 = _root_case(rng)
    calls = []
    _spy(monkeypatch, "spectrum_host_in_medium_kinematics", calls)
    f32 = denom_vac.astype(np.float32)
    monkeypatch.setenv(BACKEND_ENV, "rust")
    got = _in_medium_kinematics(f32, v_dot_g, delta_tab, grid, v_dot_grad, grad2)
    assert not calls
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    want = _in_medium_kinematics(f32, v_dot_g, delta_tab, grid, v_dot_grad, grad2)
    _assert_root_same_bits(got, want)


# ---- the two-polarization line amplitude --------------------------------------


def _amp_case(rng, nb=5, ng=7):
    """`(st, bt, blk)` at the `_batched._line_amplitudes` shapes, plus the
    argument tuple the fused twin takes."""
    st = SimpleNamespace(escape_gradient=rng.normal(size=(1, nb, 3)))
    blk = SimpleNamespace(
        sb=0,
        vx=rng.uniform(-1.0, 1.0, (nb, 1)),
        vy=rng.uniform(-1.0, 1.0, (nb, 1)),
        vz=rng.uniform(-1.0, 1.0, (nb, 1)),
        omega_res=rng.uniform(0.1, 5.0, (nb, ng)),
        delta=rng.uniform(-1.0e-4, 1.0e-4, (nb, ng)),
        chi_re=rng.normal(0.0, 1.0e-4, (nb, ng)),
        chi_im=rng.normal(0.0, 1.0e-5, (nb, ng)),
        u_re=rng.normal(0.0, 1.0e-3, (nb, ng)),
        u_im=rng.normal(0.0, 1.0e-3, (nb, ng)),
        k_mag=rng.uniform(0.1, 5.0, (nb, ng)),
        vdg=rng.uniform(0.1, 5.0, (nb, ng)),
        k_dot_g=rng.uniform(-1.0, 1.0, (nb, ng)),
        k_dot_v=rng.uniform(-1.0, 1.0, (nb, ng)),
        gamma=rng.uniform(1.0, 2.0, (nb, 1)),
        detuning=rng.uniform(0.1, 5.0, (nb, ng)),
    )
    bt = SimpleNamespace(
        ES=rng.normal(size=(ng, 3)),
        EP=rng.normal(size=(ng, 3)),
        G_DOT_ES=rng.uniform(-1.0, 1.0, ng),
        G_DOT_EP=rng.uniform(-1.0, 1.0, ng),
        g2=rng.uniform(0.0, 20.0, (1, ng)),
    )
    return st, bt, blk


def _amp_args(st, bt, blk):
    """The 27 array arguments in the twin's order (h is appended at the call)."""
    grad = st.escape_gradient[blk.sb]
    es, ep = bt.ES, bt.EP
    return (
        blk.vx,
        blk.vy,
        blk.vz,
        es[:, 0][None, :],
        es[:, 1][None, :],
        es[:, 2][None, :],
        ep[:, 0][None, :],
        ep[:, 1][None, :],
        ep[:, 2][None, :],
        grad[:, 0, None],
        grad[:, 1, None],
        grad[:, 2, None],
        blk.omega_res,
        blk.delta,
        bt.G_DOT_ES[None, :],
        bt.G_DOT_EP[None, :],
        blk.chi_re,
        blk.chi_im,
        blk.u_re,
        blk.u_im,
        bt.g2,
        blk.k_mag,
        blk.vdg,
        blk.k_dot_g,
        blk.k_dot_v,
        blk.gamma,
        blk.detuning,
    )


def _assert_amp_same_bits(got, want):
    assert len(got) == len(want) == 3
    for g, w in zip(got, want, strict=True):
        if w is None:
            assert g is None
            continue
        assert g.shape == w.shape and g.dtype == np.float64
        assert g.flags.c_contiguous
        assert_same_bits(g, w)


def test_line_amplitudes_parity_random():
    rng = np.random.default_rng(911)
    for seed_nb_ng in ((5, 7), (1, 3), (8, 1)):
        st, bt, blk = _amp_case(rng, *seed_nb_ng)
        args = _amp_args(st, bt, blk)
        h = _recoil_compton_ang()
        for with_components in (False, True):
            want = _line_amplitudes(st, bt, blk, with_components)
            if not with_components:
                assert want[1] is None and want[2] is None
            for threads in THREAD_COUNTS:
                got = native.spectrum_host_line_amplitudes(
                    *args, h, with_components, threads=threads
                )
                _assert_amp_same_bits(got, want)


def test_line_amplitudes_signed_nans_keep_the_element_path():
    """NaNs of both signs meeting in one element.

    A NaN-on-NaN operation keeps its first operand's NaN, and NumPy's ufunc
    loops and compiled code (scalar or vector) need not order such operands
    alike, so where NaNs of both signs meet, a NaN's sign and payload are
    unspecified (those pairs fail the finite-weight guard downstream). What
    must hold: the 2-D lane path, the per-element path and NumPy agree on
    every non-NaN bit and on every NaN position.
    """
    rng = np.random.default_rng(950)
    nb, n_g = 6, 13
    st, bt, blk = _amp_case(rng, nb, n_g)
    nan_pos, nan_neg = np.float64(np.nan), -np.float64(np.nan)
    for name, value, every in (
        ("chi_re", nan_pos, 3),
        ("u_re", nan_neg, 2),
        ("omega_res", nan_neg, 5),
        ("k_dot_v", nan_pos, 4),
        ("detuning", nan_neg, 7),
        ("delta", nan_pos, 6),
    ):
        getattr(blk, name).reshape(-1)[::every] = value
    blk.gamma[1, 0] = nan_neg
    args = _amp_args(st, bt, blk)
    # A leading unit axis on one operand makes the grid 3-D: the per-element path.
    args_3d = (*args[:12], args[12][None, :, :], *args[13:])
    h = _recoil_compton_ang()
    for with_components in (False, True):
        want = _line_amplitudes(st, bt, blk, with_components)
        for threads in (1, 4):
            lane = native.spectrum_host_line_amplitudes(*args, h, with_components, threads=threads)
            element = native.spectrum_host_line_amplitudes(
                *args_3d, h, with_components, threads=threads
            )
            for got, elem, ref in zip(lane, element, want, strict=True):
                if ref is None:
                    assert got is None and elem is None
                    continue
                nan = np.isnan(ref)
                assert nan.any()
                for values in (got, elem[0]):
                    assert np.array_equal(np.isnan(values), nan)
                    assert_same_bits(values[~nan], ref[~nan])


def test_line_amplitudes_threads_1_against_4():
    rng = np.random.default_rng(912)
    st, bt, blk = _amp_case(rng)
    args = _amp_args(st, bt, blk)
    h = _recoil_compton_ang()
    for with_components in (False, True):
        got1 = native.spectrum_host_line_amplitudes(*args, h, with_components, threads=1)
        got4 = native.spectrum_host_line_amplitudes(*args, h, with_components, threads=4)
        _assert_amp_same_bits(got4, got1)


@pytest.mark.parametrize("n_g", list(range(1, 12)))
def test_line_amplitudes_parity_row_tails(n_g):
    """Every lane-group tail (row lengths 1 to 11 columns, both component
    modes, 1 and 4 threads) is bit-identical to the reference loop, with a
    zero denominator and an infinite delta in the mix."""
    rng = np.random.default_rng(930 + n_g)
    for nb in (1, 4):
        st, bt, blk = _amp_case(rng, nb, n_g)
        blk.detuning[0, 0] = 0.0  # zero denominator of f_pxr
        blk.delta[0, 0] = np.inf  # infinite recoil shift
        args = _amp_args(st, bt, blk)
        h = _recoil_compton_ang()
        for with_components in (False, True):
            want = _line_amplitudes(st, bt, blk, with_components)
            for threads in (1, 4):
                got = native.spectrum_host_line_amplitudes(
                    *args, h, with_components, threads=threads
                )
                _assert_amp_same_bits(got, want)


def test_line_amplitudes_routing(monkeypatch):
    """`_batched._line_amplitudes` calls the fused twin once under ``rust`` and
    not under ``numba``; both backends agree bit for bit, with and without
    components."""
    rng = np.random.default_rng(913)
    st, bt, blk = _amp_case(rng)
    calls = []
    _spy(monkeypatch, "spectrum_host_line_amplitudes", calls)
    for with_components in (False, True):
        calls.clear()

        def run(wc=with_components):
            return _line_amplitudes(st, bt, blk, wc)

        monkeypatch.delenv(BACKEND_ENV, raising=False)
        numba_result = run()
        assert not calls
        monkeypatch.setenv(BACKEND_ENV, "rust")
        rust_result = run()
        assert len(calls) == 1
        for _args, kwargs in calls:
            assert kwargs.get("threads") == get_num_threads(), kwargs
        _assert_amp_same_bits(rust_result, numba_result)


def test_line_amplitudes_falls_back_on_guard(monkeypatch):
    """A non-float64 block keeps the NumPy reference under ``rust``."""
    rng = np.random.default_rng(914)
    st, bt, blk = _amp_case(rng)
    blk.chi_re = blk.chi_re.astype(np.float32)
    calls = []
    _spy(monkeypatch, "spectrum_host_line_amplitudes", calls)
    monkeypatch.setenv(BACKEND_ENV, "rust")
    got = _line_amplitudes(st, bt, blk, False)
    assert not calls
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    want = _line_amplitudes(st, bt, blk, False)
    _assert_amp_same_bits(got, want)


# ---- bad inputs raise ValueError, never panic ---------------------------------


def test_in_medium_root_bindings_reject_bad_inputs():
    rng = np.random.default_rng(921)
    denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2 = _root_case(rng)
    # A float32 operand names itself.
    with pytest.raises(ValueError, match="denom_vac"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac.astype(np.float32), v_dot_g, v_dot_grad, grad2, delta_tab, grid, HBARC, RTOL
        )
    with pytest.raises(ValueError, match="grad2"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, v_dot_grad, grad2.astype(np.float32), delta_tab, grid, HBARC, RTOL
        )
    # A 2-D table is not a 1-D table.
    with pytest.raises(ValueError, match="delta_tab"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab.reshape(1, -1), grid, HBARC, RTOL
        )
    # A float32 table names itself.
    with pytest.raises(ValueError, match="e_tab"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, grid.astype(np.float32), HBARC, RTOL
        )
    # A one-node grid and mismatched table lengths are rejected, not panicked on.
    with pytest.raises(ValueError, match="grid"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, None, None, delta_tab[:1], np.array([1.0]), HBARC, RTOL
        )
    with pytest.raises(ValueError, match="delta_tab|e_tab|length"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, None, None, delta_tab[:-1], grid, HBARC, RTOL
        )
    # Shapes that do not broadcast together.
    with pytest.raises(ValueError, match="broadcast"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g[:, :3], v_dot_grad, grad2, delta_tab, grid, HBARC, RTOL
        )
    # A negative thread count.
    with pytest.raises(ValueError, match="threads"):
        native.spectrum_host_in_medium_kinematics(
            denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, grid, HBARC, RTOL, threads=-1
        )


def test_line_amplitudes_bindings_reject_bad_inputs():
    rng = np.random.default_rng(922)
    st, bt, blk = _amp_case(rng)
    args = list(_amp_args(st, bt, blk))
    h = _recoil_compton_ang()
    with pytest.raises(ValueError, match="chi_re"):
        bad = list(args)
        bad[16] = bad[16].astype(np.float32)
        native.spectrum_host_line_amplitudes(*bad, h, True)
    with pytest.raises(ValueError, match="broadcast"):
        bad = list(args)
        bad[12] = bad[12][:, :2]  # omega_res (nb, ng-2) against (nb, ng) blocks
        native.spectrum_host_line_amplitudes(*bad, h, True)
    with pytest.raises(ValueError, match="threads"):
        native.spectrum_host_line_amplitudes(*args, h, True, threads=-2)


# ---- the photon audit case: real blocks and cross-backend spectra -------------

#: How many `_line_amplitudes` blocks of the photon case to capture.
_CAPTURED_BLOCKS = 4


def _photon_case():
    """The `checks/native_cpu_audit.py` photon case (10 um Cu, 30 keV,
    brem-sourced photon aperture)."""
    import pyrite as pr
    from pyrite import api
    from pyrite.config import FixedSampling

    scene = pr.Scene(
        pr.Beam(
            energy_keV=30.0, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()
        ),
        pr.geometry.Slab("cu", thickness_ang=1e5, tilt_deg=5.0, width=None, height=None),
        pr.detectors.PlanarDetector(pr.detectors.PlanarPose((0, 0, 10)), size_mm=(1.0, 1.0)),
        physics=pr.Physics(
            inelastic_model="continuous",
            straggling=True,
            bremsstrahlung_model="bremslib",
            radiative_model="bremslib-soft-hard",
            photon_transport=pr.PhotonTransport(
                (1000.0, 3000.0, 10000.0, 30000.0), source="brem", n_samples=1000, seed=341
            ),
        ),
        numerics=pr.Numerics(
            sampling=FixedSampling(cxr_histories=16, brem_histories=16),
            energy_bins=pr.detectors.EnergyBins(
                cxr=np.linspace(1000, 20000, 400), brem=np.arange(1000, 3e4, 500)
            ),
        ),
    )
    return api.build_case(scene)


def _run_photon_case(backend, capture=False):
    """Run the photon case under ``backend``; optionally capture the first
    `_line_amplitudes` blocks. Returns ``(outputs, captured)``."""
    from pyrite.montecarlo.runner import run_case

    old = os.environ.get(BACKEND_ENV)
    os.environ[BACKEND_ENV] = backend
    captured = []
    ref_amp = _batched._line_amplitudes

    def wrapped(st, bt, blk, with_components):
        out = ref_amp(st, bt, blk, with_components)
        if capture and len(captured) < _CAPTURED_BLOCKS:
            captured.append((st, bt, blk, with_components, out))
        return out

    if capture:
        _batched._line_amplitudes = wrapped
    try:
        out = run_case(_photon_case(), record_timing=True, transport_core="per-electron")
    finally:
        if capture:
            _batched._line_amplitudes = ref_amp
        if old is None:
            os.environ.pop(BACKEND_ENV, None)
        else:
            os.environ[BACKEND_ENV] = old
    return out, captured


@pytest.fixture(scope="module")
def _photon_case_runs():
    """The photon case under both backends, with real blocks captured under
    ``numba`` (the reference loops)."""
    numba_out, captured = _run_photon_case("numba", capture=True)
    rust_out, _ = _run_photon_case("rust")
    assert captured, "the photon case scored no CXR line blocks"
    return numba_out, rust_out, captured


@pytest.mark.slow
def test_photon_case_spectra_identical_across_backends(_photon_case_runs):
    """The photon case's output arrays are bit-identical under ``numba`` and
    ``rust`` — the fused block kernels change no spectrum bit."""
    numba_out, rust_out, _ = _photon_case_runs
    arrays = [k for k in numba_out if isinstance(numba_out[k], np.ndarray)]
    assert "spec" in arrays
    for key in arrays:
        assert key in rust_out, key
        assert_same_bits(np.ascontiguousarray(rust_out[key]), np.ascontiguousarray(numba_out[key]))


@pytest.mark.slow
def test_line_amplitudes_parity_on_photon_case_blocks(_photon_case_runs, monkeypatch):
    """Bit identity of the fused amplitude against the reference loop on real
    blocks captured from the photon case, with and without components."""
    _, _, captured = _photon_case_runs
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    for st, bt, blk, with_components, numba_result in captured:
        args = _amp_args(st, bt, blk)
        h = _recoil_compton_ang()
        for wc in (False, True):
            reference = _line_amplitudes(st, bt, blk, wc)
            if wc == with_components:
                # The captured run's own result is the reference for this block.
                _assert_amp_same_bits(reference, numba_result)
            for threads in THREAD_COUNTS:
                got = native.spectrum_host_line_amplitudes(*args, h, wc, threads=threads)
                _assert_amp_same_bits(got, reference)
            monkeypatch.setenv(BACKEND_ENV, "rust")
            rust_result = _line_amplitudes(st, bt, blk, wc)
            monkeypatch.delenv(BACKEND_ENV, raising=False)
            _assert_amp_same_bits(rust_result, reference)
