"""First-order Snell line roots and full dispersive coherent escape phase.

Both routes conserve tangential photon momentum on each exit face. The
coherent phase keeps delta(E), so its energy Jacobian differs from the
incoherent frozen-index sinc even though their stationary roots coincide.
Absolute roots, full-vector amplitudes, convergence/critical-angle guards,
and the residual Jacobian are pinned below.
"""

import numpy as np
import pytest

from pyrite._backend import REAL, xp
from pyrite.materials.crystal import CRYSTALS, M_E_EV, reciprocal_g_vector, refractive_index
from pyrite.montecarlo.spectrum import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.coherent_windows import CoherentRowCollector
from pyrite.montecarlo.spectrum.cxr import _observation_direction
from pyrite.montecarlo.spectrum.cxr._temporal import TemporalProfile
from pyrite.montecarlo.transport import beta_from_keV
from tests.helpers import requires_resolvable_grid, scaled_rtol

CRYSTAL = "hopg"
HKL = (0, 0, 2)
B_ANG2 = 0.4
E_KEV = 100.0
THICKNESS_ANG = 1e5
HBARC_EV_ANG = 1973.269804

# Long segment -> narrow sinc envelope, so the spectral peak resolves a shift of
# order delta * E_res (~6e-2 eV here) instead of drowning in a ~100 eV wide line.
SEG_LENGTH_ANG = 8000.0
N_HAT = _observation_direction(np.deg2rad(119.0), None)
N_Z = float(N_HAT[2])  # detector looks upstream, out the entrance face
G_VEC = reciprocal_g_vector(HKL, CRYSTALS[CRYSTAL]["lattice"])[0]
G_Z = float(G_VEC[2])
BETA = float(beta_from_keV(np.array([E_KEV]))[0])
V_DOT_G = BETA * G_Z
V_DOT_N = BETA * N_Z
# Exact recoil (line-recoil-in-medium-root): numerator v.g - hbar c g^2/2E and
# denominator shift hbar c n.g/E, with E the total electron energy.
_HBARC_OVER_E = HBARC_EV_ANG / (1.0e3 * E_KEV + M_E_EV)
NUMERATOR = V_DOT_G - 0.5 * _HBARC_OVER_E * float(G_VEC @ G_VEC)
R_DEN = _HBARC_OVER_E * float(N_HAT @ G_VEC)
# Grid centred on the line (~1593.6 eV with recoil; 1600.2 eV classical).
_E_CENTRE = round(HBARC_EV_ANG * NUMERATOR / (1.0 - V_DOT_N + R_DEN), 1)
E_GRID = np.linspace(_E_CENTRE - 1.0, _E_CENTRE + 1.5, 100_001)
# A grid step of 2.5e-5 eV at 1600 eV is a fifth of float32's ulp there, and the
# interference measurements below read an absolute phase of ~3650 rad off a
# single bin -- a claim float32 cannot state at any grid spacing, since eps
# alone moves that phase by 4e-4 rad against a 1e-6 tolerance. The device
# kernels for these two ledger rows are covered by
# tests/montecarlo/spectrum/test_xray_dispersion_cuda.py instead.
_needs_fp64_grid = requires_resolvable_grid(
    E_GRID, "sub-ulp in-medium line shift and absolute interference phase"
)
# Equality between two code paths does not need that resolution, so the checks
# that only compare paths use a grid every backend can represent.
_COARSE_GRID = np.arange(_E_CENTRE - 1.0, _E_CENTRE + 1.5, 1.0e-3)


def _segments():
    return {
        "r_mid": np.array([[0.0, 0.0, 5000.0]]),
        "v_hat": np.array([[0.0, 0.0, 1.0]]),
        "L_ang": np.array([SEG_LENGTH_ANG]),
        "E_keV": np.array([E_KEV]),
        "t_ang": np.zeros(1),
        "t0_ang": np.zeros(1),
        "elec_id": np.zeros(1, dtype=int),
        "layer": np.zeros(1, dtype=int),
        "Ne": 1,
        "thickness_ang": THICKNESS_ANG,
        "crystal_width_ang": 1e6,
        "crystal_height_ang": 1e6,
        "n_backscattered": 0,
        "n_missed": 0,
        "n_layers": 1,
    }


def _single_layer():
    """One-layer absorber stack, which routes the run onto the per-hkl path."""
    info = CRYSTALS[CRYSTAL]
    n_atoms = len(info["basis"]) / info["V_cell"]
    return [(0.0, THICKNESS_ANG, [("C", n_atoms)])]


def _spectrum(**kwargs):
    return mc_cxr_spectrum(_segments(), E_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2, **kwargs)


def _vacuum_resonance_eV():
    """Exact vacuum recoil root, the retired k = omega (``Re n = 1``) root."""
    return HBARC_EV_ANG * NUMERATOR / (1.0 - V_DOT_N + R_DEN)


def _in_medium_resonance_eV(passes=6):
    """Entrance-face Snell root, solved with the pointwise refractive index.

    The root is implicit because ``Re n`` is evaluated at the resonance itself;
    the map contracts at rate ~delta ~ 1e-4 per pass, so a handful of passes is
    already at float64 rounding.
    """
    E = _vacuum_resonance_eV()
    for _ in range(passes):
        n_re = float(refractive_index(CRYSTAL, np.array([E])).real[0])
        E = HBARC_EV_ANG * NUMERATOR / (1.0 - V_DOT_N + R_DEN + (1.0 - n_re) * BETA / N_Z)
    return E


@_needs_fp64_grid
@pytest.mark.parametrize("layers", [None, _single_layer()], ids=["batched", "per_hkl"])
def test_line_sits_on_the_in_medium_resonance_not_the_vacuum_one(layers):
    """Validation: xray-in-medium-resonance.

    Absolute check: the spectral peak lands on the in-medium root, which sits
    ABOVE the vacuum root (the detector looks upstream, ``v.n_hat < 0``, so the
    in-medium denominator is the larger one) by the first-order shift
    ``-delta beta / (n_z (1 - v.n_hat))``.
    """
    spec = _spectrum(layers=layers)
    assert spec.max() > 0.0
    measured = float(E_GRID[spec.argmax()])

    E_vac = _vacuum_resonance_eV()
    E_med = _in_medium_resonance_eV()
    assert E_med > E_vac  # the sign the geometry demands

    # The peak is the in-medium root to well inside one grid step (2.5e-5 eV).
    np.testing.assert_allclose(measured, E_med, rtol=0.0, atol=float(E_GRID[1] - E_GRID[0]))

    # ... and the displacement from the vacuum root is the closed-form shift.
    delta = 1.0 - float(refractive_index(CRYSTAL, np.array([E_med])).real[0])
    np.testing.assert_allclose(
        (measured - E_vac) / E_vac,
        -delta * BETA / N_Z / (1.0 - V_DOT_N + R_DEN),
        rtol=2e-3,
    )


@pytest.mark.parametrize("sinc_cutoff", [None, 10.0])
def test_coherent_same_material_interface_is_invisible(sinc_cutoff):
    """An artificial interface preserves the field over the retained band."""
    z0, z1, composition = _single_layer()[0]
    interface = 5000.0
    split = [(z0, interface, composition), (interface, z1, composition)]
    kwargs = dict(
        crystal=CRYSTAL,
        hkl_list=[HKL],
        B_ang2=B_ANG2,
        coherent=True,
        sinc_cutoff=sinc_cutoff,
    )
    single = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=_single_layer(), **kwargs)
    divided = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=split, **kwargs)
    assert single.max() > 0.0
    # The split phases use different absolute times and positions. Their
    # float32 roundoff scales with |omega d| + |g.r|, even near a dark bin.
    max_depth = interface + 0.5 * SEG_LENGTH_ANG
    max_d = SEG_LENGTH_ANG / BETA + abs(N_Z) * max_depth
    phase_scale = (_COARSE_GRID[-1] / HBARC_EV_ANG) * max_d + abs(G_Z) * max_depth
    np.testing.assert_allclose(
        divided,
        single,
        rtol=scaled_rtol(1e-9, eps_multiple=3000.0),
        atol=scaled_rtol(0.0, eps_multiple=2.0 * phase_scale) * single.max(),
    )


def test_coherent_one_layer_matches_slab_at_common_composition():
    kwargs = dict(crystal=CRYSTAL, hkl_list=[HKL], B_ang2=B_ANG2, coherent=True)
    slab = mc_cxr_spectrum(_segments(), _COARSE_GRID, **kwargs)
    layered = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=_single_layer(), **kwargs)
    assert slab.max() > 0
    # A slab uses log-log tabulated mu; a layer uses the exact EPDL interpolant.
    np.testing.assert_allclose(layered, slab, rtol=scaled_rtol(2e-6, eps_multiple=3000.0))


def test_coherent_layered_temporal_and_capture():
    z0, z1, composition = _single_layer()[0]
    interface = 5000.0
    layers = [(z0, interface, composition), (interface, z1, [("Si", 0.05)])]
    n = 256
    step_eV = 0.01
    grid = _E_CENTRE - 1 + np.arange(n) * step_eV
    temporal = TemporalProfile(0, 2 * np.pi * HBARC_EV_ANG / (n * step_eV), grid[0], step_eV, n)
    capture = CoherentRowCollector()
    spec = mc_cxr_spectrum(
        _segments(),
        grid,
        CRYSTAL,
        [HKL],
        B_ang2=B_ANG2,
        coherent=True,
        layers=layers,
        temporal=temporal,
        coefficient_capture=capture,
    )
    field = capture.rows[0]
    assert field.escape_mid_ang.shape == (2, 2)
    # The two halves of the flight advance across their own layers only.
    np.testing.assert_allclose(
        field.escape_change_ang,
        -0.5 * SEG_LENGTH_ANG / N_Z * np.eye(2),
        rtol=scaled_rtol(1e-12, eps_multiple=8.0),
        atol=scaled_rtol(1e-12, eps_multiple=8.0) * SEG_LENGTH_ANG,
    )
    assert spec.max() > 0
    # Parseval on the identical energy axis. The temporal evaluator uses a
    # float64 FFT even when the spectrum reduction uses float32.
    np.testing.assert_allclose(
        temporal.result()["intensity"].sum() * np.diff(temporal.result()["t_fs"])[0],
        spec.sum() * step_eV,
        rtol=scaled_rtol(1e-9, eps_multiple=3000.0),
    )


# --- in-medium coherent propagation phase ---------------------------------
#
# The escape leg accumulates phase at the medium's phase velocity, so segment j
# picks up ``-delta(E) omega(E) L_esc,j`` on top of the vacuum ``omega d_j``.
# Only DIFFERENCES matter, so the observable is the relative phase between two
# segments at different depths -- which is also the design brief's question:
# does a delta ~ 1e-4 accumulate into an order-unity phase over microns?


def _two_segments(z1, z2):
    seg = _segments()
    seg["r_mid"] = np.array([[0.0, 0.0, z1], [0.0, 0.0, z2]])
    seg["v_hat"] = np.tile(seg["v_hat"], (2, 1))
    for key in ("L_ang", "E_keV", "t_ang", "t0_ang"):
        seg[key] = np.tile(seg[key], 2)
    for key in ("elec_id", "layer"):
        seg[key] = np.zeros(2, dtype=int)
    return seg


def _one_segment(z):
    seg = _segments()
    seg["r_mid"] = np.array([[0.0, 0.0, z]])
    return seg


def _relative_phase(z1, z2, i_E, **kwargs):
    """Extract cos(delta phi) between the two segments' fields at grid point i_E.

    Both segments share v, so they share E_res, the sinc envelope, and the
    amplitude A; they differ only in Beer-Lambert escape weight. The coherent
    total is therefore ``I1 + I2 + 2 sqrt(I1 I2) cos(delta phi)`` with the
    single-segment runs supplying I1 and I2.
    """

    def run(seg):
        return mc_cxr_spectrum(seg, E_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2, coherent=True, **kwargs)

    i_1 = run(_one_segment(z1))[i_E]
    i_2 = run(_one_segment(z2))[i_E]
    i_both = run(_two_segments(z1, z2))[i_E]
    return (i_both - i_1 - i_2) / (2.0 * np.sqrt(i_1 * i_2))


def _phase_terms(z1, z2, E_eV):
    """Closed-form (vacuum-part, in-medium-part) of the two segments' phase gap.

    Both segments carry the same velocity, age and length, so the whole gap is
    linear in the depth separation:

      far-field retardation   ``omega d_j``     -> -omega n_z (z1 - z2)
      reciprocal harmonic     ``-g.r_j``        -> -g_z (z1 - z2)
      in-medium escape leg    ``-delta omega L`` -> -delta omega (z1 - z2)/(-n_z)

    with ``L_esc = z / (-n_z)`` out the entrance face.
    """
    dz = z1 - z2
    omega = E_eV / HBARC_EV_ANG
    delta = 1.0 - float(refractive_index(CRYSTAL, E_eV).real)
    vacuum_part = -dz * (omega * N_Z + G_Z)
    medium_part = -dz * delta * omega / (-N_Z)
    return vacuum_part, medium_part


@_needs_fp64_grid
@pytest.mark.parametrize("sinc_cutoff", [None, 200.0], ids=["batched", "per_hkl"])
def test_interference_phase_matches_the_in_medium_closed_form(sinc_cutoff):
    """Validation: xray-in-medium-propagation-phase.

    The measured two-segment interference term reproduces the closed-form total
    phase -- geometry, sign, and delta(E) on the OUTPUT grid all pinned -- and
    the in-medium leg is a required part of it: dropping that one term misses
    the measurement by far more than the agreement tolerance.
    """
    kw = dict(sinc_cutoff=sinc_cutoff)
    i_E = int(_spectrum(coherent=True, **kw).argmax())
    E = float(E_GRID[i_E])

    for z2 in (7_000.0, 10_000.0, 12_000.0, 14_900.0):
        z1 = 5_000.0
        vacuum_part, medium_part = _phase_terms(z1, z2, E)
        measured = _relative_phase(z1, z2, i_E, **kw)
        np.testing.assert_allclose(measured, np.cos(vacuum_part + medium_part), atol=1e-6)
        # The in-medium leg is not a rounding-level correction here.
        assert abs(np.cos(vacuum_part) - measured) > 1e-3


@_needs_fp64_grid
def test_micron_scale_depth_separation_inverts_the_interference():
    """The design brief's headline question, answered by the spectrum itself.

    delta ~ 1e-4 is negligible per Angstrom, but over ~1 micron of depth
    separation it reaches pi: constructive interference between the two segments
    becomes destructive. That is the whole reason this model exists.
    """
    z1, z2 = 5_000.0, 5_000.0 + 9_900.0  # escape paths ~1 micron apart
    # Read the interference on the line core (+-0.2 eV of a ~1 eV wide line),
    # at the bin where the vacuum part -- turning ~2.4 rad/eV here -- is
    # farthest from a node, so the sign flip below is unambiguous.
    peak = int(_spectrum(coherent=True).argmax())
    step = float(E_GRID[1] - E_GRID[0])
    core = range(peak - int(0.2 / step), peak + int(0.2 / step) + 1, 400)
    i_E = max(core, key=lambda i: abs(np.cos(_phase_terms(z1, z2, float(E_GRID[i]))[0])))
    E = float(E_GRID[i_E])
    vacuum_part, medium_part = _phase_terms(z1, z2, E)
    assert abs(abs(medium_part) - np.pi) < 0.05  # this geometry is tuned to half a cycle

    # A half-cycle shift flips the interference term's sign, whatever the rest of
    # the phase happened to be: cos(x +- pi) = -cos(x).
    measured = _relative_phase(z1, z2, i_E)
    assert abs(np.cos(vacuum_part)) > 0.2  # the vacuum-part term is not already ~0
    np.testing.assert_allclose(measured, -np.cos(vacuum_part), atol=0.05)


def _escape_path_resonance_eV(passes=6, kappa=1.0):
    """Root of ``v = 0`` for the coherent formation factor, by iteration.

    Along the +z flight ``L_esc = z / (-n_z)``, so the in-medium escape leg
    adds ``-delta omega / (-n_z)`` per unit depth to the vacuum phase slope:
    ``omega (1 - v.n_hat - beta delta / (-n_z)) = v.g``. This is the
    Snell-refracted normal wavevector ``k_z = omega (-n_z - delta / (-n_z))``
    of a flat exit face, not the unrefracted bulk ``1 - Re n (v.n_hat)``.

    ``kappa`` divides the escape term: the coherent formation phase carries the
    exact-recoil slope ``kappa D`` on the vacuum part only, the photon escape
    phase staying geometric (``line-recoil-in-medium-root``).
    """
    E = _vacuum_resonance_eV()
    for _ in range(passes):
        delta = 1.0 - float(refractive_index(CRYSTAL, np.array([E])).real[0])
        E = HBARC_EV_ANG * NUMERATOR / (1.0 - V_DOT_N + R_DEN - BETA * delta / (-N_Z) / kappa)
    return E


@_needs_fp64_grid
def test_single_segment_coherent_line_sits_on_the_escape_path_root():
    """Validation: coherent-formation-absorption.

    One segment's coherent self-term is ``|t_L F|^2`` of the formation integral
    of the phase the coherent sum applies between segments, so its line centre
    is where that phase is stationary along the flight -- the escape-path
    (Snell) root shared by the incoherent route. Absorption
    keeps ``|F|^2`` even in ``v``, so it does not move the peak.
    """
    coh = mc_cxr_spectrum(
        _one_segment(9_000.0), E_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2, coherent=True
    )
    assert coh.max() > 0.0
    measured = float(E_GRID[coh.argmax()])
    step = float(E_GRID[1] - E_GRID[0])

    # The coherent stationary point puts kappa on the vacuum slope only; the
    # incoherent root differs from it at O(x delta), here ~7e-4 eV.
    kappa = 1.0 / (1.0 - _vacuum_resonance_eV() / (1.0e3 * E_KEV + M_E_EV))
    E_esc = _escape_path_resonance_eV(kappa=kappa)
    np.testing.assert_allclose(measured, E_esc, atol=2.0 * step)
    incoh = mc_cxr_spectrum(_one_segment(9_000.0), E_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2)
    E_incoh = _escape_path_resonance_eV()
    np.testing.assert_allclose(E_GRID[incoh.argmax()], E_incoh, rtol=0.0, atol=2.0 * step)
    assert abs(E_incoh - E_esc) < 2.0e-6 * E_esc


# --- case-dict plumbing ----------------------------------------------------


def test_runner_and_cases_carry_no_dispersion_selector():
    """The model is unconditional, so nothing downstream may still select it."""
    from pyrite.campaign.sweep import Sweep, build_cases
    from pyrite.montecarlo.runner import _cxr_for_segments

    case = dict(
        crystal=CRYSTAL,
        hkl_list=[HKL],
        B_ang2=B_ANG2,
        composition=None,
        E_cut_lines_keV=None,
    )
    lines = _cxr_for_segments(
        _segments(), _COARSE_GRID, case, _observation_direction(np.deg2rad(119.0), None), None, None
    )
    np.testing.assert_array_equal(
        lines, mc_cxr_spectrum(_segments(), _COARSE_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2)
    )

    built = build_cases(Sweep(material="mose2", thickness_ang=1e4))[0]
    assert "xray_dispersion" not in built


# --- Non-convergence of the in-medium root -----------------------------------
#
# The contraction argument behind the three-pass fixed point assumes the X-ray
# regime, ``Re n = 1 - delta`` with ``delta ~ 1e-5-1e-3``. A segment scattered
# nearly perpendicular to ``g`` puts the vacuum root down in the optical/UV,
# where the tabulations honestly carry ``Re n > 1`` (carbon: 6.24-285 eV,
# peaking at 4.766 at 6.40 eV). ``Re n (v.n_hat)`` can then approach unity,
# ``denom`` collapses toward a spurious Cherenkov-like zero, and the map turns
# into a 2-cycle: three passes return whichever half pass three lands on, and a
# keV-scale ``E_res`` comes back attached to a ``v.g`` four orders below the
# median. The CBS amplitude's ``1/(gamma (v.g)^2)`` then produced a line total
# ten orders too large -- finite, so nothing downstream flagged it.
#
# Validation: xray-in-medium-resonance

# One UV node above unity, X-ray nodes at the usual 1-delta. Linear-in-E interp
# between nodes, matching _interp_gather1d.
_CYCLE_E_TAB = np.array([1.0, 6.5, 20.0, 3000.0, 6000.0])
_CYCLE_N_RE = np.array([1.0, 2.05, 1.0, 1.0 - 1e-5, 1.0 - 1e-5])
# Sits just inside the spurious resonance: 2.05 * v_dot_n = 0.99901.
_CYCLE_V_DOT_N = 0.999 / 2.05
# Chosen so the VACUUM root lands exactly on the 6.5 eV node.
_CYCLE_V_DOT_G = 6.5 * (1.0 - _CYCLE_V_DOT_N) / HBARC_EV_ANG


def _root(v_dot_n, v_dot_g):
    from pyrite.montecarlo.spectrum.cxr import _in_medium_kinematics

    denom, delta = _in_medium_kinematics(
        np.array([1.0 - v_dot_n]), np.array([v_dot_g]), 1.0 - _CYCLE_N_RE, _CYCLE_E_TAB
    )
    return float(np.asarray(denom)[0]), 1.0 - float(np.asarray(delta)[0])


def test_the_two_cycle_root_is_rejected_rather_than_returned():
    """The pathology itself: a root that oscillates comes back as NaN."""
    denom, _ = _root(_CYCLE_V_DOT_N, _CYCLE_V_DOT_G)
    assert np.isnan(denom)


def test_the_rejected_root_would_otherwise_have_passed_the_energy_window():
    """Why the ``E_res > 10 eV`` cut cannot be the guard.

    ``cbs-amplitude`` leans on that cut to keep ``v.g`` away from zero. It does
    not: the cut bounds ``v.g = omega denom``, so as ``denom -> 0`` it stops
    bounding ``v.g`` at all. Run the unguarded iteration by hand and confirm it
    returns a keV resonance -- comfortably inside the window -- built on a ``v.g``
    of order 1e-3.
    """
    from pyrite.montecarlo.spectrum.cxr import _interp_gather1d, _interp_index

    denom = 1.0 - _CYCLE_V_DOT_N
    for _ in range(3):
        E_res = HBARC_EV_ANG * (_CYCLE_V_DOT_G / denom)
        ix, fr, blw, abv = _interp_index(np.array([E_res]), _CYCLE_E_TAB)
        n_re = float(np.asarray(_interp_gather1d(ix, fr, blw, abv, _CYCLE_N_RE))[0])
        denom = 1.0 - n_re * _CYCLE_V_DOT_N
    unguarded_E_res = HBARC_EV_ANG * (_CYCLE_V_DOT_G / denom)
    assert unguarded_E_res > 1e3
    assert _CYCLE_V_DOT_G < 1e-2


def test_a_converged_root_is_untouched_by_the_guard():
    """The control: an X-ray root contracts and must survive unchanged.

    Same tabulation, same ``v.n_hat``; only ``v.g`` moves, enough to put the
    resonance up at keV where ``Re n = 1 - 1e-5``.
    """
    v_dot_g = 3000.0 * (1.0 - _CYCLE_V_DOT_N) / HBARC_EV_ANG
    denom, n_re = _root(_CYCLE_V_DOT_N, v_dot_g)
    assert np.isfinite(denom)
    assert denom == pytest.approx(1.0 - n_re * _CYCLE_V_DOT_N, rel=1e-14)
    assert n_re == pytest.approx(1.0 - 1e-5, rel=1e-6)


def test_the_guard_is_inert_across_the_xray_regime():
    """Breadth control: the guard must cost nothing where the premise holds.

    Real hopg dispersion, every direction on the sphere, but the tabulation
    floored at 10 eV so ``Re n < 1`` throughout -- the regime the contraction
    argument was written for. A converged root moves ``denom`` by ~``delta**3``
    on the last pass, orders inside the tolerance, so nothing may be rejected.

    The narrower run-level claim, that the catalog's 1000 Ang production
    thickness rejects no pairs at all, is measured in the ledger rather than
    here; it needs a full transport run.
    """
    g = reciprocal_g_vector(HKL, CRYSTALS[CRYSTAL]["lattice"])[0]
    E_tab = np.geomspace(10.0, 30000.0, 512)
    delta_tab = 1.0 - np.real(refractive_index(CRYSTAL, E_tab))

    rng = np.random.default_rng(0)
    v = rng.normal(size=(4096, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    v *= beta_from_keV(E_KEV)

    from pyrite.montecarlo.spectrum.cxr import _in_medium_kinematics

    v_dot_g = v @ g
    denom, _ = _in_medium_kinematics(1.0 - v @ N_HAT, v_dot_g, delta_tab, E_tab)
    E_res = HBARC_EV_ANG * (v_dot_g / np.asarray(denom))
    in_window = np.isfinite(E_res) & (E_res > 10.0) & (E_res < E_tab[-1])
    assert in_window.sum() > 100
    assert np.isfinite(np.asarray(denom)[in_window]).all()


@_needs_fp64_grid
@pytest.mark.parametrize("per_hkl", [False, True], ids=["batched", "per_hkl"])
def test_side_face_line_uses_its_own_snell_root(per_hkl):
    """Validation: xray-in-medium-resonance. Box +x exit conserves z momentum."""
    seg = _one_segment(9000.0)
    seg["r_mid"][0, 0] = 4900.0
    seg["crystal_width_ang"] = 10000.0
    # grad L = (-1/n_x,0,0), so v.grad L = 0 for this z-directed track.
    E_ref = _vacuum_resonance_eV()
    kw = {"sinc_cutoff": 1.0e4} if per_hkl else {}
    for coherent in (False, True):
        spec = mc_cxr_spectrum(seg, E_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2, coherent=coherent, **kw)
        assert spec.max() > 0.0
        np.testing.assert_allclose(
            E_GRID[spec.argmax()], E_ref, rtol=0.0, atol=float(E_GRID[1] - E_GRID[0])
        )


def test_normal_exit_snell_root_is_exactly_the_bulk_root():
    from pyrite.montecarlo.spectrum.cxr import _in_medium_kinematics

    table = np.array([1e3, 3e3, 1e4])
    delta = 1.0 - np.array([0.9999, 0.99998, 0.999999])
    vdn = np.array([-BETA])
    vdg = np.array([V_DOT_G])
    bulk, _ = _in_medium_kinematics(1.0 - vdn, vdg, delta, table)
    snell, _ = _in_medium_kinematics(1.0 - vdn, vdg, delta, table, -vdn, np.ones(1))
    np.testing.assert_allclose(snell, bulk, rtol=1e-15)


def test_critical_angle_snell_root_is_rejected():
    from pyrite.montecarlo.spectrum.cxr import _in_medium_kinematics

    table = np.array([1e3, 2e3, 3e3])
    delta = np.full(3, 1e-4)
    denom, _ = _in_medium_kinematics(
        np.ones(1), np.array([1600 / HBARC_EV_ANG]), delta, table, np.zeros(1), np.array([1e4])
    )
    assert np.isnan(denom[0])


@pytest.mark.parametrize("inverse_term", [0.0, 0.2], ids=["constant-index", "dispersive-index"])
def test_dispersive_formation_integral_has_the_derivative_jacobian(inverse_term):
    """Validation: xray-in-medium-resonance, coherent-formation-absorption.

    delta(E)=A+B/E makes E*delta(E) affine exactly. Hence the phase Jacobian
    J=D-E delta' v.gradL differs from the frozen-index width D by B v.gradL/E.
    Parseval predicts the energy-integrated coherent/incoherent ratio D/J.
    """
    from pyrite.montecarlo.spectrum.cxr._formation import formation_profile

    E0, duration, Dvac, vgrad, A = 1600.0, 1e5, 1.3, -1.0, 1e-4
    B = inverse_term
    J = Dvac - A * vgrad
    D = Dvac - (A + B / E0) * vgrad
    aJ = J * duration / (2 * HBARC_EV_ANG)
    aD = D * duration / (2 * HBARC_EV_ANG)
    v = np.arange(-10000.0, 10000.0 + 0.005, 0.01)
    energy = E0 + v / aJ
    E_vac = (E0 * J - B * vgrad) / Dvac
    a_vac = Dvac * duration / (2 * HBARC_EV_ANG)
    F = formation_profile(
        energy,
        (A * energy + B) / HBARC_EV_ANG,
        np.array([E_vac]),
        np.array([a_vac]),
        np.array([0.5 * vgrad * duration]),
        2 * np.ones(1),
        np.zeros(1),
        np.zeros(1),
        sinc_cutoff=None,
        xp=np,
    )[0]
    coh = np.trapezoid(abs(F) ** 2, energy) + 1 / (10000 * aJ)
    incoh = np.trapezoid(np.sinc(aD * (energy - E0) / np.pi) ** 2, energy)
    incoh += aJ / (10000 * aD**2)
    np.testing.assert_allclose(coh / incoh, D / J, rtol=1e-8)


@_needs_fp64_grid
@pytest.mark.parametrize(
    "side_face", [False, True, None], ids=["entrance-face", "side-face", "exterior"]
)
def test_snell_block_and_fused_amplitudes_match_full_vectors(side_face):
    """Validation: xray-in-medium-resonance. Independent vector dot products."""
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo.spectrum.cxr._batched import _batched_block, _batched_tables
    from pyrite.montecarlo.spectrum.cxr._kernels import _cxr_amp_sq_core
    from pyrite.montecarlo.spectrum.cxr._setup import SpectrumRequest, _prepare_spectrum

    seg = _one_segment(9000.0)
    if side_face is None:
        seg["r_mid"][0, 2] = -9000.0
        seg.update(crystal_width_ang=None, crystal_height_ang=None)
    if side_face:
        seg["r_mid"][0, 0] = 4900.0
        seg["crystal_width_ang"] = 10000.0
    st = _prepare_spectrum(SpectrumRequest(seg, _COARSE_GRID, CRYSTAL, [HKL], B_ang2=B_ANG2))
    bt = _batched_tables(st)
    b = _batched_block(st, bt, slice(None))
    n = np.asarray(_to_cpu(st.n_hat))
    normal = np.array([1.0, 0.0, 0.0]) if side_face else np.array([0.0, 0.0, 1.0])
    h = np.zeros(3) if side_face is None else -normal / (normal @ n)
    for row, g in enumerate(np.asarray(_to_cpu(bt.G))):
        v = np.asarray(_to_cpu(st.v_all))[0]
        omega = float(np.asarray(_to_cpu(b.omega_res))[0, row])
        delta = float(np.asarray(_to_cpu(b.delta))[0, row])
        k = omega * (n + delta * h)
        np.testing.assert_allclose(b.k_dot_v[0, row], k @ v, rtol=1e-14)
        np.testing.assert_allclose(b.k_dot_g[0, row], k @ g, rtol=1e-14)
        np.testing.assert_allclose(b.k_mag[0, row] ** 2, k @ k, rtol=1e-14)
        for e in (np.asarray(_to_cpu(bt.ES))[row], np.asarray(_to_cpu(bt.EP))[row]):
            chi = complex(b.chi_re[0, row], b.chi_im[0, row])
            u = complex(b.u_re[0, row], b.u_im[0, row])
            detuning = (k + g) @ (k + g) - k @ k
            pxr = chi / detuning * ((v @ (k + g)) * ((k + g) @ e) - (k @ k) * (v @ e))
            gamma = float(np.asarray(_to_cpu(b.gamma))[0, 0])
            cbs = (
                -u
                / (gamma * (v @ g))
                * (g @ e - (v @ g) * (v @ e) + (v @ e) * (k @ g - (k @ v) * (v @ g)) / (v @ g))
            )
            got = _cxr_amp_sq_core(
                chi.real,
                chi.imag,
                u.real,
                u.imag,
                g @ g,
                g @ e,
                b.k_mag[0, row],
                v @ e,
                b.vdg[0, row],
                b.k_dot_g[0, row],
                b.k_dot_v[0, row],
                gamma,
                b.detuning[0, row],
                k @ e,
                0.0,  # hbar -> 0: the classical elements written out above
            )
            np.testing.assert_allclose(
                got, [abs(pxr + cbs) ** 2, abs(pxr) ** 2, abs(cbs) ** 2], rtol=1e-12, atol=1e-30
            )


def _prepared_stack(offset=0.0, width=0.1, *, passive=None, y=0.0, emitter=None):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG

    source = Placement(
        "source",
        emitter or Box((0.1, 0.1, 0.01)),
        PlanarPose((0, 0, 0.005)),
        SubstanceRef("crystal", CRYSTAL),
        "transport",
    )
    screen = Placement(
        "screen",
        passive or Box((width, 0.1, 0.001)),
        PlanarPose((offset, y, -0.002)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    return prepare_photon_geometry(Assembly((source, screen)), catalog=CATALOG)


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_cxr_matches_full_stack(coherent, monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _policy

    geom = _prepared_stack()
    source, screen = geom._validate()
    stack = [(0.0, 10000.0, screen), (25000.0, 25000.0 + THICKNESS_ANG, source)]
    rows = _segments()
    rows["thickness_ang"] += 25000
    rows["r_mid"][:, 2] += 25000
    rows["layer"][:] = 1
    rows["n_layers"] = 2
    opts = dict(crystal=CRYSTAL, hkl_list=[HKL], B_ang2=B_ANG2, coherent=coherent, n_hat=N_HAT)
    reference = mc_cxr_spectrum(rows, _COARSE_GRID, layers=stack, **opts)
    actual = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=geom, **opts)
    assert reference.max() > 0
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-12 * reference.max())
    monkeypatch.setattr(_policy, "_BATCH_LAYERED_ESCAPE", False)
    serial = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=geom, E_cut_keV=1.0, **opts)
    np.testing.assert_allclose(serial, actual, rtol=1e-9, atol=1e-12 * reference.max())


@pytest.mark.skipif(xp is not np, reason="CPU assembly admission")
def test_assembly_cxr_rejects_wrong_emitter():
    def score(rows, geom):
        return mc_cxr_spectrum(
            rows,
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=True,
            layers=geom,
            n_hat=N_HAT,
        )

    with pytest.raises(ValueError, match="crystal must match"):
        score(dict(_segments(), layer=np.array([1])), _prepared_stack())
    with pytest.raises(ValueError, match="transverse"):
        score(dict(_segments(), initial_r_ang=np.array([[1.0, 0.0, 0.0]])), _prepared_stack())
    with pytest.raises(ValueError, match="inside"):
        score(dict(_segments(), r_mid=np.array([[0.0, 0.0, 1.0]])), _prepared_stack())
    assert score(_segments(), _prepared_stack(width=0.008)).max() > 0


def test_assembly_gradient_rotated_emitter():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.cxr._formation import expand_escape_pieces

    pose = PlanarPose((0, 0, 0.0005), normal=(0.6, 0.0, 0.8), x_axis=(0.8, 0.0, -0.6))
    source = Placement(
        "source", Box((0.1, 0.1, 0.01)), pose, SubstanceRef("crystal", CRYSTAL), "transport"
    )
    geom = prepare_photon_geometry(Assembly((source,)), catalog=CATALOG)
    np.testing.assert_allclose(
        expand_escape_pieces(_segments(), [0.0, 0.0, 1.0], layers=geom, groove=None, xp=np)[0][
            "_assembly_gradient"
        ],
        [[-0.75, 0, -1]],
        atol=2e-15,
        rtol=0,
    )


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_sampled_pairs_across_screen_edge(monkeypatch):
    from pyrite.materials.crystal import composition_refractive_decrement
    from pyrite.montecarlo.spectrum.cxr import _policy

    # The first flight sees aluminium, the second sees vacuum. One primary misses.
    geom = _prepared_stack(y=0.05)
    opts = dict(
        crystal=CRYSTAL, hkl_list=[HKL], B_ang2=B_ANG2, coherent=True, n_hat=N_HAT, layers=geom
    )
    rows = _segments()
    rows["r_mid"][0, 1] = 50
    screened = mc_cxr_spectrum(rows, _COARSE_GRID, **opts)
    rows["r_mid"][0, 1] = -50
    bare = mc_cxr_spectrum(rows, _COARSE_GRID, **opts)
    assert 0 < screened.max() < bare.max()
    pair = {k: np.repeat(v, 2, axis=0) if isinstance(v, np.ndarray) else v for k, v in rows.items()}
    pair.update(Ne=3, n_missed=1, elec_id=np.array([0, 1]), t0_ang=np.array([0.0, 2.0]))
    pair["r_mid"][:, :2] = [[0, 50], [4, -50]]
    pair["initial_r_ang"] = np.array([[0, 50, 0], [4, -50, 0], [0, 1e6, 0]])
    delta = composition_refractive_decrement(geom._validate()[1], _COARSE_GRID)
    phase = _COARSE_GRID / HBARC_EV_ANG * (2 - 4 * N_HAT[0] + delta * 1e4 / abs(N_Z))
    cross = 2 * np.sqrt(screened * bare) * np.cos(phase)
    with pytest.raises(ValueError, match="longitudinal_rms_fs"):
        mc_cxr_spectrum(pair, _COARSE_GRID, physical_electrons=2, longitudinal_rms_fs=1.0, **opts)
    for batch in (True, False):
        monkeypatch.setattr(_policy, "_BATCH_LAYERED_ESCAPE", batch)
        for population in (1, 2, 3):
            actual = mc_cxr_spectrum(pair, _COARSE_GRID, physical_electrons=population, **opts)
            expected = (screened + bare + (population - 1) / 2 * cross) / 3
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11 * bare.max())


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_passive_boolean_foil(coherent):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Box

    def score(body):
        return mc_cxr_spectrum(
            _segments(),
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=_prepared_stack(passive=body),
            n_hat=N_HAT,
        )

    outer = Box((0.1, 0.1, 0.002))
    inner = Box((0.08, 0.08, 0.001))
    reference = score(None)
    actual = score(CSG("difference", outer, inner))
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-12 * reference.max())
    # Partial overlap leaves an unmatched tilted face.
    tilted = PlanarPose((0, 0, 0), normal=(-0.6, 0, 0.8), x_axis=(0.8, 0, 0.6))
    mixed = score(CSG("difference", outer, inner, right_pose=tilted))
    assert np.isfinite(mixed).all() and mixed.max() > 0


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_boolean_emitter_reentry(coherent):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Box

    def score(geom, rows):
        return mc_cxr_spectrum(
            rows,
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=geom,
            n_hat=N_HAT,
        )

    def cut_at(z):
        shape = CSG(
            "difference",
            Box((0.1, 0.1, 0.01)),
            Box((0.09, 0.09, 4e-5)),
            right_pose=PlanarPose((0, 0, z / 1e7 - 0.005)),
        )
        return _prepared_stack(emitter=shape)

    # Exit into the 200–600 Å gap, then re-enter the same crystal.
    # Moving the flight up by 400 Å gives the same optical column.
    shifted = _segments()
    shifted["r_mid"][:, 2] -= 400
    reference = score(_prepared_stack(), shifted)
    actual = score(cut_at(400), _segments())
    assert reference.max() > 0
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-11 * reference.max())
    boundary = _segments()
    boundary["r_mid"][0, 2] = 500
    boundary["L_ang"][0] = 1000
    assert score(cut_at(2000), boundary).max() > 0
    # Both endpoints and the midpoint are material, but a cut lies between.
    with pytest.raises(ValueError, match="contiguous"):
        score(cut_at(2000), _segments())


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
@pytest.mark.parametrize("coherent", [False, True])
def test_assembly_tetrahedron_escape(tmp_path, coherent):
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths
    from tests.campaign.test_mesh_navigation import _snapshot
    from tests.campaign.test_stl import _TETRA

    snapshot = _snapshot(tmp_path, _TETRA - [0.25, 0.5, 0])
    snapshot["bindings"]["assignments"]["/1"]["substance"] = dict(kind="crystal", key=CRYSTAL)
    geom = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    # Upstream rays exit through the base at z=0, as in a planar stack.
    opts = dict(crystal=CRYSTAL, hkl_list=[HKL], B_ang2=B_ANG2, coherent=coherent, n_hat=N_HAT)
    reference = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=_single_layer(), **opts)
    actual = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=geom, **opts)
    assert reference.max() > 0
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-11 * reference.max())
    # Downstream, z_exit = 1.5 mm - 3x - 1.5y.
    _, weights, left, right, grad = segment_escape_paths(
        _segments(), [0], [0, 0, 1], layers=geom, emitter=0
    )
    np.testing.assert_allclose(weights, [1])
    np.testing.assert_allclose([left, right], [[[1.5e7 - 1000]], [[1.5e7 - 9000]]], rtol=1e-14)
    np.testing.assert_allclose(grad, [[-3, -1.5, -1]], rtol=1e-14)


def test_assembly_tilted_internal_void_gradient():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Box
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths

    # Both cutter planes move together, even though the outer exit is horizontal.
    shape = CSG(
        "difference",
        Box((0.1, 0.1, 0.01)),
        Box((0.008, 0.008, 0.0002)),
        right_pose=PlanarPose((0, 0, 0), normal=(0.6, 0, 0.8), x_axis=(0.8, 0, -0.6)),
    )
    geom = _prepared_stack(emitter=shape)
    rows = dict(_segments(), r_mid=np.array([[0.0, 0.0, 30000.0]]))
    _, weights, left, right, gradient = segment_escape_paths(
        rows, [0], [0, 0, 1], layers=geom, emitter=0
    )
    np.testing.assert_allclose(weights, [1])
    np.testing.assert_allclose([left[0, 0], right[0, 0]], [71500, 63500], rtol=1e-14)
    np.testing.assert_allclose(gradient, [[0, 0, -1]], atol=1e-15)


def test_assembly_mesh_edge_has_no_unique_snell_normal(tmp_path):
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths
    from tests.campaign.test_mesh_navigation import _snapshot
    from tests.campaign.test_stl import _TETRA

    geom = prepare_photon_geometry(stl=_snapshot(tmp_path, _TETRA), catalog=CATALOG)
    rows = dict(_segments(), r_mid=np.array([[1e6, 1e6, 5000.0]]))
    ray = np.array([-1.0, -1.0, 0.0]) / np.sqrt(2)
    with pytest.raises(ValueError, match="edge normal"):
        segment_escape_paths(rows, [0], ray, layers=geom, emitter=0)


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_cylinder_cap_spectrum(coherent):
    from pyrite.geometry import Cylinder

    def score(geometry):
        return mc_cxr_spectrum(
            _segments(),
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=geometry,
            n_hat=N_HAT,
        )

    ref = score(_prepared_stack())
    assert ref.max() > 0
    got = score(_prepared_stack(emitter=Cylinder(0.05, 0.01), passive=Cylinder(0.05, 0.001)))
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12 * ref.max())


def test_assembly_cylinder_side_gradient_and_shadow():
    from pyrite.geometry import Cylinder
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces

    geometry = _prepared_stack(emitter=Cylinder(0.05, 0.01))
    rod = geometry._escape_solids("assembly CXR")[:1]
    # The side exit is (4,3) in units of 10^5 Å. Its normal is (4,3,0)/5.
    _, frac, left, right, gradient = box_escape_pieces(
        [[0, 3e5, 1]], [[1e5, 3e5, 1]], [1, 0, 0], rod, emitter=0
    )
    np.testing.assert_array_equal(frac, [1])
    np.testing.assert_allclose([left.item(), right.item()], [4e5, 3e5], rtol=1e-14)
    np.testing.assert_allclose(gradient, [[-1, -0.75, 0]], atol=1e-15, rtol=0)
    _, frac, left, right = box_escape_pieces([[-8e5, 3e5, -1]], [[8e5, 3e5, -1]], [0, 0, 1], rod)
    np.testing.assert_array_equal(frac, [0.25, 0.5, 0.25])
    np.testing.assert_array_equal(left[:, 0], [0, 1e5, 0])
    np.testing.assert_array_equal(right, left)
    with pytest.raises(ValueError, match="nonlinear"):
        box_escape_pieces([[0, 3e5, 1]], [[0, 4e5, 1]], [1, 0, 0], rod, emitter=0)


def test_assembly_cylinder_axial_beam_just_inside_side():
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    x = np.nextafter(1.0, 0.0)
    y = np.nextafter(2.0**-26, 0.0)
    # x² + y² = 1 - 3·2^-106 + 2^-158. A rounded norm loses the sign.
    rod = PhotonCylinder((0, 0, 0), 1, 1, ())
    _, _, left, right = box_escape_pieces([[x, y, -3]], [[x, y, -2]], [0, 0, 1], [rod])
    assert left.item() == right.item() == 2


def test_assembly_cylinder_exact_tangent():
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    rod = PhotonCylinder((0, 0, 0), 5, 100, ())
    # 3:4 direction through (-19,-17) has perpendicular offset 5.
    ray = [0.375, 0.5, np.sqrt(1 - 0.625**2)]
    for start, end, d in [
        ([-19, -17, 0], [-19, -17, 1], ray),
        ([-19, -17, -101], [11, 23, -101], [0, 0, 1]),
    ]:
        _, _, left, right = box_escape_pieces([start], [end], d, [rod])
        assert not left.any() and not right.any()


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_complementary_screens(coherent):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG

    def score(geometry):
        return mc_cxr_spectrum(
            _segments(),
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=geometry,
            n_hat=N_HAT,
        )

    # Split the Al screen at x=0.0045 mm. Translate the right half along
    # the observation ray so each path is unchanged but the parts are disjoint.
    source = Placement(
        "source",
        Box((0.1, 0.1, 0.01)),
        PlanarPose((0, 0, 0.005)),
        SubstanceRef("crystal", CRYSTAL),
        "transport",
    )
    al = SubstanceRef("medium", "aluminum")
    left = Placement(
        "left", Box((0.0545, 0.1, 0.001)), PlanarPose((-0.02275, 0, -0.002)), al, "transport"
    )

    def split(material):
        center = np.array([0.02725, 0, -0.002]) + 0.01 * N_HAT
        right = Placement(
            "right", Box((0.0455, 0.1, 0.001)), PlanarPose(tuple(center)), material, "transport"
        )
        return prepare_photon_geometry(Assembly((source, left, right)), catalog=CATALOG)

    ref = score(_prepared_stack())
    actual = score(split(al))
    assert ref.max() > 0
    np.testing.assert_allclose(actual, ref, rtol=1e-9, atol=1e-12 * ref.max())
    mixed = score(split(SubstanceRef("crystal", "silicon")))
    assert np.isfinite(mixed).all() and mixed.max() > 0
    assert not np.array_equal(mixed, ref)


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_translated_crystal_extension(coherent):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths

    crystal = SubstanceRef("crystal", CRYSTAL)

    def part(name, shape, center):
        return Placement(name, shape, PlanarPose(tuple(center)), crystal, "transport")

    def score(geom):
        return mc_cxr_spectrum(
            _segments(),
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=geom,
            n_hat=N_HAT,
        )

    # Cut at z=0 and slide the lower section down the observation ray.
    # Every ray still exits at the equivalent of x=20000 Å.
    whole = part("whole", Box((0.004, 0.1, 0.015)), (0, 0, 0.0025))
    ref = score(prepare_photon_geometry(Assembly((whole,)), catalog=CATALOG))
    upper = part("upper", Box((0.004, 0.1, 0.01)), (0, 0, 0.005))
    lower = CSG("intersection", Box((0.004, 0.1, 0.008)), Box((0.01, 0.1, 0.005)))
    extension = part("lower", lower, [0, 0, -0.0025] + 0.01 * N_HAT)
    geom = prepare_photon_geometry(Assembly((upper, extension)), catalog=CATALOG)
    _, _, start, end, gradient = segment_escape_paths(
        _segments(), [0], N_HAT, layers=geom, emitter=0
    )
    np.testing.assert_allclose(gradient, [[-1 / N_HAT[0], 0, 0]] * len(gradient), rtol=1e-14)
    np.testing.assert_allclose(np.array([start, end]).sum(axis=2), 20000 / N_HAT[0], rtol=1e-14)
    assert ref.max() > 0
    np.testing.assert_allclose(score(geom), ref, rtol=1e-9, atol=1e-12 * ref.max())


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_assembly_crystal_wedge(coherent):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths

    def part(name, size, pose):
        return Placement(name, Box(size), pose, SubstanceRef("crystal", CRYSTAL), "transport")

    def score(geometry):
        return mc_cxr_spectrum(
            _segments(),
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=geometry,
            n_hat=N_HAT,
        )

    # Exit z=0, enter x=0.020 nx, exit z=0.023 nz (mm).
    nx, _, nz = N_HAT
    source = part("source", (0.1, 0.1, 0.01), PlanarPose((0, 0, 0.005)))
    screen = part(
        "screen", (0.01, 0.1, 0.008), PlanarPose((0.020 * nx + 0.005, 0, 0.023 * nz + 0.004))
    )
    geom = prepare_photon_geometry(Assembly((source, screen)), catalog=CATALOG)
    _, _, start, end, gradient = segment_escape_paths(
        _segments(), [0], N_HAT, layers=geom, emitter=0
    )
    h = np.array([1 / nx, 0, -2 / nz])
    np.testing.assert_allclose(gradient, [h] * len(gradient), rtol=1e-14)
    np.testing.assert_allclose(
        np.array([start, end]).sum(axis=2).ravel(),
        30000 - 2 * (5000 + np.array([-0.5, 0.5]) * SEG_LENGTH_ANG) / nz,
        rtol=1e-14,
    )

    # One plane with the same path 0.003 + h.r over the whole flight.
    normal = h / np.linalg.norm(h)
    pose = PlanarPose(tuple(0.003 * N_HAT + 0.005 * normal), normal=tuple(normal), x_axis=(0, 1, 0))
    ref = score(
        prepare_photon_geometry(
            Assembly((part("single", (0.1, 0.1, 0.01), pose),)), catalog=CATALOG
        )
    )
    assert ref.max() > 0
    np.testing.assert_allclose(score(geom), ref, rtol=1e-9, atol=1e-12 * ref.max())


def test_assembly_gradient_refuses_hidden_grazing_face():
    from pyrite.montecarlo.spectrum._assembly_escape import _emitter_gradient

    # Exit, entry and exit slopes cancel to a normal net gradient.
    faces = {(0, (100, 0, -1)): 1, (0, (101, 0, -1)): -1, (0, (1, 0, -1)): 1}
    with pytest.raises(ValueError, match="steeper residual face"):
        _emitter_gradient(faces, 0, np.array([0.0, 0.0, 1.0]))


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_mixed_wedge_peak_and_coverage(monkeypatch):
    """Al enters via x and exits via z. Its z slope adds to the crystal's."""
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.materials.crystal import composition_refractive_decrement
    from pyrite.montecarlo.spectrum.cxr._coverage import collect_line_data_coverage
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths

    nx, _, nz = N_HAT
    source = Placement(
        "source",
        Box((0.1, 0.1, 0.01)),
        PlanarPose((0, 0, 0.005)),
        SubstanceRef("crystal", CRYSTAL),
        "transport",
    )
    screen = Placement(
        "foil",
        Box((0.01, 0.1, 0.008)),
        PlanarPose((0.020 * nx + 0.005, 0, 0.023 * nz + 0.004)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((screen, source)), catalog=CATALOG)
    rows = dict(_segments(), layer=np.array([1]))
    *_, slopes = segment_escape_paths(rows, [0], N_HAT, layers=geom, emitter=1)
    np.testing.assert_allclose(
        slopes[0, :, :3], [[1 / nx, 0, -1 / nz], [0, 0, -1 / nz]], rtol=1e-14
    )
    energy = _vacuum_resonance_eV()
    for _ in range(8):
        carbon = 1 - refractive_index(CRYSTAL, np.array([energy])).real[0]
        aluminum = composition_refractive_decrement(
            geom._volumes[0].bounds.composition, np.array([energy])
        )[0]
        energy = HBARC_EV_ANG * NUMERATOR / (1 - V_DOT_N + R_DEN + BETA * (carbon + aluminum) / nz)

    monkeypatch.setenv("PYRITE_LINE_DATA_COVERAGE", "1")
    with collect_line_data_coverage() as records:
        spectrum = mc_cxr_spectrum(
            rows, E_GRID, CRYSTAL, [HKL], layers=geom, B_ang2=B_ANG2, n_hat=N_HAT
        )
    assert records[0]["counts"]["finite_root"] == 1
    assert spectrum.max() > 0
    assert E_GRID[spectrum.argmax()] == pytest.approx(energy, abs=E_GRID[1] - E_GRID[0])


@pytest.mark.skipif(xp is not np, reason="CPU assembly reference")
def test_mixed_root_vector_and_critical_guard(monkeypatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.spectrum.cxr import _mixed_root

    # n=z, source exits through z, foil enters through z and exits
    # through x+z=constant. Its derivative is entirely transverse.
    st = SimpleNamespace(
        segments=_segments(),
        request=SimpleNamespace(layers=_prepared_stack(), use_henke=True),
        E_tab_g=np.array([10.0, 10000.0]),
        delta_tab_g=np.full(2, 1e-4),
    )
    monkeypatch.setattr(
        _mixed_root,
        "composition_refractive_decrement",
        lambda comp, energy, use: np.full_like(energy, 3e-4),
    )
    slopes = np.array([[[0.0, 0.0, -1.0, 1.0], [-1.0, 0.0, 0.0, 2.0]]])
    velocity = np.array([[0.3, 0.0, 0.4]])
    vacuum = np.array([0.61])
    numerator = np.array([0.5])
    denom, shift, risk = _mixed_root.mixed_root(st, slopes, velocity, vacuum, numerator)
    np.testing.assert_allclose(shift, [[-3e-4, 0.0, -1e-4]], rtol=1e-14)
    np.testing.assert_allclose(denom, [0.61013], rtol=1e-14)
    np.testing.assert_allclose(risk, [0.0014], rtol=1e-14)
    # Opposite steep faces can leave the same net slope.
    slopes[0, 1, 3] = 2000
    rejected, _, _ = _mixed_root.mixed_root(st, slopes, velocity, vacuum, numerator)
    assert np.isnan(rejected).all()


@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("dented", [False, True])
def test_triangulated_stl_cap_matches_planar_escape(tmp_path, coherent, dented):
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from tests.campaign.test_mesh_navigation import _cube, _snapshot

    panel = _cube().copy()
    if dented:
        # A remote concavity leaves the upstream planar cap unchanged.
        panel[(panel == [1, 1, 1]).all(axis=2)] = 0
    snapshot = _snapshot(tmp_path, panel + [0.25, 0.5, 1])
    snapshot["bindings"]["assignments"]["/1"]["substance"] = dict(kind="crystal", key=CRYSTAL)
    geom = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    opts = dict(crystal=CRYSTAL, hkl_list=[HKL], B_ang2=B_ANG2, coherent=coherent, n_hat=N_HAT)
    reference = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=_single_layer(), **opts)
    actual = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=geom, **opts)
    assert reference.max() > 0
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-11 * reference.max())


def test_axial_mesh_entry_cancels_analytic_exit(tmp_path):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from tests.campaign.test_mesh_navigation import _cube, _snapshot

    source = Placement(
        "source",
        Box((6, 6, 2)),
        PlanarPose((0, 0, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    screen = _snapshot(tmp_path, _cube() * [2.5, 2, 1] + [1.5, 0, 3])
    geom = prepare_photon_geometry(Assembly((source,)), stl=screen, catalog=CATALOG)
    # In mm, leave the source at z=1, enter the mesh at z=2 and leave
    # through x=4. Only the last plane contributes to the total slope.
    _, fraction, _, _, gradient = box_escape_pieces(
        [[0, 0, 0]],
        [[0, 0, 1e6]],
        [0.8, 0, 0.6],
        geom._escape_solids("CXR"),
        emitter=0,
        compositions=("Al", "Al"),
    )
    np.testing.assert_array_equal(fraction, [1])
    np.testing.assert_allclose(gradient, [[-1.25, 0, 0]], rtol=2e-15, atol=0)


def test_emitting_support_roundoff_preserves_resolved_crossings(tmp_path):
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from tests.campaign.test_mesh_navigation import _cube, _snapshot

    geom = prepare_photon_geometry(stl=_snapshot(tmp_path, _cube()), catalog=CATALOG)
    bodies = geom._escape_solids("CXR")
    end = np.nextafter(1e7, np.inf)

    def pieces(start, stop, emitter=0):
        return box_escape_pieces([start], [stop], [0, 0, 1], bodies, emitter=emitter)

    start, stop = [0, 0, 9e6], [0, 0, end]
    for a, b in ((start, stop), (stop, start)):
        _, fractions, left, right, gradient = pieces(a, b)
        np.testing.assert_array_equal(fractions, [1.0])
        np.testing.assert_array_equal(gradient, [[0, 0, -1]])
        assert sorted([left.item(), right.item()]) == [0, 1e6]
    # A passive target retains even a one-ulp overshoot in the extended partition.
    assert len(pieces(start, stop, None)[1]) == 2
    # Both a resolved overshoot and a long near-parallel tail remain outside.
    with pytest.raises(ValueError, match="emitting occurrence"):
        pieces(start, [0, 0, 1e7 + 1])
    with pytest.raises(ValueError, match="emitting occurrence"):
        pieces([1e6, 0, np.nextafter(1e7, 0)], stop)
    # A one-ulp tail can still span half of an unresolved short flight.
    with pytest.raises(ValueError, match="emitting occurrence"):
        pieces([0, 0, np.nextafter(1e7, 0)], stop)


def test_axial_cylinder_endpoint_repair_is_emitter_only():
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    rod = PhotonCylinder((0, 0, 0), 1, 1, ())
    outside = np.nextafter(1.0, 2.0)
    for a, b in [(0, outside), (outside, 0)]:
        args = ([[a, 0, 0]], [[b, 0, 0]], [0, 0, 1], [rod])
        _, frac, left, right, gradient = box_escape_pieces(*args, emitter=0)
        np.testing.assert_array_equal(frac, [1])
        assert left.item() == right.item() == 1
        np.testing.assert_array_equal(gradient, [[0, 0, -1]])
        # A passive screen still has a real, tiny uncovered interval.
        _, weights, lengths, _ = box_escape_pieces(*args)
        assert len(weights) == 2
        assert 0 < weights.min() < 1e-15
        assert lengths.min() == 0

    for a, b in [
        ([0, 0, 0], [1 + 1e-10, 0, 0]),
        ([1 - 1e-10, 0, 0], [outside, 0, 0]),
        ([1 - 1e-10, 0, -0.5], [outside, 0, 0.5]),
        ([1, -0.5, 0], [1, 0.5, 0]),
    ]:
        with pytest.raises(ValueError, match="inside the emitting"):
            box_escape_pieces([a], [b], [0, 0, 1], [rod], emitter=0)


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_varying_impact_missed_screen(coherent):
    from pyrite.geometry import Box, Cylinder

    # A small transverse electron slope varies the impact along the
    # track. Neither passive shape intercepts any observation ray.
    rows = _segments()
    rows["v_hat"] = np.array([[0, 1e-5, np.sqrt(1 - 1e-10)]])

    def score(shape):
        return mc_cxr_spectrum(
            rows,
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=_prepared_stack(passive=shape, y=0.03),
            n_hat=N_HAT,
        )

    expected = score(Box((0.02, 0.02, 0.001)))
    assert expected.max() > 0
    np.testing.assert_array_equal(score(Cylinder(0.01, 0.001)), expected)


@pytest.mark.parametrize("sign", [-1, 1])
def test_varying_impact_tangent_limit(sign):
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    rod = PhotonCylinder((0, 0, 0), 5, 10, ())
    start = [[-8, sign * 6, 0]]

    def paths(y):
        return box_escape_pieces(start, [[-8, y, 0]], [1, 0, 0], [rod])

    _, fraction, left, right = paths(sign * 5)
    np.testing.assert_array_equal(fraction, [1])
    assert not left.any() and not right.any()
    for end in (sign * np.nextafter(5.0, 0.0), -sign * 6):
        with pytest.raises(ValueError, match="nonlinear"):
            paths(end)


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_emitter_forward_cap_and_side(coherent, monkeypatch):
    from pyrite.geometry import Cylinder

    # The backward extension misses the opposite disk. All forward
    # exits lie within 19000 Å of the axis. Vary y along the flight.
    rows = _segments()
    rows["v_hat"][0] = [0, 0.01, np.sqrt(1 - 0.01**2)]

    def score(emitter):
        return mc_cxr_spectrum(
            rows,
            _COARSE_GRID,
            CRYSTAL,
            [HKL],
            B_ang2=B_ANG2,
            coherent=coherent,
            layers=_prepared_stack(emitter=emitter),
            n_hat=N_HAT,
        )

    reference = score(None)
    assert reference.max() > 0
    np.testing.assert_allclose(
        score(Cylinder(0.003, 0.01)), reference, rtol=1e-9, atol=1e-12 * reference.max()
    )

    rod = Cylinder(0.001, 0.01)
    curved = score(rod)
    from pyrite.montecarlo.spectrum import _curved_lines

    assert curved.max() > 0
    assert not np.allclose(curved, reference, rtol=1e-4, atol=0)
    monkeypatch.setattr(_curved_lines, "_SLOPE_STEP", _curved_lines._SLOPE_STEP / 4)
    refined = score(rod)
    np.testing.assert_allclose(curved, refined, rtol=0, atol=1e-5 * refined.max())


@pytest.mark.parametrize("reverse", [False, True])
def test_curved_line_panel_gradient(reverse):
    """Oblique flight, exact cap switch and a second, two-wall screen."""
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    # Translate the second rod along the observation ray and extend its caps.
    rods = [
        PhotonCylinder((0, 0, 0), 10000, 10000, ()),
        PhotonCylinder((40000, 0, 30000), 12000, 20000, ()),
    ]
    start, stop = np.array([[0, -3000, 0], [0, 3000, 6000]])
    if reverse:
        start, stop = stop, start
    _, width, left, right, grad = box_escape_pieces(
        [start], [stop], [0.8, 0, 0.6], rods, emitter=0, compositions=("C", "Al")
    )
    assert len(width) > 1 and width.sum() == pytest.approx(1, abs=1e-14)
    mid = start + (np.cumsum(width) - width / 2)[:, None] * (stop - start)
    y, z = mid[:, 1], mid[:, 2]
    exact = np.column_stack(
        (
            np.minimum(np.sqrt(1e8 - y * y) / 0.8, (10000 - z) / 0.6),
            2 * np.sqrt(12000**2 - y * y) / 0.8,
        )
    )
    np.testing.assert_allclose((left + right) / 2, exact, atol=0.01, rtol=0)
    np.testing.assert_allclose(
        (grad[:, :, :3] @ (stop - start)) * width[:, None], right - left, atol=1e-11, rtol=0
    )
    # On the two-wall chord the axial terms cancel. Criticality still
    # has to cover either wall at the worst impact on each panel.
    np.testing.assert_allclose(grad[:, 1, 0], 0, atol=1e-15)
    worst = abs(y) + 3000 * width
    assert np.all(grad[:, 1, 3] >= (12000 / 0.8) ** 2 / (12000**2 - worst**2) - 1e-13)


@pytest.mark.parametrize("end", [5.0, 4.9])
@pytest.mark.parametrize("source", ["emitter", "intensity_source"])
def test_curved_line_grazing_refusal(end, source):
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    with pytest.raises(ValueError, match=r"grazing incidence|panel budget"):
        box_escape_pieces(
            [[0, 0, 0]],
            [[0, end, 0]],
            [1, 0, 0],
            [PhotonCylinder((0, 0, 0), 5, 10, ())],
            **{source: 0},
            compositions=("C",),
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_curved_line_local_panel_budget(reverse):
    """A 0.9 R endpoint is resolved even though the uniform bound exceeds 10000."""
    from pyrite.montecarlo.spectrum._assembly_escape import box_escape_pieces
    from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder

    radius = 10000.0
    start, stop = np.array([[0, 0, 0], [0, 0.9 * radius, 0]])
    if reverse:
        start, stop = stop, start
    _, width, left, right, grad = box_escape_pieces(
        [start],
        [stop],
        [1, 0, 0],
        [PhotonCylinder((0, 0, 0), radius, radius, ())],
        emitter=0,
        compositions=("C",),
    )
    assert 1 < len(width) <= 4096
    assert (width > 0).all()
    assert width.sum() == pytest.approx(1, abs=1e-14)
    edges = np.r_[0, np.cumsum(width.astype(np.longdouble))]
    b = start[1] + edges * (stop[1] - start[1])
    half = np.sqrt(radius**2 - b**2)
    slope = -b / half
    assert np.max(abs(np.diff(slope))) <= 1e-3
    mid = np.sqrt(radius**2 - ((b[:-1] + b[1:]) / 2) ** 2)
    np.testing.assert_allclose((left[:, 0] + right[:, 0]) / 2, mid, rtol=0, atol=0.01)
    np.testing.assert_allclose(
        grad[:, 0, 1] * np.diff(b), right[:, 0] - left[:, 0], rtol=0, atol=1e-11
    )


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.skipif(xp is not np or REAL != np.float64, reason="CPU double assembly comparison")
def test_direct_annulus_escape(tmp_path, coherent):
    """The source lies in an annulus wall, well inside its upstream cap."""
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from tests.campaign.test_mesh_navigation import _ring, _snapshot

    snapshot = _snapshot(tmp_path, _ring(33) + [1.5, 0.125, 1])
    snapshot["bindings"]["assignments"]["/1"]["substance"] = dict(kind="crystal", key=CRYSTAL)
    geom = prepare_photon_geometry(stl=snapshot, catalog=CATALOG)
    opts = dict(crystal=CRYSTAL, hkl_list=[HKL], B_ang2=B_ANG2, coherent=coherent, n_hat=N_HAT)
    reference = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=_single_layer(), **opts)
    actual = mc_cxr_spectrum(_segments(), _COARSE_GRID, layers=geom, **opts)
    assert reference.max() > 0
    np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=1e-11 * reference.max())
