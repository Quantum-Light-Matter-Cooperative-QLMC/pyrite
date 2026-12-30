"""ELSEPA tabulated elastic sampling (issue #89).

Validation: elsepa-elastic-sampling
"""

import json
from pathlib import Path

import numpy as np
import pytest
from numba import njit

from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from pyrite.montecarlo.transport.scattering import (
    _elsepa_invert_row,
    _elsepa_rate_scalar,
    _geometric_quantile_mix,
    _sample_cos_theta_elsepa,
    elsepa_angular_pdf,
    elsepa_guide_table,
    pack_elsepa_tables,
)
from pyrite.xsgen.elsepa import parse_dcs, table_arrays
from tests.helpers.runner import interpreted_cpu


@pytest.fixture(scope="module")
def reference():
    path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "xsgen"
        / "elsepa"
        / "test-run-output"
        / "dcs_1p000e03.dat"
    )
    return parse_dcs(path.read_bytes())


def _sr_sigma_cm2(Z, E_keV):
    """Total cross section of PyRITE's analytic screened-Rutherford model."""
    alpha = 3.4e-3 * Z**0.67 / E_keV
    rel = (E_keV + 511.0) / (E_keV + 1024.0)
    return 5.21e-21 * Z * Z * 4.0 * np.pi / E_keV**2 / (alpha * (1.0 + alpha)) * rel**2


def _sr_table(Z, energies_keV, mu):
    """ELSEPA-format table holding the analytic screened-Rutherford model.

    ``dsigma/dOmega = sigma/(4 pi) * a(1+a)/(mu+a)^2`` integrates to
    ``sigma`` over ``dOmega = 4 pi dmu``, the distribution the ``"sr"`` model
    samples by exact inversion.
    """
    E = np.asarray(energies_keV, dtype=float)
    alpha = 3.4e-3 * Z**0.67 / E
    sigma = _sr_sigma_cm2(Z, E)
    dcs = (sigma / (4.0 * np.pi))[:, None] * (alpha * (1.0 + alpha))[:, None]
    dcs = dcs / (mu[None, :] + alpha[:, None]) ** 2
    return {"energy_eV": E * 1e3, "total_elastic_cm2": sigma, "mu": mu, "dcs_cm2_sr": dcs}


def test_pdf_cdf_match_the_stored_table_cdf(reference):
    pdf, cdf = elsepa_angular_pdf(reference.mu, reference.dcs_cm2_sr)
    stored = table_arrays([reference], energies_ev=[1_000.0])["angular_cdf"]

    np.testing.assert_allclose(cdf, stored, rtol=0.0, atol=1e-14)
    assert np.trapezoid(pdf[0], reference.mu) == pytest.approx(1.0, rel=1e-12)


def _group(table, n_cm3=1.0):
    return pack_elsepa_tables([[table]], [np.array([n_cm3])])


def _two_node_table(reference):
    energy = np.array([1_000.0, 2_000.0])
    return {
        "energy_eV": energy,
        "total_elastic_cm2": np.array([4.0e-16, 1.0e-16]),
        "mu": reference.mu,
        "dcs_cm2_sr": np.vstack([reference.dcs_cm2_sr, reference.dcs_cm2_sr]),
    }


def test_rate_is_log_log_between_nodes_and_exact_at_them(reference):
    has, start, length, logE, log_rate, *_ = _group(_two_node_table(reference), n_cm3=5e22)

    at_node = _elsepa_rate_scalar(1.0, logE, log_rate, start[0, 0], length[0, 0])
    geometric = _elsepa_rate_scalar(np.sqrt(2.0), logE, log_rate, start[0, 0], length[0, 0])

    assert has[0, 0]
    assert at_node == pytest.approx(5e22 * 4.0e-16, rel=1e-12)
    assert geometric == pytest.approx(5e22 * 2.0e-16, rel=1e-12)


def test_inversion_reproduces_the_tabulated_cdf(reference):
    """Kolmogorov distance of exact inversion is at the sampling noise floor."""
    group = _group(_two_node_table(reference))
    _, start, length, logE, _, cdf, pdf, mu, guide = group
    rng = np.random.default_rng(89)
    xi = rng.random(200_000)

    samples = np.array(
        [
            0.5
            * (
                1.0
                - _sample_cos_theta_elsepa(
                    1.0, x, logE, cdf, pdf, mu, guide, start[0, 0], length[0, 0]
                )
            )
            for x in xi
        ]
    )
    empirical = np.searchsorted(np.sort(samples), mu, side="right") / samples.size

    # 1.63/sqrt(N): the 99% Kolmogorov critical value; the seed is fixed.
    assert np.max(np.abs(empirical - cdf[0])) < 1.63 / np.sqrt(samples.size)


def test_sampling_is_monotone_in_the_uniform_and_exact_at_the_endpoints(reference):
    _, start, length, logE, _, cdf, pdf, mu, guide = _group(_two_node_table(reference))
    xi = np.linspace(0.0, 1.0 - 1e-12, 4001)

    cos_t = np.array(
        [
            _sample_cos_theta_elsepa(1.5, x, logE, cdf, pdf, mu, guide, start[0, 0], length[0, 0])
            for x in xi
        ]
    )

    assert np.all(np.diff(cos_t) <= 0.0)
    assert cos_t[0] == pytest.approx(1.0)
    assert cos_t[-1] >= -1.0


def test_first_moment_matches_the_analytic_screened_rutherford_value(reference):
    """Limiting case: an SR DCS table reproduces 2a[(1+a)ln(1+1/a) - 1]."""
    Z, E_keV = 14.0, 30.0
    table = _sr_table(Z, [E_keV, 2 * E_keV], reference.mu)
    _, start, length, logE, _, cdf, pdf, mu, guide = _group(table)
    alpha = 3.4e-3 * Z**0.67 / E_keV
    expected = 2.0 * alpha * ((1.0 + alpha) * np.log1p(1.0 / alpha) - 1.0)
    xi = (np.arange(400_000) + 0.5) / 400_000  # stratified: deterministic quadrature

    one_minus_cos = np.array(
        [
            1.0
            - _sample_cos_theta_elsepa(
                E_keV, x, logE, cdf, pdf, mu, guide, start[0, 0], length[0, 0]
            )
            for x in xi
        ]
    ).mean()

    assert one_minus_cos == pytest.approx(expected, rel=5e-3)


def test_sampled_moments_reproduce_elsepas_own_transport_cross_sections(reference):
    """Real DCS: ``<1 - P_l(cos theta)> = sigma_l / sigma`` for l = 1, 2.

    ELSEPA reports ``sigma_l = 2 pi int [1 - P_l(cos theta)] DCS sin(theta) dtheta``;
    with ``mu = (1 - cos theta)/2`` the weights are ``2 mu`` and
    ``6 mu (1 - mu)``. Stratified draws make this a deterministic quadrature;
    the Hg 1 keV panel agrees to about 2e-5, the native-grid trapezoid floor.
    """
    _, start, length, logE, _, cdf, pdf, mu, guide = _group(_two_node_table(reference))
    xi = (np.arange(100_000) + 0.5) / 100_000
    sampled_mu = np.array(
        [
            0.5
            * (
                1.0
                - _sample_cos_theta_elsepa(
                    1.0, x, logE, cdf, pdf, mu, guide, start[0, 0], length[0, 0]
                )
            )
            for x in xi
        ]
    )

    sigma = reference.total_elastic_cm2
    assert (2.0 * sampled_mu).mean() == pytest.approx(reference.transport1_cm2 / sigma, rel=1e-4)
    assert (6.0 * sampled_mu * (1.0 - sampled_mu)).mean() == pytest.approx(
        reference.transport2_cm2 / sigma, rel=1e-4
    )


def _sampled_mu(E_keV, xi, group):
    _, start, length, logE, _, cdf, pdf, mu, guide = group
    return np.array(
        [
            0.5
            * (
                1.0
                - _sample_cos_theta_elsepa(
                    E_keV, x, logE, cdf, pdf, mu, guide, start[0, 0], length[0, 0]
                )
            )
            for x in xi
        ]
    )


def _node_quantiles(xi, group, row):
    *_, cdf, pdf, mu, guide = group
    return np.array([_elsepa_invert_row(cdf, pdf, mu, guide, row, x) for x in xi])


def test_geometric_mix_is_exact_at_the_ends_and_zero_at_a_zero_quantile():
    assert _geometric_quantile_mix(0.3, 0.07, 0.0) == 0.3
    assert _geometric_quantile_mix(0.3, 0.07, 1.0) == 0.07
    assert _geometric_quantile_mix(0.0, 0.07, 0.5) == 0.0
    assert _geometric_quantile_mix(0.04, 0.01, 0.5) == pytest.approx(0.02, rel=1e-15)


def test_sampling_reproduces_the_nodes_and_is_monotone_between_them(reference):
    """The geometric mix keeps each node's law and stays monotone in ``xi`` (#1426)."""
    group = _group(_sr_table(14.0, [30.0, 120.0], reference.mu))
    xi = np.linspace(0.0, 1.0 - 1e-12, 2001)

    for row, node_keV in enumerate((30.0, 120.0)):
        np.testing.assert_allclose(
            _sampled_mu(node_keV, xi, group),
            _node_quantiles(xi, group, row),
            rtol=1e-14,
            atol=1e-16,  # mu = (1 - cos)/2 keeps cos's absolute roundoff
        )
    between = _sampled_mu(60.0, xi, group)
    assert np.all(np.diff(between) >= 0.0)
    assert between[0] == 0.0
    assert between[-1] <= 1.0


def test_geometric_mix_recovers_the_screened_rutherford_midpoint(reference):
    """Limiting case: ``mu(xi) = a xi / (1 + a - xi)`` with ``a ~ 1/E``.

    Nodes at 30 and 120 keV bracket 60 keV at ``f = 1/2``. Away from the
    tail ``mu ~ a xi / (1 - xi)``, which the geometric mix reproduces
    exactly; only the saturating tail ``mu -> 1``, which carries the
    ``ln(1/a)`` of ``<1 - cos> = 2a[(1+a)ln(1+1/a) - 1]``, is mixed
    approximately: -1.7 % on this 4x interval, against +18 % for the linear
    quantile mix used before #1426 (convexity of ``a`` in ``ln E``). Both
    errors scale as ``(Delta ln E)**2``.
    """
    Z, E_keV = 14.0, 60.0
    group = _group(_sr_table(Z, [30.0, 120.0], reference.mu))
    alpha = 3.4e-3 * Z**0.67 / E_keV
    expected = 2.0 * alpha * ((1.0 + alpha) * np.log1p(1.0 / alpha) - 1.0)
    xi = (np.arange(200_000) + 0.5) / 200_000  # stratified: deterministic quadrature

    geometric = 2.0 * _sampled_mu(E_keV, xi, group).mean()
    nodes = _node_quantiles(xi, group, 0), _node_quantiles(xi, group, 1)
    linear = 2.0 * (0.5 * nodes[0] + 0.5 * nodes[1]).mean()

    assert geometric == pytest.approx(expected, rel=2.5e-2)
    assert linear / expected - 1.0 > 0.15
    assert abs(geometric / expected - 1.0) < 0.15 * abs(linear / expected - 1.0)


def test_packing_rejects_mismatched_grids_and_layers(reference):
    table = _two_node_table(reference)
    other = dict(table, mu=reference.mu * 0.5, dcs_cm2_sr=table["dcs_cm2_sr"])

    with pytest.raises(ValueError, match="angular grid"):
        pack_elsepa_tables([[table, other]], [np.array([1.0, 1.0])])
    with pytest.raises(ValueError, match="one table per element"):
        pack_elsepa_tables([[table]], [np.array([1.0, 1.0])])


@njit(cache=False)
def _bisect_invert_row(cdf, pdf, mu, row, xi):
    """Pre-#826 full-row bisection inversion, kept verbatim as the exactness oracle."""
    n = mu.size
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cdf[row, mid] <= xi:
            lo = mid
        else:
            hi = mid
    dmu = mu[lo + 1] - mu[lo]
    p0 = pdf[row, lo]
    p1 = pdf[row, lo + 1]
    r = xi - cdf[row, lo]
    b = dmu * p0
    disc = b * b + 2.0 * dmu * (p1 - p0) * r
    if disc < 0.0:
        disc = 0.0
    denom = b + np.sqrt(disc)
    t = 2.0 * r / denom if denom > 0.0 else 0.0
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return mu[lo] + t * dmu


@njit(cache=False)
def _count_guided_mismatches(cdf, pdf, mu, guide, xi_rows):
    """Rows x draws where the guided and full bisections differ in any bit."""
    bad = 0
    for row in range(cdf.shape[0]):
        for xi in xi_rows[row]:
            a = _elsepa_invert_row(cdf, pdf, mu, guide, row, xi)
            b = _bisect_invert_row(cdf, pdf, mu, row, xi)
            if a != b and not (np.isnan(a) and np.isnan(b)):
                bad += 1
    return bad


def _exactness_draws(cdf, n_dense=1 << 14, seed=826):
    """Per-row draws: a dyadic grid hitting every guide-cell bound, uniforms,
    every CDF node value with both float neighbours, and the 0/1 edges."""
    edges = np.array([0.0, 5e-324, 2.0**-53, 2.0**-30, 0.5, np.nextafter(1.0, 0.0), 1.0 - 2.0**-30])
    dense = np.arange(n_dense) / n_dense
    uniform = np.random.default_rng(seed).random(n_dense)
    rows = []
    for row in cdf:
        nodes = np.concatenate([row, np.nextafter(row, -1.0), np.nextafter(row, 2.0)])
        draws = np.concatenate([edges, dense, uniform, nodes])
        rows.append(draws[(draws >= 0.0) & (draws < 1.0)])
    width = max(r.size for r in rows)
    return np.vstack([np.pad(r, (0, width - r.size), constant_values=0.5) for r in rows])


def _assert_guided_inversion_is_exact(cdf, pdf, mu, cells=None):
    guide = elsepa_guide_table(cdf) if cells is None else elsepa_guide_table(cdf, cells)
    # In the interpreted sweep, visit each guide boundary and midpoint on
    # every released row, plus uniforms, CDF nodes, neighbours and endpoints.
    # Compiled CPU and CUDA keep the denser stress grid.
    if cells is None and interpreted_cpu():
        xi_rows = _exactness_draws(cdf, n_dense=2 * (guide.shape[1] - 1))
    else:
        xi_rows = _exactness_draws(cdf)
    assert _count_guided_mismatches(cdf, pdf, mu, guide, xi_rows) == 0


@pytest.mark.parametrize("cells", [None, 1, 2, 64, 1024, 4096])
def test_guided_inversion_is_bitwise_the_full_bisection(reference, cells):
    """Ties, zero-mass panels and a flat tail select the bisection's panel."""
    dcs = np.vstack([reference.dcs_cm2_sr, reference.dcs_cm2_sr])
    dcs[1, 40:90] = 0.0  # zero-mass panels: repeated CDF values
    dcs[1, -60:] = 0.0  # zero-mass tail: CDF reaches 1 before the last node
    pdf, cdf = elsepa_angular_pdf(reference.mu, dcs)
    assert np.any(np.diff(cdf[1]) == 0.0)

    _assert_guided_inversion_is_exact(cdf, pdf, reference.mu, cells)


def test_guided_search_handles_out_of_range_draws(reference):
    pdf, cdf = elsepa_angular_pdf(reference.mu, reference.dcs_cm2_sr)
    guide = elsepa_guide_table(cdf)
    for xi in (-0.25, -0.0, 1.0, 1.5, np.inf, -np.inf, np.nan):
        guided = _elsepa_invert_row(cdf, pdf, reference.mu, guide, 0, xi)
        full = _bisect_invert_row(cdf, pdf, reference.mu, 0, xi)
        assert np.array_equal([guided], [full], equal_nan=True), xi


def test_guide_table_rejects_bad_cell_counts_and_decreasing_cdfs(reference):
    _, cdf = elsepa_angular_pdf(reference.mu, reference.dcs_cm2_sr)
    with pytest.raises(ValueError, match="power of two"):
        elsepa_guide_table(cdf, 1000)
    broken = cdf.copy()
    broken[0, 10] = broken[0, 12]
    with pytest.raises(ValueError, match="non-decreasing"):
        elsepa_guide_table(broken)


def _released_tables():
    from pyrite.xsgen.elsepa.release import release_index_path
    from pyrite.xsgen.store import resolve

    tables = []
    for projectile in ("electron", "positron"):
        index = json.loads(release_index_path(projectile=projectile).read_text())
        for entry in index["tables"]:
            stored = resolve(entry["key"])
            if stored is None:
                pytest.skip(f"released {projectile} ELSEPA tables are not installed")
            tables.append(stored)
    return tables


@pytest.mark.slow
def test_guided_inversion_is_exact_on_every_released_table():
    """Acceptance of #826 on the CPU: every row of every released table."""
    tables = _released_tables()
    for stored in tables:
        arrays = stored.arrays()
        pdf, cdf = elsepa_angular_pdf(arrays["mu"], arrays["dcs_cm2_sr"])
        _assert_guided_inversion_is_exact(cdf, pdf, np.ascontiguousarray(arrays["mu"]))


_SI_N = 0.04994


def _run(core, **kwargs):
    return simulate_trajectories(
        30.0,
        4000,
        2.0e5,
        composition=[("Si", _SI_N)],
        E_cut_keV=5.0,
        seed=11,
        transport_core=core,
        **kwargs,
    )


@pytest.mark.parametrize("core", ["lockstep", "per-electron"])
def test_sr_shaped_elsepa_tables_reproduce_sr_transport(reference, core):
    """End to end: identical physics through the two samplers agrees statistically."""
    energies = np.geomspace(4.0, 40.0, 41)
    table = _sr_table(14.0, energies, reference.mu)

    sr = _run(core, elastic_model="sr")
    elsepa = _run(core, elastic_model="elsepa", elastic_tables=[[table]])

    n = sr["Ne"]
    p_sr, p_el = sr["n_backscattered"] / n, elsepa["n_backscattered"] / n
    sigma = np.sqrt(p_sr * (1 - p_sr) / n + p_el * (1 - p_el) / n)
    assert abs(p_sr - p_el) < 4.0 * sigma, (p_sr, p_el)
    mean_sr = sr["L_ang"].sum() / n
    mean_el = elsepa["L_ang"].sum() / n
    assert mean_el == pytest.approx(mean_sr, rel=0.03)


@pytest.mark.parametrize("core", ["lockstep", "per-electron"])
def test_coarse_sr_tables_keep_the_analytic_backscatter(reference, core):
    """End to end on a deliberately coarse SR-shaped table (#1426).

    Three nodes over 4-40 keV: the linear quantile mix used before #1426
    overshot ``<mu>`` between nodes and raised backscatter by more than 0.005
    here; the geometric mix restores the analytic SR transport.
    """
    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 3), reference.mu)

    sr = _run(core, elastic_model="sr")
    coarse = _run(core, elastic_model="elsepa", elastic_tables=[[table]])

    n = sr["Ne"]
    p_sr, p_coarse = (r["n_backscattered"] / n for r in (sr, coarse))
    sigma = np.sqrt(2.0 * p_sr * (1 - p_sr) / n)
    assert abs(p_coarse - p_sr) < 3.0 * sigma, (p_sr, p_coarse)


def test_elsepa_requires_tables_and_covering_energies(reference):
    table = _sr_table(14.0, np.geomspace(6.0, 40.0, 11), reference.mu)

    with pytest.raises(ValueError, match="elastic_tables is only valid"):
        _run("lockstep", elastic_model="sr", elastic_tables=[[table]])
    with pytest.raises(ValueError, match="within ELSEPA table"):
        _run("lockstep", elastic_model="elsepa", elastic_tables=[[table]])


def test_flight_diagnostics_use_the_elsepa_hazard(reference):
    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 41), reference.mu)

    out = _run(
        "lockstep", elastic_model="elsepa", elastic_tables=[[table]], collect_diagnostics=True
    )

    summary = out["transport_diagnostics"]
    assert summary["n_flights"] == out["L_ang"].size
    assert np.isfinite(summary["relative_hazard_change"]["max"])


def _require_cuda():
    cupy = pytest.importorskip("cupy")
    try:
        has_cuda = cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        has_cuda = False
    if not has_cuda:
        pytest.skip("no CUDA device")


@pytest.mark.hardware
@pytest.mark.usefixtures("fp64_transport")  # ulp parity needs the FP64 kernel, not mixed
def test_cuda_elsepa_first_step_matches_the_cpu_reference(reference):
    """Same stream, same draw order: the first row agrees to a few ulp."""
    _require_cuda()
    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 41), reference.mu)
    kwargs = dict(elastic_model="elsepa", elastic_tables=[[table]])

    cpu = _run("per-electron", **kwargs)
    gpu = _run("cuda", **kwargs)

    first_cpu = np.flatnonzero(np.r_[True, np.diff(cpu["electron_id"]) != 0])
    first_gpu = np.flatnonzero(np.r_[True, np.diff(gpu["electron_id"]) != 0])
    np.testing.assert_allclose(
        gpu["L_ang"][first_gpu], cpu["L_ang"][first_cpu], rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        gpu["v_hat"][first_gpu[1:] - 1], cpu["v_hat"][first_cpu[1:] - 1], rtol=0.0, atol=1e-9
    )


@pytest.mark.hardware
def test_cuda_elsepa_agrees_statistically_with_the_cpu_core(reference):
    _require_cuda()
    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 41), reference.mu)
    kwargs = dict(elastic_model="elsepa", elastic_tables=[[table]])

    cpu = _run("per-electron", **kwargs)
    gpu = _run("cuda", **kwargs)

    n = cpu["Ne"]
    p_cpu, p_gpu = cpu["n_backscattered"] / n, gpu["n_backscattered"] / n
    sigma = np.sqrt(p_cpu * (1 - p_cpu) / n + p_gpu * (1 - p_gpu) / n)
    assert abs(p_cpu - p_gpu) < 4.0 * sigma
    assert gpu["L_ang"].sum() / n == pytest.approx(cpu["L_ang"].sum() / n, rel=0.03)


def _cuda_guided_and_bisected(cdf, pdf, mu, xi_rows):
    """Device guided inversion and the pre-#826 device bisection, per (row, draw)."""
    import cupy

    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport import _jit_device as dev

    @jit.rawkernel(device=True)
    def bisect(cdf, pdf, mu, n_mu, row, xi):
        base = row * n_mu
        lower_idx = dev.I32_ZERO
        upper_idx = n_mu - dev.I32_ONE
        while upper_idx - lower_idx > dev.I32_ONE:
            mid_idx = (lower_idx + upper_idx) // dev.I32_TWO
            if cdf[base + mid_idx] <= xi:
                lower_idx = mid_idx
            else:
                upper_idx = mid_idx
        mu_width = mu[lower_idx + dev.I32_ONE] - mu[lower_idx]
        lower_pdf = pdf[base + lower_idx]
        upper_pdf = pdf[base + lower_idx + dev.I32_ONE]
        interval_probability = xi - cdf[base + lower_idx]
        scaled_lower_pdf = mu_width * lower_pdf
        discriminant = (
            scaled_lower_pdf * scaled_lower_pdf
            + dev.F64_TWO * mu_width * (upper_pdf - lower_pdf) * interval_probability
        )
        if discriminant < dev.F64_ZERO:
            discriminant = dev.F64_ZERO
        inversion_denominator = scaled_lower_pdf + cupy.sqrt(discriminant)
        interval_fraction = dev.F64_ZERO
        if inversion_denominator > dev.F64_ZERO:
            interval_fraction = dev.F64_TWO * interval_probability / inversion_denominator
        if interval_fraction < dev.F64_ZERO:
            interval_fraction = dev.F64_ZERO
        if interval_fraction > dev.F64_ONE:
            interval_fraction = dev.F64_ONE
        return mu[lower_idx] + interval_fraction * mu_width

    @jit.rawkernel()
    def probe(cdf, pdf, mu, n_mu, guide, cells, xi, n_xi, n_total, guided, full):
        i = np.int32(jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x)
        if i < n_total:
            row = i // n_xi
            guided[i] = dev._elsepa_invert_row(cdf, pdf, mu, n_mu, guide, cells, row, xi[i])
            full[i] = bisect(cdf, pdf, mu, n_mu, row, xi[i])

    guide = elsepa_guide_table(cdf)
    n_total = xi_rows.size
    guided = cupy.empty(n_total, dtype=cupy.float64)
    full = cupy.empty(n_total, dtype=cupy.float64)
    probe(
        ((n_total + 127) // 128,),
        (128,),
        (
            cupy.asarray(cdf.reshape(-1)),
            cupy.asarray(pdf.reshape(-1)),
            cupy.asarray(mu),
            np.int32(mu.size),
            cupy.asarray(guide.reshape(-1)),
            np.int32(guide.shape[1] - 1),
            cupy.asarray(xi_rows.reshape(-1)),
            np.int32(xi_rows.shape[1]),
            np.int32(n_total),
            guided,
            full,
        ),
    )
    return guided.get(), full.get()


@pytest.mark.hardware
def test_cuda_guided_inversion_is_bitwise_the_device_bisection(reference):
    """#826 on the device: synthetic ties and zero-mass panels, then every
    released table when installed."""
    _require_cuda()
    dcs = np.vstack([reference.dcs_cm2_sr, reference.dcs_cm2_sr])
    dcs[1, 40:90] = 0.0
    dcs[1, -60:] = 0.0
    pdf, cdf = elsepa_angular_pdf(reference.mu, dcs)
    cases = [(cdf, pdf, reference.mu)]
    try:
        released = _released_tables()
    except pytest.skip.Exception:
        released = []
    for stored in released:
        arrays = stored.arrays()
        pdf, cdf = elsepa_angular_pdf(arrays["mu"], arrays["dcs_cm2_sr"])
        cases.append((cdf, pdf, np.ascontiguousarray(arrays["mu"])))

    for cdf, pdf, mu in cases:
        guided, full = _cuda_guided_and_bisected(cdf, pdf, mu, _exactness_draws(cdf))
        assert np.array_equal(guided.view(np.uint64), full.view(np.uint64))


def test_pre_adapter_seeded_elsepa_baseline(reference):
    from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
    from tests.helpers.photon_mode_off import exercise_photon_reference
    from tests.helpers.physics_baseline import assert_output_baseline, transport_signature

    exercise_photon_reference(seed=485)
    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 41), reference.mu)
    segments = simulate_trajectories(
        30.0,
        4,
        2000.0,
        element="Si",
        n_atoms_per_ang3=0.05,
        seed=485,
        E_cut_keV=5.0,
        elastic_model="elsepa",
        elastic_tables=[[table]],
        transport_core="lockstep",
    )
    assert_output_baseline("elsepa", transport_signature(segments))


@pytest.mark.parametrize("model,expected", [("mott", "lut"), ("elsepa", "exact")])
def test_cuda_elastic_factory_selection_with_cpu_stubs(reference, monkeypatch, model, expected):
    """Factory reachability only: ELSEPA bypasses enabled LUT configuration."""
    import sys
    from types import SimpleNamespace

    from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories

    class ReachedFactory(Exception):
        pass

    def factory(route):
        def launch(_config=None, _precision="fp64", *, cone=False):
            assert not cone
            raise ReachedFactory(route)

        return launch

    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "pyrite.montecarlo.transport._jit_launch",
        SimpleNamespace(
            make_cuda_transport_core=factory("exact"),
            make_cuda_transport_lut_core=factory("lut"),
            TransportKernelConfig=lambda nthreads: nthreads,
        ),
    )
    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 41), reference.mu)
    kwargs = {"elastic_tables": [[table]]} if model == "elsepa" else {}
    with pytest.raises(ReachedFactory, match=expected):
        simulate_trajectories(
            30.0,
            4,
            2000.0,
            element="Si",
            n_atoms_per_ang3=0.05,
            seed=485,
            E_cut_keV=5.0,
            elastic_model=model,
            transport_core="cuda",
            **kwargs,
        )


def test_preparation_adapter_preserves_seeded_elsepa_baseline(reference, monkeypatch):
    """The new kwargs path reproduces the pre-adapter CPU fixture exactly."""
    from types import SimpleNamespace

    from pyrite.montecarlo.runner.case_tables import _case_elastic_kwargs
    from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
    from tests.helpers.physics_baseline import assert_output_baseline, transport_signature

    table = _sr_table(14.0, np.geomspace(4.0, 40.0, 41), reference.mu)
    monkeypatch.setattr(
        "pyrite.xsgen.elsepa.catalog.resolve_layer_tables",
        lambda composition: (SimpleNamespace(arrays=table, tables=()),),
    )
    kwargs = _case_elastic_kwargs({"elastic_model": "elsepa", "composition": [("Si", 0.05)]})
    segments = simulate_trajectories(
        30.0,
        4,
        2000.0,
        element="Si",
        n_atoms_per_ang3=0.05,
        seed=485,
        E_cut_keV=5.0,
        transport_core="lockstep",
        **kwargs,
    )
    assert_output_baseline("elsepa", transport_signature(segments))
