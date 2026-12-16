"""Mixed-precision build of the exact CUDA transport kernel (#838).

The transpile tests need CuPy but no device: they check that the default build
has no narrowing cast and that every FP32 helper twin is free of ``double``.
The comparisons run the mixed kernel on a device through ``pyrite remote``.
They pin its contracts: it runs, its continuation schedule is still exact, and
it tracks the FP64 kernel at rounding scale. They are not the #510 refinement
gates.

Validation: gpu-mixed-precision-tables
Validation: gpu-mixed-precision-math
"""

import importlib.util
import re

import numpy as np
import pytest

from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories

try:  # pragma: no cover - depends on the machine, not the branch
    import cupy

    _HAS_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_CUDA = False

requires_cuda = pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device")
# Transpiling needs CuPy installed, not a device.
requires_cupy = pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="no CuPy")

# Kernel parameter types as `run_transport_kernel` passes them; every array
# not listed is float64. Only the transpiler sees these, so no device is used.
_SCALARS = {
    np.int32: [
        "e_start",
        "e_count",
        "cap",
        "max_steps",
        "n_layers",
        "elastic_model_code_arg",
        "energy_model_code_arg",
        "finite_footprint_arg",
        "sbethe_on_arg",
        "sbethe_width",
        "max_el",
        "el_n_mu",
        "el_guide_cells",
        "straggle_on_arg",
        "inelastic_on_arg",
        "il_width",
        "il_max_ch",
        "sec_on_arg",
        "rad_on_arg",
        "rad_max_el",
        "rad_max_t",
        "rad_n_red",
        "cont_on_arg",
        "mixed_on_arg",
    ],
    np.float64: [
        "max_dE_frac",
        "z_total",
        "width_ang",
        "height_ang",
        "il_cutoff_eV",
        "rad_cutoff_eV",
        "mix_c2",
    ],
}
_ARRAYS = {
    np.uint64: ["stream_key", "il_keys", "rad_keys", "cont_u64"],
    np.uint8: ["alive", "mott_has_table"],
    np.int32: [
        "L_sbethe_n",
        "L_nel",
        "mott_start",
        "mott_len",
        "el_start",
        "el_len",
        "el_guide",
        "seg_id",
        "seg_lay",
        "seg_flight",
        "seg_substep",
        "seg_count",
        "il_n",
        "il_nch",
        "il_ch_branch",
        "rad_nel",
        "rad_nt",
        "rad_z",
        "cont_slots",
        "cont_i32",
    ],
    np.int16: ["il_ch_code", "seg_hard_ch", "seg_rad_Z"],
    np.int8: ["seg_event", "exit_code"],
}
# ELSEPA, midpoint, SBETHE, straggling, shell, coupled radiative, continuation;
# the same with mixed elastic transport; and Mott, midpoint, straggling.
_SWITCHES = [
    (2, 1, 0, 1, 1, 1, 1, 1),
    (2, 1, 0, 1, 1, 1, 1, 1, 1),
    (1, 1, 0, 0, 1, 0, 0, 0),
]


def _transpile(switches, precision):
    from cupyx.jit import _compile as jit_compile
    from cupyx.jit import _cuda_types

    from pyrite.montecarlo.transport import _jit_kernel_variants as variants
    from pyrite.montecarlo.transport._jit_precision import MIXED_TABLES

    kernel = variants.transport_kernel_variant(
        variants.TransportKernelSwitches(*switches), precision
    )
    code = kernel._func.__code__
    in_types = []
    for name in code.co_varnames[: code.co_argcount]:
        scalar = next((t for t, names in _SCALARS.items() if name in names), None)
        if scalar is not None:
            in_types.append(_cuda_types.Scalar(scalar))
            continue
        dtype = next((t for t, names in _ARRAYS.items() if name in names), np.float64)
        if precision == "mixed" and name in MIXED_TABLES:
            dtype = np.float32
        in_types.append(_cuda_types.CArray(np.dtype(dtype), 1, True, True))
    return jit_compile.transpile(
        kernel._func, ['extern "C"', "__global__"], kernel._mode, tuple(in_types), _cuda_types.void
    ).code


def _device_functions(code):
    """``{base name: (signature, body)}`` of every generated device function."""
    out = {}
    for match in re.finditer(r"^__device__ [^(]*? (\w+)\((.*?)\) \{", code, re.MULTILINE):
        depth, end = 1, match.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(code[end], 0)
            end += 1
        out[re.sub(r"_\d+$", "", match.group(1))] = (match.group(0), code[match.end() : end])
    return out


@requires_cupy
@pytest.mark.parametrize("switches", _SWITCHES)
def test_mixed_helpers_compute_in_fp32_and_fp64_build_never_narrows(switches):
    from pyrite.montecarlo.transport._jit_precision import MIXED_HELPERS

    fp64 = _transpile(switches, "fp64")
    mixed = _transpile(switches, "mixed")
    # `table_real`/`math_real` are identity casts in the default build.
    assert "(float)" not in fp64 and "<float" not in fp64
    # Only the primary rotation shares its two FP64 reciprocal square roots.
    assert "rsqrt(" not in fp64
    assert mixed.count("rsqrt(") == 2
    assert re.search(r"double inv_basis_u_norm = \(?rsqrt\(basis_u_sq\)", mixed)
    assert re.search(r"double inv_direction_norm = \(?rsqrt\(direction_sq\)", mixed)
    helpers = {name for names in MIXED_HELPERS.values() for name in names}
    functions = _device_functions(mixed)
    called = helpers & functions.keys()
    assert called
    for name in called:
        signature, body = functions[name]
        if name == "_elsepa_quantile_mu":
            # The ELSEPA deviate arrives FP64; only its tail 1 - xi is narrowed (#1013).
            assert signature.endswith("double xi) {"), signature
            signature = signature.removesuffix("double xi) {")
        if name == "_rad_sample_layer_photon":
            # Accumulate element rates in FP64, with FP32 tables and sampling.
            assert "(double target, float uniform," in signature
            assert "double cumulative" in body
            assert signature.count("CArray<float,") == 6
            assert {"_rad_moment", "_rad_sample_photon_eV"} <= called
            continue
        assert "double" not in signature + body, name
    assert {"_elsepa_quantile_mu", "_elsepa_invert_tail"} <= called or switches[0] != 2
    assert "_elsepa_invert_row" not in functions
    # Helpers outside the set keep FP64: no draw or stopping power is narrowed.
    assert functions["_stream_uniform"][0].startswith("__device__ double")
    body = mixed.split("__global__")[1]
    assert "log((float)" in body
    assert "pyrite_flight_log" not in fp64
    expected = (1 + int(bool(switches[6]))) if cupy.cuda.runtime.is_hip else 0
    assert body.count("pyrite_flight_log(_stream_uniform") == expected
    if switches[5]:
        assert "log(_stream_uniform" in body  # Hard-inelastic draws retain libm.


@requires_cupy
@pytest.mark.parametrize("precision", ["fp64", "mixed"])
def test_mixed_elastic_folds_out_of_the_other_variants(precision):
    assert "_mixed_" not in _transpile(_SWITCHES[0], precision)
    assert "_mixed_hinge_mu" in _transpile(_SWITCHES[1], precision)


@requires_cupy
def test_fp64_precision_adds_no_globals():
    from pyrite.montecarlo.transport import _jit_kernel
    from pyrite.montecarlo.transport._jit_precision import fp32_twins, precision_globals

    assert precision_globals("fp64") == {}
    assert _jit_kernel.table_real is np.float64 and _jit_kernel.math_real is np.float64
    twins = fp32_twins()
    for twin in twins.values():
        namespace = twin._func.__globals__
        assert not any(isinstance(value, np.float64) for value in namespace.values())
        for name, other in twins.items():
            if name in namespace:
                assert namespace[name] is other
    with pytest.raises(ValueError, match="transport precision"):
        precision_globals("fp32")


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"transport_core": "per-electron"}, "requires transport_core='cuda'"),
        ({"transport_precision": "fp32"}, "transport_precision must be one of"),
    ],
)
def test_mixed_precision_is_refused_off_the_cuda_core(kw, message):
    with pytest.raises(ValueError, match=message):
        simulate_trajectories(
            E0_keV=30.0,
            Ne=4,
            thickness_ang=1.0e4,
            element="C",
            n_atoms_per_ang3=0.176,
            elastic_model="sr",
            radiative_model="uncoupled",
            **({"transport_precision": "mixed", "transport_core": "cuda"} | kw),
        )


def _cases():
    from tests.montecarlo.transport.test_transport_continuation_cuda import (
        NO_LUT,
        _elsepa,
        _radiative,
        _shell,
    )
    from tests.montecarlo.transport.test_transport_kernel_variants_cuda import _sbethe_elsepa

    return {
        "elsepa-midpoint": (_elsepa, {"Ne": 400}),
        "mott": (_elsepa, {"elastic_model": "mott", "transport_lut_config": NO_LUT, "Ne": 200}),
        "sr-radiative": (_radiative, {}),
        "shell-all": (_shell, {"secondaries": True, "straggling": True, "radiative": True}),
        "elsepa-sbethe-radiative": (_sbethe_elsepa, {"Ne": 300}),
    }


CASE_IDS = ["elsepa-midpoint", "mott", "sr-radiative", "shell-all", "elsepa-sbethe-radiative"]


def _host(value):
    return cupy.asnumpy(value) if isinstance(value, cupy.ndarray) else value


@pytest.mark.hardware
@requires_cuda
@pytest.mark.parametrize("case", CASE_IDS)
def test_mixed_tracks_fp64_at_rounding_scale(case):
    from tests.montecarlo.transport.test_transport_continuation_cuda import REFERENCE

    run, kw = _cases()[case]
    fp64 = run(REFERENCE, transport_precision="fp64", **kw)
    mixed = run(REFERENCE, transport_precision="mixed", **kw)
    for name in ("L_ang", "E_end_keV"):
        values = _host(mixed[name])
        assert np.isfinite(values).all(), name
    # The mixed kernel ran: trajectories diverge at rounding scale. Path length
    # alone can stay bitwise (Mott: FP64 rates and stopping, histories ending
    # at the cutoff), so look for a difference in any returned array.
    arrays = [k for k, v in fp64.items() if isinstance(_host(v), np.ndarray)]
    assert any(not np.array_equal(_host(fp64[k]), _host(mixed[k])) for k in arrays)
    ne = kw.get("Ne", 200)
    for name in ("n_transmitted", "n_backscattered"):
        # A few histories may change outcome; a gross bias would move many.
        assert abs(int(mixed[name]) - int(fp64[name])) <= max(3, ne // 20), name
    path = float(np.sum(_host(fp64["L_ang"])))
    assert abs(float(np.sum(_host(mixed["L_ang"]))) - path) <= 0.05 * path


@pytest.mark.hardware
@requires_cuda
@pytest.mark.parametrize("case", ["elsepa-sbethe-radiative", "shell-all"])
def test_mixed_continuation_matches_full_history(case):
    from tests.montecarlo.transport.test_transport_continuation_cuda import (
        REFERENCE,
        _assert_identical,
        _continued,
    )

    run, kw = _cases()[case]
    kw = kw | {"transport_precision": "mixed"}
    _assert_identical(run(REFERENCE, **kw), run(_continued(7, 37), **kw))


@pytest.mark.hardware
@requires_cuda
def test_mixed_precision_needs_the_specialized_kernel(monkeypatch):
    from pyrite.montecarlo.transport import _jit_launch
    from tests.montecarlo.transport.test_transport_continuation_cuda import REFERENCE, _elsepa

    monkeypatch.setattr(_jit_launch, "_SPECIALIZE_TRANSPORT_KERNEL", False)
    with pytest.raises(ValueError, match="specialized kernel"):
        _elsepa(REFERENCE, Ne=8, transport_precision="mixed")


# Top stratum of the ELSEPA deviate probed below (#1013). A binary32 deviate
# rounds its top 2^-25 to 1, the top node of the law, so 1/32 of this stratum
# landed at mu ~ 1 before the tail inversion.
_TAIL_STRATUM = 2.0**-20
# The #821 Si number density, so the muffin-tin production table is resolved.
_SI_NCM = 0.049942993373787194


def _si_elsepa():
    from pyrite.montecarlo.transport.scattering import elsepa_angular_pdf, elsepa_guide_table
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.elsepa.catalog import resolve_layer_tables

    try:
        (entry,) = resolve_layer_tables([("Si", _SI_NCM)])
    except TableNotFoundError:
        pytest.skip("released ELSEPA tables are not installed")
    arrays = dict(entry.arrays)
    mu = np.ascontiguousarray(arrays["mu"], dtype=np.float64)
    pdf, cdf = elsepa_angular_pdf(mu, arrays["dcs_cm2_sr"])
    return np.log(arrays["energy_eV"]), cdf, pdf, mu, elsepa_guide_table(cdf)


def _mixed_quantiles(cdf, pdf, mu, guide, row, fraction, xi):
    """The mixed build's ELSEPA quantile on its own float32 launch tables."""
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport._jit_launch import _float32_table
    from pyrite.montecarlo.transport._jit_precision import fp32_twins

    quantile = fp32_twins()["_elsepa_quantile_mu"]

    @jit.rawkernel()
    def probe(ccdf, pdf, mu, n_mu, guide, cells, row, fraction, xi, n, out):
        i = np.int32(jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x)
        if i < n:
            out[i] = quantile(ccdf, pdf, mu, n_mu, guide, cells, row, fraction, xi[i])

    n = xi.size
    out = cupy.empty(n, dtype=cupy.float32)
    probe(
        ((n + 127) // 128,),
        (128,),
        (
            _float32_table(cupy.asarray(cdf.reshape(-1)), True),
            _float32_table(cupy.asarray(pdf.reshape(-1))),
            _float32_table(cupy.asarray(mu)),
            np.int32(mu.size),
            cupy.asarray(guide.reshape(-1)),
            np.int32(guide.shape[1] - 1),
            np.int32(row),
            np.float32(fraction),
            cupy.asarray(xi),
            np.int32(n),
            out,
        ),
    )
    return out.get().astype(np.float64)


@pytest.mark.hardware
@requires_cuda
@pytest.mark.parametrize("energy_MeV", [10.0, 30.0])
def test_mixed_elsepa_tail_matches_fp64_above_mu_099(energy_MeV):
    """#1013: on the Si production table, the top 2^-20 of the deviate maps to
    the true tail. FP64 is the host inversion of the same stratified draws;
    before the fix the mixed quantile put 2048 of 65536 draws at mu ~ 1."""
    from pyrite.montecarlo.transport.scattering import _elsepa_invert_row

    log_e, cdf, pdf, mu, guide = _si_elsepa()
    log_query = np.log(energy_MeV * 1e6)
    row = int(np.searchsorted(log_e, log_query, side="right")) - 1
    fraction = (log_query - log_e[row]) / (log_e[row + 1] - log_e[row])
    n = 1 << 16
    xi = 1.0 - _TAIL_STRATUM * (np.arange(n) + 0.5) / n
    fp64 = np.array(
        [
            (1.0 - fraction) * _elsepa_invert_row(cdf, pdf, mu, guide, row, x)
            + fraction * _elsepa_invert_row(cdf, pdf, mu, guide, row + 1, x)
            for x in xi
        ]
    )
    mixed = _mixed_quantiles(cdf, pdf, mu, guide, row, np.float32(fraction), xi)
    above = int(np.count_nonzero(fp64 > 0.99))
    assert abs(int(np.count_nonzero(mixed > 0.99)) - above) <= 2 + above // 100
    # The stratum's first and second moments keep binary32 relative precision.
    np.testing.assert_allclose(mixed.sum(), fp64.sum(), rtol=1e-4)
    np.testing.assert_allclose(np.sum(mixed**2), np.sum(fp64**2), rtol=1e-4)


@pytest.mark.hardware
@requires_cuda
def test_flight_log_preserves_adjacent_draw_order_and_endpoints():
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.transport._jit_precision import _flight_log

    @jit.rawkernel()
    def probe(draws, depths, n):
        i = np.int32(jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x)
        if i < n:
            depths[i] = -_flight_log(draws[i])

    # The first reciprocal correction alone reversed the order near these
    # FP32 ties. Also straddle the mantissa carry and both RNG endpoints.
    scale = 2**53
    centers = np.array([0, 6396214010445825, 6072302609367041, scale - 0x95F6200000000, scale - 1])
    ticks = np.unique(np.clip(centers[:, None] + np.arange(-8, 9), 0, scale - 1))
    draws = ticks.astype(np.float64) / scale
    out = cupy.empty(draws.size, dtype=cupy.float64)
    probe(((draws.size + 127) // 128,), (128,), (cupy.asarray(draws), out, np.int32(draws.size)))
    depth = out.get()
    assert np.isposinf(depth[0])
    assert np.all(depth[1:] > 0)
    assert np.all(np.diff(depth) <= 0)
    np.testing.assert_allclose(depth[1:], -np.log(draws[1:]), rtol=4 * np.finfo(float).eps, atol=0)
