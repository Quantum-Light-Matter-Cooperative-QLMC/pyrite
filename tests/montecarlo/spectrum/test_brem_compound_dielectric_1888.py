"""Actual-source compound B9 regression at cell and downstream underflow boundaries."""

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _brem_compound_shared as compound
from pyrite.montecarlo.spectrum import _brem_cuda_p0 as p0

_EVALUATE = r"""
double evaluate(double ds, double density, double path, double q, double track) {
    const double zero[] = {0.}, fraction[] = {0.,0.}, top[] = {1.,1.};
    const float zero32[] = {0.f};
    const unsigned char shallow[] = {1}, admitted[] = {1,0};
    const double values[] = {ds,ds,ds,0.,0.,0.}, slopes[6] = {};
    const double nominal[] = {0.,.5,1.}, inv[] = {2.,2.};
    const double scale[] = {1.,1.}, densities[] = {density,0.};
    const Row row = {10.,.1,9.0000003};
    int hint = -1;
    const double value = compound_cell(
        zero,zero,zero,zero32,zero32,zero32,shallow,values,values,fraction,top,top,
        admitted,values,slopes,nominal,inv,scale,densities,1,1,1,3,2,1.,0,0,1.,row,
        path,hint,q,track);
    return (value*q)*track;
}
"""


@pytest.fixture(scope="module", params=[False, True], ids=["dielectric", "combined"])
def host_compound_dielectric(request, tmp_path_factory):
    """Both arms execute shallow FP32 attenuation; only the candidate mixes dielectric."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the host device-source test")
    directory = tmp_path_factory.mktemp("compound-dielectric")
    source, library = directory / "cells.cpp", directory / "cells.so"
    scalar = p0._SOURCE.split('extern "C" __global__ void spectrum', 1)[0]
    cells = compound._COMPOUND.split('extern "C" __global__ void compound_spectrum', 1)[0]
    prelude = (
        "#include <cmath>\n#define __device__\n#define __forceinline__ inline\n"
        "#define COMPOUND_J 2\n#define COMPOUND_EACH\n#define P0_ATTENUATION\n"
    )
    candidate_flags = "#define P0_DIELECTRIC\n"
    if request.param:
        candidate_flags += "#define COMPOUND_COEFFICIENTS\n"
    source.write_text(
        prelude
        + "namespace reference {\n"
        + scalar
        + cells
        + _EVALUATE
        + "\n}\n"
        + candidate_flags
        + "namespace candidate {\n"
        + scalar
        + cells
        + _EVALUATE
        + "\n}\n"
        + 'extern "C" double score(bool mixed, double ds, double density, double path,\n'
        + "    double q, double track) {\n"
        + "    return mixed ? candidate::evaluate(ds,density,path,q,track)\n"
        + "                 : reference::evaluate(ds,density,path,q,track);\n}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
         str(source), "-o", str(library)],
        check=True, capture_output=True,
    )  # fmt: skip
    score = ctypes.CDLL(str(library)).score
    score.argtypes = [ctypes.c_bool] + [ctypes.c_double] * 5
    score.restype = ctypes.c_double
    return score


def test_host_compound_executes_mixed_dielectric(host_compound_dielectric):
    reference = host_compound_dielectric(False, 1.0, 1e-24, 1.0, 1.0, 1.0)
    actual = host_compound_dielectric(True, 1.0, 1e-24, 1.0, 1.0, 1.0)
    assert actual != reference and actual > 0
    assert actual == pytest.approx(reference, rel=5 * 2.0**-24)


@pytest.mark.parametrize("placement", ["ds", "density", "path", "q", "track", "q_then_track"])
def test_host_compound_keeps_underflow_support(host_compound_dielectric, placement):
    smallest = np.nextafter(0.0, 1.0)
    values = dict(ds=1.0, density=1e-24, path=1.0, q=1.0, track=1.0)
    if placement == "density":
        values.update(ds=5e-24, density=smallest)
    elif placement == "q_then_track":
        values.update(q=2.0**-500, track=(5 * smallest) / 2.0**-500)
    else:
        values[placement] = 5 * smallest
    for multiplier in (1, 2):
        operands = (
            values["ds"] * multiplier,
            *(values[name] for name in ("density", "path", "q", "track")),
        )
        reference = host_compound_dielectric(False, *operands)
        actual = host_compound_dielectric(True, *operands)
        assert (reference == 0.0) == (multiplier == 1)
        assert actual == reference
