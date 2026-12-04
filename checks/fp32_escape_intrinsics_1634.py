"""Exhaustive device accuracy of the FP32 escape-factor primitives (#1634).

Validation: fp32-escape-depth-admission

The FP32 escape factor ``expf(-min(a, b)) * r(d)`` in ``_brem_cuda_p0`` relies
on an intrinsic allowance of 8u (u = 2^-24) for ``expf``, ``expm1f``, the
division and the product. Vendor ulp tables cover ``expf``/``expm1f`` only on
[-10, 10] (HIP) or state a bound without the device in hand, while admitted
depths reach 32. This check evaluates, on the active CuPy backend (CUDA or
HIP, compiled exactly like the production kernel through ``RawKernel``),
every binary32 ``x`` in [0, 32]:

- ``expf(-x)`` against ``exp(-(double)x)``;
- the kernel's ratio ``x <= .01f ? 1 - x/2 + x*x/6 : -expm1f(-x)/x`` against
  ``-expm1(-(double)x)/(double)x``.

It reports each maximum relative error in units of u with its argument. The
allowance holds when ``expf + ratio + 1 (product) <= 8``. Run remotely in the
``nvidia`` or ``amd`` environment::

    pixi run --as-is -e amd python checks/fp32_escape_intrinsics_1634.py out.json
"""

import argparse
import json
import struct
from pathlib import Path

_SOURCE = r"""
__device__ __forceinline__ void record(unsigned long long* slot, double rel, unsigned int bits) {
    const float scaled = (float)(rel * 16777216.0);
    const unsigned long long key =
        ((unsigned long long)__float_as_uint(scaled) << 32) | bits;
    atomicMax(slot, key);
}
extern "C" __global__ void escape_primitives(
    unsigned int first, unsigned int count, unsigned long long* out) {
    const unsigned int stride = blockDim.x * gridDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const unsigned int bits = first + i;
        const float x = __uint_as_float(bits);
        const double xd = (double)x;
        const double e = exp(-xd);
        record(out, fabs((double)expf(-x) / e - 1.0), bits);
        const float ratio = x <= .01f ? 1.f-.5f*x+x*x/6.f : -expm1f(-x)/x;
        const double reference = x == 0.f ? 1.0 : -expm1(-xd) / xd;
        record(out + 1, fabs((double)ratio / reference - 1.0), bits);
    }
}
"""
_LAST = 0x42000000  # binary32 bits of 32.0
_CHUNK = 1 << 28


def _unpack(key):
    rel_bits, arg_bits = int(key) >> 32, int(key) & 0xFFFFFFFF
    as_float = lambda b: struct.unpack("<f", struct.pack("<I", b))[0]  # noqa: E731
    return {"max_u": as_float(rel_bits), "argument": as_float(arg_bits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import cupy as cp

    kernel = cp.RawKernel(_SOURCE, "escape_primitives")
    out = cp.zeros(2, dtype=cp.uint64)
    for first in range(0, _LAST + 1, _CHUNK):
        count = min(_CHUNK, _LAST + 1 - first)
        kernel((4096,), (256,), (cp.uint32(first), cp.uint32(count), out))
    cp.cuda.runtime.deviceSynchronize()
    hip = bool(cp.cuda.runtime.is_hip)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    expf, ratio = (_unpack(k) for k in out.get())
    total = expf["max_u"] + ratio["max_u"] + 1.0
    report = {
        "backend": "hip" if hip else "cuda",
        "device": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
        "range": "every binary32 x in [0, 32]",
        "expf": expf,
        "ratio": ratio,
        "allowance_u": 8.0,
        "total_u": total,
        "within_allowance": total <= 8.0,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
