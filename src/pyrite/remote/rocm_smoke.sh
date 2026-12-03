# shellcheck shell=bash
# Verify the HIP build and dispatch the same small workload in either runtime.

_pyrite_rocm_smoke() {
  "$@" - <<'PY'
import os

import cupy as cp

if not cp.cuda.runtime.is_hip:
    raise SystemExit("CuPy is not a HIP build (cupy.cuda.runtime.is_hip is False)")
props = cp.cuda.runtime.getDeviceProperties(0)
arch = props.get("gcnArchName", b"?")
arch = arch.decode() if isinstance(arch, bytes) else arch
expected = os.environ.get("PYRITE_ROCM_EXPECTED_ARCH")
if expected and arch.partition(":")[0] != expected:
    raise SystemExit(f"ROCm SDK targets {expected}, but the allocated GPU is {arch}")
a = cp.arange(4096, dtype=cp.float64)
total = float((2 * a).sum())
spectrum = cp.fft.fft(a)
kernel = cp.RawKernel(
    r'extern "C" __global__ void add_one(double* x, int n) {'
    r" int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] += 1.0; }",
    "add_one",
)
kernel((16,), (256,), (a, cp.int32(a.size)))
cp.cuda.runtime.deviceSynchronize()
checks = {
    "reduction": total == 4095.0 * 4096.0,
    "fft": abs(float(spectrum[0].real) - 4095.0 * 2048.0) < 1e-6,
    "rawkernel": float(a[0]) == 1.0 and float(a[-1]) == 4096.0,
}
failed = [name for name, ok in checks.items() if not ok]
if failed:
    raise SystemExit(f"CuPy HIP smoke test failed: {', '.join(failed)}")
print(f"rocm-provision: CuPy {cp.__version__} HIP OK on {arch}")
PY
}
