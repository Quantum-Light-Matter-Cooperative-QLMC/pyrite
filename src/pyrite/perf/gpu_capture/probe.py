"""Tiny GPU workload with a warmed profiler window.

``python -m pyrite.perf.gpu_capture.probe`` compiles one FP64 kernel
(``pyrite_capture_probe``), runs it once outside the window (compile and
pool warm-up), then runs ``--repetitions`` launches inside the profiler
window, using NVTX on CUDA or SDK ROCTx on HIP. ``doctor --probe`` uses it to
test counter permission; it needs CuPy on the selected device.
"""

import argparse
import os
import sys

_SOURCE = r"""
extern "C" __global__ void pyrite_capture_probe(const double* x, double* y, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        double v = x[i];
        for (int k = 0; k < 64; ++k) v = fma(v, 1.0000001, 1.0e-9);
        y[i] = v + (double)(float)v;
    }
}
"""
KERNEL = "pyrite_capture_probe"
RANGE = "pyrite.capture_probe.kernel"


def run(repetitions: int, n: int = 1 << 20) -> None:
    import cupy as cp

    kernel = cp.RawKernel(_SOURCE, KERNEL)
    x = cp.linspace(0.0, 1.0, n, dtype=cp.float64)
    y = cp.empty_like(x)
    grid = ((n + 255) // 256,)

    def launch():
        kernel(grid, (256,), (x, y, cp.int32(n)))

    if cp.cuda.runtime.is_hip:
        os.environ.setdefault("PYRITE_MC_BACKEND", "rocm")
        from ... import _gpu_phases as phases

        def marked_launch():
            with phases.phase(RANGE, kernel=KERNEL):
                launch()

        phases.capture_window(marked_launch, reps=repetitions, kernels=(KERNEL,))
        return

    from cupy.cuda import nvtx, profiler

    launch()  # compile + warm-up, outside the window
    cp.cuda.Device().synchronize()
    profiler.start()
    try:
        for _ in range(repetitions):
            nvtx.RangePush(RANGE)
            launch()
            nvtx.RangePop()
        cp.cuda.Device().synchronize()
    finally:
        profiler.stop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pyrite.perf.gpu_capture.probe")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--size", type=int, default=1 << 20, help="Elements per kernel dispatch.")
    args = parser.parse_args(argv)
    if min(args.repetitions, args.size) < 1:
        parser.error("--repetitions and --size must be at least 1")
    try:
        run(args.repetitions, args.size)
    except ImportError as exc:
        print(f"probe needs CuPy on the selected GPU: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
