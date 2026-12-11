"""Issue 2008 experiment: fuse the existing six finite-prism face queries."""

from contextlib import contextmanager
from time import perf_counter_ns

import numpy as np

from pyrite.montecarlo.spectrum import segment_escape


class PrismProbe:
    def __init__(self, cp, phase):
        self.cp = cp
        self.phase = phase
        self.original = segment_escape.first_prism_exit
        self.enabled = False
        self.check = False
        self.calls = {}
        self.first_ns = {}
        self.fallbacks = 0
        self.kernel = cp.ElementwiseKernel(
            "T x, T y, T z, float32 dx, float32 dy, float32 dz, T xlo, T xhi, "
            "T ylo, T yhi, T zlo, T zhi",
            "T distance, int64 face",
            """
            const T inf = T(__int_as_float(0x7f800000));
            const T values[6] = {
                dx < 0.0f ? (xlo - x) / T(dx) : inf,
                dx > 0.0f ? (xhi - x) / T(dx) : inf,
                dy < 0.0f ? (ylo - y) / T(dy) : inf,
                dy > 0.0f ? (yhi - y) / T(dy) : inf,
                dz < 0.0f ? (zlo - z) / T(dz) : inf,
                dz > 0.0f ? (zhi - z) / T(dz) : inf,
            };
            distance = values[0];
            face = 0;
            #pragma unroll
            for (int k = 1; k < 6; ++k) {
                if (!isnan(distance) && (isnan(values[k]) || values[k] < distance)) {
                    distance = values[k];
                    face = k;
                }
            }
            """,
            options=("--fmad=false", "--prec-div=true"),
            name="cxr_2008_prism_exit_fp64_control",
        )

    @contextmanager
    def active(self):
        self.enabled = True
        try:
            yield
        finally:
            self.enabled = False

    def same_bits(self, a, b):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert self.cp.array_equal(a.ravel().view(self.cp.uint8), b.ravel().view(self.cp.uint8))

    def evaluate(self, r, d, *, z_min_ang, z_max_ang, width_ang=None, height_ang=None, xp=np):
        kwargs = dict(
            z_min_ang=z_min_ang,
            z_max_ang=z_max_ang,
            width_ang=width_ang,
            height_ang=height_ang,
            xp=xp,
        )
        if not (
            self.enabled
            and xp is self.cp
            and isinstance(r, self.cp.ndarray)
            and isinstance(d, self.cp.ndarray)
            and r.ndim == 2
            and r.shape[1] == 3
            and d.shape == (3,)
            and d.dtype == np.float32
            and r.dtype in (np.dtype(np.float32), np.dtype(np.float64))
            and width_ang is not None
            and height_ang is not None
        ):
            if self.enabled:
                self.fallbacks += 1
            with self.phase("cxr.prism.ref"):
                return self.original(r, d, **kwargs)

        # Preserve the validation performed by the unfused entry point.
        from pyrite.montecarlo.geometry import validate_transverse_dimensions

        width, height = validate_transverse_dimensions(width_ang, height_ang, unit="Ang")
        cast = r.dtype.type
        key = r.dtype.name
        first = key not in self.calls
        start = perf_counter_ns() if first else 0
        with self.phase("cxr.prism.fused"):
            output = self.kernel(
                r[:, 0],
                r[:, 1],
                r[:, 2],
                d[0],
                d[1],
                d[2],
                cast(-0.5 * width),
                cast(0.5 * width),
                cast(-0.5 * height),
                cast(0.5 * height),
                cast(z_min_ang),
                cast(z_max_ang),
            )
        if first:
            self.first_ns[key] = perf_counter_ns() - start
        self.calls[key] = self.calls.get(key, 0) + 1
        if self.check:
            reference = self.original(r, d, **kwargs)
            for actual, expected in zip(output, reference, strict=True):
                self.same_bits(actual, expected)
        return output

    def exercise_boundaries(self):
        cp = self.cp
        rows = cp.asarray([[0, 0, 0], [5, 5, 5], [-5, -5, -5], [0, 0, 15]], dtype=cp.float32)
        kwargs = dict(z_min_ang=0.0, z_max_ang=10.0, width_ang=10.0, height_ang=10.0)
        d = cp.asarray([1, 1, 1], dtype=cp.float32)
        self.check = True
        with self.active():
            for dtype in (cp.float32, cp.float64):
                for axes in ([1, 1, 1], [-1, -1, -1], [0, 0, -1], [0, 0, 0]):
                    self.evaluate(
                        rows.astype(dtype), cp.asarray(axes, dtype=cp.float32), **kwargs, xp=cp
                    )
            for args, options in (
                ((rows.get(), d.get()), {**kwargs, "xp": np}),
                ((rows, d), {**kwargs, "xp": cp, "width_ang": None, "height_ang": None}),
                ((rows, cp.broadcast_to(d, rows.shape)), {**kwargs, "xp": cp}),
                ((rows, d.astype(cp.float64)), {**kwargs, "xp": cp}),
            ):
                count = self.fallbacks
                actual = self.evaluate(*args, **options)
                expected = self.original(*args, **options)
                assert self.fallbacks == count + 1
                for a, b in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b))
        self.check = False
