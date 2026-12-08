// Four adjacent integer modes per thread, with an independent phase seed
// for every group and source. Validation: cxr-line-fourier-reduction
__device__ __forceinline__ void phase_parts(double theta, double* s, double* c) {
#if DIRECT_FP32
    theta = fma(-6.283185307179586, rint(theta * 0.15915494309189535), theta);
    float sf, cf;
    sincosf(-float(theta), &sf, &cf);
    *s = sf;
    *c = cf;
#else
    sincos(-theta, s, c);
#endif
}

extern "C" __global__ void rectangles_recurrence(
    const double* phase, const double* constant, const double* linear,
    const long long* rect, const double dt, double* out
) {
    const long long r = 4LL * blockIdx.x;
    const long long j1 = rect[r + 1], lo = rect[r + 2], hi = rect[r + 3];
    for (long long j = rect[r] + 4LL * threadIdx.x; j < j1; j += 4LL * blockDim.x) {
        double re[4] = {}, im[4] = {};
        const int modes = j1 - j < 4 ? int(j1 - j) : 4;
        for (long long l = lo; l < hi; ++l) {
            double s, c, ds = 0.0, dc = 1.0;
            phase_parts(double(j) * phase[l], &s, &c);
            if (modes > 1) phase_parts(phase[l], &ds, &dc);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < modes) {
                    const double w = constant[l] - (dt * double(j + k)) * linear[l];
                    re[k] += w * c;
                    im[k] += w * s;
                    const double next_c = c * dc - s * ds;
                    s = s * dc + c * ds;
                    c = next_c;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < modes) {
                atomicAdd(out + 2 * (j + k), re[k]);
                atomicAdd(out + 2 * (j + k) + 1, im[k]);
            }
        }
    }
}
