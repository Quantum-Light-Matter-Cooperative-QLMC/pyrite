// One-launch CUDA control for the CubeCL formation-profile benchmark.
// Validation: coherent-formation-absorption
__device__ __forceinline__ void formation_parts(
    double v, double apb, double bma, double q, double cutoff, double* output
) {
    double re = 0.0, im = 0.0;
    if (!WINDOWED || fabs(v) <= cutoff) {
        double w2 = q * q + v * v;
        if (w2 < 1.0e-6) {
            double half = 0.5 * apb;
            re = half * (1.0 - q * q / 3.0 - v * v / 6.0);
            im = -half * q * v / 3.0;
        } else {
            double sv = sin(v);
            double cv = cos(v);
            double safe = 2.0 * w2;
            re = (v * apb * sv - q * bma * cv) / safe;
            im = -(v * bma * cv + q * apb * sv) / safe;
        }
    }
    output[0] = re;
    output[1] = im;
}

extern "C" __global__ void formation_control(
    const double* grid, const double* pieces, double* output,
    unsigned int bins, unsigned int rows, double cutoff
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * bins) return;

    unsigned int bin = index % bins;
    unsigned int row = index / bins;
    double v = pieces[rows + row] * (grid[bin] - pieces[row])
        - pieces[2 * rows + row] * grid[bins + bin];
    formation_parts(
        v, pieces[3 * rows + row], pieces[4 * rows + row], pieces[5 * rows + row],
        cutoff, output + 2 * index
    );
}

extern "C" __global__ void formation_columns(
    const double* energy, const double* delta_omega, const double* resonance,
    const double* slope, const double* half_dl, const double* apb, const double* bma,
    const double* q, double* output, unsigned int bins, unsigned int rows
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * bins) return;

    unsigned int bin = index % bins;
    unsigned int row = index / bins;
    double v = slope[row] * (energy[bin] - resonance[row]) - half_dl[row] * delta_omega[bin];
    formation_parts(v, apb[row], bma[row], q[row], 0.0, output + 2 * index);
}

// A warp owns one energy and walks all segments of one reflection in
// coalesced batches of 32. Lane zero returns the two total complex fields.
extern "C" __global__ void coherent_fields(
    const double* energy, const double* delta_omega, const double* resonance,
    const double* slope, const double* phase_slope, const double* lattice_phase,
    const double* sigma_re, const double* sigma_im,
    const double* pi_re, const double* pi_im, const double* escape_distance,
    const double* half_dl, const double* apb, const double* bma, const double* q,
    double* sigma, double* pi, unsigned int bins, unsigned int rows
) {
    const unsigned int bin = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    if (bin >= bins) return;
    const unsigned int lane = threadIdx.x % warpSize;
    const double photon = energy[bin], shift = delta_omega[bin];
    double sr = 0.0, si = 0.0, pr = 0.0, pi_im_sum = 0.0;
    for (unsigned int row = lane; row < rows; row += warpSize) {
        double form[2];
        const double v = slope[row] * (photon - resonance[row]) - half_dl[row] * shift;
        formation_parts(v, apb[row], bma[row], q[row], 0.0, form);
        const double phase = phase_slope[row] * photon - lattice_phase[row]
                             - escape_distance[row] * shift;
        double sin_phase, cos_phase;
        sincos(phase, &sin_phase, &cos_phase);
        const double re = form[0] * cos_phase - form[1] * sin_phase;
        const double im = form[0] * sin_phase + form[1] * cos_phase;
        sr += sigma_re[row] * re - sigma_im[row] * im;
        si += sigma_re[row] * im + sigma_im[row] * re;
        pr += pi_re[row] * re - pi_im[row] * im;
        pi_im_sum += pi_re[row] * im + pi_im[row] * re;
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sr += __shfl_down_sync(0xffffffff, sr, offset);
        si += __shfl_down_sync(0xffffffff, si, offset);
        pr += __shfl_down_sync(0xffffffff, pr, offset);
        pi_im_sum += __shfl_down_sync(0xffffffff, pi_im_sum, offset);
    }
    if (lane == 0) {
        sigma[2 * bin] = sr;
        sigma[2 * bin + 1] = si;
        pi[2 * bin] = pr;
        pi[2 * bin + 1] = pi_im_sum;
    }
}
