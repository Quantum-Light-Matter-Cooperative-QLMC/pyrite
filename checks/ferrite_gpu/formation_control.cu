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
