//! Debye quadrature, thermal displacement and bracketed temperature fitting.

use pyrite_special::roots::{BrentqError, BrentqResult, DEFAULT_MAXITER, DEFAULT_RTOL, brentq};

/// A 64-point Gauss–Legendre quadrature initialized with NumPy's nodes and weights.
pub struct DebyeQuadrature {
    nodes: [f64; 64],
    weights: [f64; 64],
}

impl DebyeQuadrature {
    /// Store the supplied Gauss–Legendre rule in its original order.
    #[must_use]
    pub fn new(nodes: [f64; 64], weights: [f64; 64]) -> Self {
        Self { nodes, weights }
    }

    /// Evaluate the Debye integral at a positive, dimensionless temperature ratio.
    #[must_use]
    pub fn integral(&self, y: f64) -> f64 {
        let half = 0.5 * y;
        let products: [f64; 64] = core::array::from_fn(|i| {
            let x = half * (self.nodes[i] + 1.0);
            (x / x.exp_m1()) * self.weights[i]
        });
        pairwise_sum(&products) * half / y
    }

    /// Evaluate the isotropic Debye–Waller B factor at temperature `t`.
    #[must_use]
    pub fn b_factor(&self, t: f64, weight: f64, theta: f64, prefactor: f64) -> f64 {
        let y = theta / t;
        // A constant exponent in LLVM's pow intrinsic could become multiplication.
        let theta_squared = theta.powf(std::hint::black_box(2.0));
        prefactor / weight * t / theta_squared * (self.integral(y) + 0.25 * y)
    }

    /// Fit the Debye temperature with SciPy's Brent solver settings.
    ///
    /// # Errors
    /// Returns the solver's error for an invalid bracket or a NaN objective.
    pub fn fit(
        &self,
        target: f64,
        t: f64,
        weight: f64,
        prefactor: f64,
    ) -> Result<BrentqResult, BrentqError> {
        brentq(
            |theta| self.b_factor(t, weight, theta, prefactor) - target,
            1.0,
            1.0e5,
            1e-10,
            DEFAULT_RTOL,
            DEFAULT_MAXITER,
        )
    }
}

// NumPy's pairwise_sum for a contiguous 64-value block (8 <= n <= 128).
fn pairwise_sum(products: &[f64; 64]) -> f64 {
    let (blocks, _) = products.as_chunks::<8>();
    let mut r = blocks[0];
    for block in &blocks[1..] {
        for (acc, &value) in r.iter_mut().zip(block) {
            *acc += value;
        }
    }
    ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
}
