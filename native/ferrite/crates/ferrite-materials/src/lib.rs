//! CPU lattice geometry adapted from Ferrite 061da137 (pyrite-materials/src/crystal.rs).

use std::f64::consts::TAU;

pub mod chantler;
pub mod reduced_energy;

pub type Basis = [[f64; 3]; 3];

pub enum Lattice {
    Cubic(f64),
    Tetragonal([f64; 2]),
    Orthorhombic([f64; 3]),
    Hexagonal([f64; 2]),
    General {
        lengths: [f64; 3],
        angles_deg: [f64; 3],
    },
}

/// Direct basis rows in angstroms.
pub fn direct_lattice_vectors(lattice: Lattice) -> Basis {
    let (a, b, c) = match lattice {
        Lattice::Cubic(a) => (a, a, a),
        Lattice::Tetragonal([a, c]) => (a, a, c),
        Lattice::Orthorhombic([a, b, c]) => (a, b, c),
        Lattice::Hexagonal([a, c]) => {
            return [
                [a, 0.0, 0.0],
                [-a / 2.0, a * 3.0_f64.sqrt() / 2.0, 0.0],
                [0.0, 0.0, c],
            ];
        }
        Lattice::General {
            lengths: [a, b, c],
            angles_deg,
        } => {
            let [alpha, beta, gamma] = angles_deg.map(f64::to_radians);
            let cos_beta = beta.cos();
            let cos_gamma = gamma.cos();
            let sin_gamma = gamma.sin();
            let cx = c * cos_beta;
            let cy = c * (alpha.cos() - cos_beta * cos_gamma) / sin_gamma;
            let cz2 = c * c - cx * cx - cy * cy;
            // Python max(cz2, 0.0) preserves a leading NaN and signed zero.
            let cz = (if cz2 < 0.0 { 0.0 } else { cz2 }).sqrt();
            return [
                [a, 0.0, 0.0],
                [b * cos_gamma, b * sin_gamma, 0.0],
                [cx, cy, cz],
            ];
        }
    };
    [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
}

fn cross([x, y, z]: [f64; 3], [a, b, c]: [f64; 3]) -> [f64; 3] {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

fn dot([x, y, z]: [f64; 3], [a, b, c]: [f64; 3]) -> f64 {
    x * a + y * b + z * c
}

/// Reciprocal basis rows in inverse angstroms, with the 2π convention.
/// Zero volume propagates IEEE NaNs/infinities as in NumPy.
pub fn reciprocal_basis([a, b, c]: Basis) -> Basis {
    let normal = cross(b, c);
    let volume = dot(a, normal);
    [normal, cross(c, a), cross(a, b)].map(|row| row.map(|value| TAU * value / volume))
}

/// Project one row of a batch and compute its axis-wise norm in the same pass.
pub fn reflection_geometry(hkl: [f64; 3], basis_columns: Basis) -> ([f64; 3], f64) {
    let vector = basis_columns.map(|column| dot(hkl, column));
    (vector, dot(vector, vector).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skew_basis_is_dual() {
        let direct = direct_lattice_vectors(Lattice::General {
            lengths: [3.1, 4.2, 5.3],
            angles_deg: [75., 109., 112.],
        });
        for (i, dual) in reciprocal_basis(direct).into_iter().enumerate() {
            for (j, row) in direct.into_iter().enumerate() {
                let expected = if i == j { TAU } else { 0.0 };
                assert!((dot(dual, row) - expected).abs() < 4.0e-15);
            }
        }
    }

    #[test]
    fn projects_signed_and_zero_rows() {
        let columns = [[1., 2., 3.], [0., 1., 2.], [0., 0., 1.]];
        assert_eq!(
            reflection_geometry([-2., 1., 0.], columns),
            ([0., 1., 0.], 1.)
        );
        assert_eq!(reflection_geometry([0.; 3], columns), ([0.; 3], 0.));
    }

    #[test]
    fn singular_basis_propagates_nonfinite_values() {
        let basis = reciprocal_basis(direct_lattice_vectors(Lattice::Orthorhombic([1., 0., 2.])));
        assert!(basis[1][1].is_infinite());
        assert!(basis[0][0].is_nan());
    }
}
