//! Transition selection and unresolved line clusters for a planar Bloch catalog.

use crate::Complex;

/// Retained transition indices, kind, amplitude, gap, rate and energy slope.
pub type Transition = (usize, usize, usize, Complex<f64>, [f64; 3]);

/// Enumerate lower-energy final states and apply the relative cut per kind.
///
/// All columns are in the selected-state order. The dipole matrix has final
/// states on rows, and the masks select final states and distinguish bound
/// states. `constants` contains gamma, beta, hbar c, alpha, c in Å/s, the
/// forward Doppler denominator, the free-free floor, and the log gamma step.
///
/// Validation: cr-dipole-rate, cr-capture-yield, cr-planar-free-free-block
#[allow(clippy::too_many_arguments)]
pub fn transitions(
    energies: &[f64],
    final_ok: &[bool],
    bound: &[bool],
    dipoles: &[Complex<f64>],
    up: &[f64],
    down: &[f64],
    constants: [f64; 8],
    relative_cut: f64,
) -> Result<Vec<Transition>, &'static str> {
    let n = energies.len();
    for (name, len) in [
        ("final_ok", final_ok.len()),
        ("bound", bound.len()),
        ("shifted_up", up.len()),
        ("shifted_down", down.len()),
    ] {
        if len != n {
            return Err(name);
        }
    }
    if n.checked_mul(n) != Some(dipoles.len()) {
        return Err("dipoles");
    }
    let [gamma, beta, hbar_c, alpha, c, forward, floor, log_step] = constants;
    let mut by_kind: [Vec<Transition>; 3] = std::array::from_fn(|_| Vec::new());
    for a in 0..n {
        for b in 0..n {
            if !final_ok[b] || energies[a] <= energies[b] + 1e-12 {
                continue;
            }
            let x = dipoles[b * n + a];
            let delta = energies[a] - energies[b];
            let magnitude = x.norm();
            if magnitude == 0.0 || (!bound[b] && delta / forward < floor) {
                continue;
            }
            let kind = if !bound[b] { 2 } else { usize::from(!bound[a]) };
            let k = gamma * delta / hbar_c;
            let rate =
                (4.0 / 3.0 * alpha) * k.powf(3.0) * magnitude.powi(2) * c / (gamma * beta * c);
            let high = up[a] - up[b];
            let low = down[a] - down[b];
            // Near-degenerate free states can reverse order under the energy
            // shift. In that case keep just the kinematic Doppler broadening.
            let exponent = if high > 0.0 && low > 0.0 {
                (high.ln() - low.ln()) / log_step
            } else {
                0.0
            };
            let amp = (rate.sqrt() * x).unscale(magnitude);
            by_kind[kind].push((a, b, kind, amp, [delta, rate, exponent]));
        }
    }
    Ok(by_kind
        .into_iter()
        .flat_map(|kind| {
            let strongest = kind.iter().map(|t| t.4[1]).reduce(f64::max);
            let cut = relative_cut * strongest.unwrap_or(0.0);
            kind.into_iter().filter(move |t| t.4[1] >= cut)
        })
        .collect())
}

/// The contiguous range, representative and numeric columns of a cluster.
pub type Cluster = (usize, usize, usize, [f64; 5]);

/// Cluster sorted transitions sharing a block and final band, using either
/// the explicit tolerance or half the sum of adjacent half widths. Numeric
/// input columns are gap, rate, energy slope and half width.
pub fn clusters(
    keys: &[[usize; 2]],
    columns: &[[f64; 4]],
    tolerance: Option<f64>,
) -> Result<Vec<Cluster>, &'static str> {
    if columns.len() != keys.len() {
        return Err("columns must have one row per keys row");
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < keys.len() {
        let mut end = start + 1;
        while end < keys.len() && keys[end] == keys[start] {
            let previous = columns[end - 1];
            let current = columns[end];
            let tol = tolerance.unwrap_or(0.5 * (previous[3] + current[3]));
            let separation = (current[0] - previous[0]).partial_cmp(&tol);
            if !matches!(
                separation,
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ) {
                break;
            }
            end += 1;
        }
        let mut strongest = start;
        let mut sums = [0.0; 4];
        let mut max_hwhm = columns[start][3];
        for (index, &[delta, rate, slope, hwhm]) in columns.iter().enumerate().take(end).skip(start)
        {
            if rate > columns[strongest][1] {
                strongest = index;
            }
            sums[0] += rate * delta;
            sums[1] += rate;
            sums[2] += rate * slope;
            sums[3] += rate * hwhm;
            max_hwhm = max_hwhm.max(hwhm);
        }
        out.push((
            start,
            end,
            strongest,
            [
                sums[0] / sums[1],
                sums[3] / sums[1],
                max_hwhm,
                sums[2] / sums[1],
                sums[1],
            ],
        ));
        start = end;
    }
    Ok(out)
}
