//! The peak-finding paths used by result metrics, adapted from SciPy 1.18.1
//! `signal/_peak_finding.py` and `signal/_peak_finding_utils.pyx`.
//! Ported from Ferrite commit 061da137324ce077e2d108e1075ac501777c3e58.
//! See LICENSE-SCIPY for the SciPy BSD-3-Clause notice.

use std::hint::black_box;

/// Samples delimiting a peak's prominence and its height above the higher base.
struct Prominence {
    value: f64,
    left: usize,
    right: usize,
}

/// A width and its contour coordinates, in SciPy return order.
pub struct Width {
    /// Distance between the interpolated intersections, in samples.
    pub samples: f64,
    /// Height of the half-prominence contour.
    pub height: f64,
    /// Fractional sample position of the left intersection.
    pub left_ip: f64,
    /// Fractional sample position of the right intersection.
    pub right_ip: f64,
}

/// The position and properties of one retained local maximum.
pub struct Peak {
    /// Midpoint of the maximum, rounded down for even plateaus.
    pub index: usize,
    /// Spectrum value at the midpoint.
    pub height: f64,
    /// Height above the higher of the two bases.
    pub prominence: f64,
    /// Sample index of the left base.
    pub left_base: usize,
    /// Sample index of the right base.
    pub right_base: usize,
    /// Width at half prominence.
    pub width: Width,
}

/// Warning flags reported once per call, before their respective filters.
#[derive(Default)]
pub struct Warnings {
    /// At least one calculated prominence was zero.
    pub zero_prominence: bool,
    /// At least one calculated width was zero.
    pub zero_width: bool,
}

fn local_maxima(spec: &[f64]) -> impl Iterator<Item = usize> + '_ {
    let last = spec.len().saturating_sub(1);
    let mut i = 1;
    std::iter::from_fn(move || {
        while i < last {
            let start = i;
            i += 1;
            if spec[start - 1] < spec[start] {
                while i < last && spec[i] == spec[start] {
                    i += 1;
                }
                if spec[i] < spec[start] {
                    let midpoint = start + (i - 1 - start) / 2;
                    i += 1;
                    return Some(midpoint);
                }
            }
        }
        None
    })
}

fn base(spec: &[f64], peak: usize, indices: impl Iterator<Item = usize>) -> usize {
    let height = spec[peak];
    let mut base = peak;
    for i in indices.take_while(|&i| spec[i] <= height) {
        // Moving away from the peak, keep the closest occurrence on a tie.
        if spec[i] < spec[base] {
            base = i;
        }
    }
    base
}

fn prominence(spec: &[f64], peak: usize) -> Prominence {
    let left = base(spec, peak, (0..peak).rev());
    let right = base(spec, peak, peak + 1..spec.len());
    let higher = if spec[right] > spec[left] {
        spec[right]
    } else {
        spec[left]
    };
    Prominence {
        value: spec[peak] - higher,
        left,
        right,
    }
}

fn width(spec: &[f64], peak: usize, prom: Prominence, fused: bool) -> Width {
    // Cython receives rel_height at runtime. Keep the compiler from moving
    // the negation onto the multiplier, which changes the sign of a NaN
    // prominence in the fused subtraction.
    let half = black_box(0.5);
    let height = if fused {
        (-prom.value).mul_add(half, spec[peak])
    } else {
        spec[peak] - prom.value * half
    };

    let mut i = peak;
    while prom.left < i && height < spec[i] {
        i -= 1;
    }
    let mut left_ip = i as f64;
    if i < peak && spec[i] < height && spec[i + 1] != spec[i] {
        left_ip += (height - spec[i]) / (spec[i + 1] - spec[i]);
    }

    i = peak;
    while i < prom.right && height < spec[i] {
        i += 1;
    }
    let mut right_ip = i as f64;
    if i > peak && spec[i] < height && spec[i - 1] != spec[i] {
        right_ip -= (height - spec[i]) / (spec[i - 1] - spec[i]);
    }
    Width {
        samples: right_ip - left_ip,
        height,
        left_ip,
        right_ip,
    }
}

/// Find local maxima using an optional inclusive height floor, an inclusive
/// prominence floor with unrestricted search, and an inclusive width floor of zero.
pub fn find_peaks(
    spec: &[f64],
    min_height: Option<f64>,
    min_prominence: f64,
    fused: bool,
) -> (Vec<Peak>, Warnings) {
    let mut peaks = Vec::new();
    let mut warnings = Warnings::default();
    for index in local_maxima(spec).filter(|&i| min_height.is_none_or(|h| h <= spec[i])) {
        let prom = prominence(spec, index);
        warnings.zero_prominence |= prom.value == 0.0;
        if min_prominence <= prom.value {
            let left_base = prom.left;
            let right_base = prom.right;
            let value = prom.value;
            let width = width(spec, index, prom, fused);
            warnings.zero_width |= width.samples == 0.0;
            if 0.0 <= width.samples {
                peaks.push(Peak {
                    index,
                    height: spec[index],
                    prominence: value,
                    left_base,
                    right_base,
                    width,
                });
            }
        }
    }
    (peaks, warnings)
}

/// Measure the half-prominence width at a supplied sample, even at a boundary
/// or a non-maximum. Returns `None` for an out-of-range index.
pub fn peak_width(spec: &[f64], peak: usize, fused: bool) -> Option<(Width, Warnings)> {
    if peak >= spec.len() {
        return None;
    }
    let prom = prominence(spec, peak);
    let zero_prominence = prom.value == 0.0;
    let result = width(spec, peak, prom, fused);
    let warnings = Warnings {
        zero_prominence,
        zero_width: result.samples == 0.0,
    };
    Some((result, warnings))
}

#[cfg(test)]
mod tests {
    use super::peak_width;

    #[test]
    fn half_prominence_rounding_matches_both_modes() {
        let tiny = f64::from_bits(1);
        let spec = [0.0, 3.0 * tiny, 0.0];

        let (plain, _) = peak_width(&spec, 1, false).unwrap();
        let (fused, _) = peak_width(&spec, 1, true).unwrap();

        assert_eq!(plain.height.to_bits(), 1);
        assert_eq!(fused.height.to_bits(), 2);
    }
}
