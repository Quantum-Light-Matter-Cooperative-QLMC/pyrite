// Port of SciPy 1.18.1's scipy/optimize/Zeros/brentq.c (Charles Harris),
// with argument and NaN handling from scipy/optimize/_zeros_py.py and
// scipy/optimize/_zerosmodule.c.
// BSD 3-Clause License
//
// Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// 1. Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above
//    copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided
//    with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Brent's bracketed root solver.

use pyrite_reference::{Site, fma};

/// Default absolute tolerance used by SciPy's `brentq`.
pub const DEFAULT_XTOL: f64 = 2e-12;
/// Default and minimum relative tolerance used by SciPy's `brentq`.
pub const DEFAULT_RTOL: f64 = 4.0 * f64::EPSILON;
/// Default iteration limit used by SciPy's `brentq`.
pub const DEFAULT_MAXITER: usize = 100;

/// An invalid argument or function value encountered by the solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BrentqError {
    /// Absolute tolerance must be positive.
    AbsoluteTolerance,
    /// Relative tolerance must be at least [`DEFAULT_RTOL`].
    RelativeTolerance,
    /// The bracket's endpoint values must have different signs.
    InvalidBracket,
    /// The callback returned NaN at this point.
    NanValue(f64),
}

/// The final estimate and solver statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrentqResult {
    /// The root or last estimate if the iteration limit was reached.
    pub root: f64,
    /// Number of iterations entered, zero for an exact endpoint root.
    pub iterations: usize,
    /// Number of function evaluations, including both endpoints.
    pub function_calls: usize,
    /// Whether an exact zero or the bracket tolerance was reached.
    pub converged: bool,
}

/// Find a root of a continuous function bracketed by `a` and `b`.
///
/// Use [`DEFAULT_XTOL`], [`DEFAULT_RTOL`] and [`DEFAULT_MAXITER`] to match
/// SciPy's defaults. On exhaustion, returns the last estimate with
/// `converged = false` (SciPy's `disp=False`).
///
/// # Errors
/// Returns an error for invalid tolerances, same-sign nonzero endpoint values,
/// or a NaN returned by the function.
pub fn brentq(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<BrentqResult, BrentqError> {
    if xtol <= 0.0 {
        return Err(BrentqError::AbsoluteTolerance);
    }
    if rtol < DEFAULT_RTOL {
        return Err(BrentqError::RelativeTolerance);
    }
    let mut function_calls = 0;
    let mut evaluate = |x| {
        let fx = f(x);
        function_calls += 1;
        if fx.is_nan() {
            Err(BrentqError::NanValue(x))
        } else {
            Ok(fx)
        }
    };

    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk) = (0.0, 0.0);
    let (mut spre, mut scur) = (0.0, 0.0);
    let mut fpre = evaluate(xpre)?;
    let mut fcur = evaluate(xcur)?;
    if fpre == 0.0 || fcur == 0.0 {
        // SciPy's C path returns before initializing its iteration counter.
        return Ok(BrentqResult {
            root: if fpre == 0.0 { xpre } else { xcur },
            iterations: 0,
            function_calls,
            converged: true,
        });
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return Err(BrentqError::InvalidBracket);
    }

    for iterations in 1..=maxiter {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            scur = xcur - xpre;
            spre = scur;
        }
        if fblk.abs() < fcur.abs() {
            // The last assignment aliases the updated previous estimate.
            (xpre, xcur, xblk) = (xcur, xblk, xcur);
            (fpre, fcur, fblk) = (fcur, fblk, fcur);
        }

        let delta = fma(Site::ScipyBrent, rtol, xcur.abs(), xtol) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Ok(BrentqResult {
                root: xcur,
                iterations,
                function_calls,
                converged: true,
            });
        }

        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                // Secant interpolation.
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                // Inverse quadratic extrapolation.
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * fma(Site::ScipyBrent, fblk, dblk, -(fpre * dpre))
                    / (dblk * dpre * (fblk - fpre))
            };
            let bound = fma(Site::ScipyBrent, 3.0, sbis.abs(), -delta);
            let shorter = if spre.abs() < bound {
                spre.abs()
            } else {
                bound
            };
            if 2.0 * stry.abs() < shorter {
                (spre, scur) = (scur, stry);
            } else {
                (spre, scur) = (sbis, sbis);
            }
        } else {
            (spre, scur) = (sbis, sbis);
        }

        xpre = xcur;
        fpre = fcur;
        xcur += if scur.abs() > delta {
            scur
        } else if sbis > 0.0 {
            delta
        } else {
            -delta
        };
        fcur = evaluate(xcur)?;
    }

    Ok(BrentqResult {
        root: xcur,
        iterations: maxiter,
        function_calls,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_tolerances_and_evaluation_order() {
        let mut points = Vec::new();
        let result = brentq(
            |x| {
                points.push(x);
                x - 0.25
            },
            1.0,
            -1.0,
            1e-300,
            1e-15,
            500,
        )
        .expect("sign-changing linear function");
        assert!(result.converged);
        assert_eq!(result.root.to_bits(), 0.25f64.to_bits());
        assert_eq!(points, [1.0, -1.0, 0.25]);
    }

    #[test]
    fn endpoint_roots_precede_the_iteration_limit() {
        let result = brentq(|x| x, -0.0, 2.0, 1e-14, DEFAULT_RTOL, 0).expect("exact endpoint");
        assert!(result.converged);
        assert_eq!(result.root.to_bits(), (-0.0f64).to_bits());
        assert_eq!(result.function_calls, 2);

        let result = brentq(|x| x, -2.0, 2.0, 1e-14, DEFAULT_RTOL, 0).expect("valid bracket");
        assert!(!result.converged);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.function_calls, 2);
    }
}
