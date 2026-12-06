//! Flight-grouped CPU reduction from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113
//! (crates/pyrite-spectrum/src/cpu_reduce.rs and crates/pyrite-py/src/spectrum.rs).
//! Validation: coherent-formation-absorption, xray-layered-escape-phase

use numpy::ndarray::{Array3, Dimension};
use numpy::{
    Complex64, Element, IntoPyArray, PyArray1, PyArray3, PyArrayDescrMethods, PyReadonlyArray,
    PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

fn borrow<'a, T: Element, D: Dimension>(
    name: &str,
    input: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    if !input.is_aligned() || input.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    contiguous(name, input)
}

#[allow(clippy::too_many_arguments)]
fn reduce(
    [e_vac, a_vac, apb, bma, q, d, g_phase]: [&[f64]; 7],
    half_dl: &[f64],
    l_esc: &[f64],
    coefs: &[Complex64],
    starts: &[i64],
    e_grid: &[f64],
    omega_grid: &[f64],
    delta_omega_grid: &[f64],
    n_layers: usize,
    n_pol: usize,
    series_w2: f64,
    out: &mut [f64],
    mut record: impl FnMut(usize, usize, [Complex64; 2]),
) {
    let n_rows = e_vac.len();
    let n_e = e_grid.len();
    for (e, out_e) in out.iter_mut().enumerate() {
        let big_e = e_grid[e];
        let om = omega_grid[e];
        // K = 1: the row scalars multiply this grid value; K > 1: the per-row
        // sums below already carry delta_l omega, times 1.0.
        let dom = if n_layers == 1 {
            delta_omega_grid[e]
        } else {
            1.0
        };
        let mut total = 0.0;
        for (f, bounds) in starts.windows(2).enumerate() {
            let (mut s_re, mut s_im, mut p_re, mut p_im) = (0.0, 0.0, 0.0, 0.0);
            for j in bounds[0] as usize..bounds[1] as usize {
                let (h_j, l_j) = if n_layers == 1 {
                    (half_dl[j], l_esc[j])
                } else {
                    let (mut h, mut l) = (0.0, 0.0);
                    for k in 0..n_layers {
                        h += half_dl[j * n_layers + k] * delta_omega_grid[k * n_e + e];
                        l += l_esc[j * n_layers + k] * delta_omega_grid[k * n_e + e];
                    }
                    (h, l)
                };
                let v = a_vac[j] * (big_e - e_vac[j]) - h_j * dom;
                let qj = q[j];
                let w2 = qj * qj + v * v;
                let (f_re, f_im) = if w2 < series_w2 {
                    let h = 0.5 * apb[j];
                    (h * (1.0 - qj * qj / 3.0 - v * v / 6.0), -h * qj * v / 3.0)
                } else {
                    let sv = v.sin();
                    let cv = v.cos();
                    let inv = 1.0 / (2.0 * w2);
                    (
                        (v * apb[j] * sv - qj * bma[j] * cv) * inv,
                        -(v * bma[j] * cv + qj * apb[j] * sv) * inv,
                    )
                };
                let arg = d[j] * om - g_phase[j] - l_j * dom;
                let ca = arg.cos();
                let sa = arg.sin();
                let x_re = f_re * ca - f_im * sa;
                let x_im = f_re * sa + f_im * ca;
                let c = coefs[j];
                s_re += c.re * x_re - c.im * x_im;
                s_im += c.re * x_im + c.im * x_re;
                if n_pol > 1 {
                    let c = coefs[n_rows + j];
                    p_re += c.re * x_re - c.im * x_im;
                    p_im += c.re * x_im + c.im * x_re;
                }
            }
            record(
                e,
                f,
                [Complex64::new(s_re, s_im), Complex64::new(p_re, p_im)],
            );
            total += s_re * s_re + s_im * s_im + p_re * p_re + p_im * p_im;
        }
        *out_e = total;
    }
}

type GroupedResult<'py> = (
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray3<Complex64>>>,
);

/// Borrow staged arrays for the serial qualification pass. The optional
/// diagnostic fields are indexed by energy, flight and polarization.
#[pyfunction]
#[pyo3(signature = (e_vac, a_vac, half_dl, apb, bma, q, d, g_phase, l_esc, coefs, starts,
    e_grid, omega_grid, delta_omega_grid, series_w2, *, fields=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrum_grouped_formation_reduce<'py>(
    py: Python<'py>,
    e_vac: PyReadonlyArray1<'py, f64>,
    a_vac: PyReadonlyArray1<'py, f64>,
    half_dl: PyReadonlyArray2<'py, f64>,
    apb: PyReadonlyArray1<'py, f64>,
    bma: PyReadonlyArray1<'py, f64>,
    q: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    g_phase: PyReadonlyArray1<'py, f64>,
    l_esc: PyReadonlyArray2<'py, f64>,
    coefs: PyReadonlyArray2<'py, Complex64>,
    starts: PyReadonlyArray1<'py, i64>,
    e_grid: PyReadonlyArray1<'py, f64>,
    omega_grid: PyReadonlyArray1<'py, f64>,
    delta_omega_grid: PyReadonlyArray2<'py, f64>,
    series_w2: f64,
    fields: bool,
) -> PyResult<GroupedResult<'py>> {
    let n_rows = e_vac.len();
    let n_e = e_grid.len();
    let n_layers = delta_omega_grid.shape()[0];
    let n_pol = coefs.shape()[0];
    let rows = [
        borrow("e_vac", &e_vac)?,
        borrow("a_vac", &a_vac)?,
        borrow("apb", &apb)?,
        borrow("bma", &bma)?,
        borrow("q", &q)?,
        borrow("d", &d)?,
        borrow("g_phase", &g_phase)?,
    ];
    if rows.iter().any(|row| row.len() != n_rows) {
        return Err(PyValueError::new_err("row arrays must match e_vac"));
    }
    if omega_grid.len() != n_e || delta_omega_grid.shape()[1] != n_e {
        return Err(PyValueError::new_err("grid lengths must match e_grid"));
    }
    if half_dl.shape() != [n_rows, n_layers] || l_esc.shape() != [n_rows, n_layers] {
        return Err(PyValueError::new_err(
            "per-layer escape path shape mismatch",
        ));
    }
    if !(1..=2).contains(&n_pol) || coefs.shape()[1] != n_rows {
        return Err(PyValueError::new_err(
            "expected one or two coefficient rows matching e_vac",
        ));
    }
    let starts = borrow("starts", &starts)?;
    if starts.is_empty()
        || starts
            .iter()
            .any(|&s| usize::try_from(s).map_or(true, |s| s > n_rows))
        || starts.windows(2).any(|w| w[0] > w[1])
    {
        return Err(PyValueError::new_err("invalid group offsets"));
    }

    let half_dl = borrow("half_dl", &half_dl)?;
    let l_esc = borrow("l_esc", &l_esc)?;
    let coefs = borrow("coefs", &coefs)?;
    let e_grid = borrow("e_grid", &e_grid)?;
    let omega_grid = borrow("omega_grid", &omega_grid)?;
    let delta_omega_grid = borrow("delta_omega_grid", &delta_omega_grid)?;
    let mut out = vec![0.0; n_e];
    let mut diagnostic = None;
    if fields {
        let n_flights = starts.len() - 1;
        let shape = (n_e, n_flights, n_pol);
        let mut data = Vec::new();
        let count = n_e
            .checked_mul(n_flights)
            .and_then(|n| n.checked_mul(n_pol));
        let count = count.ok_or_else(|| PyValueError::new_err("field grid is too large"))?;
        data.try_reserve_exact(count)
            .map_err(|_| PyValueError::new_err("field grid is too large"))?;
        data.resize(count, Complex64::default());
        let mut field = Array3::from_shape_vec(shape, data)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        reduce(
            rows,
            half_dl,
            l_esc,
            coefs,
            starts,
            e_grid,
            omega_grid,
            delta_omega_grid,
            n_layers,
            n_pol,
            series_w2,
            &mut out,
            |e, f, values| {
                for (p, value) in values.into_iter().take(n_pol).enumerate() {
                    field[[e, f, p]] = value;
                }
            },
        );
        diagnostic = Some(field.into_pyarray(py));
    } else {
        reduce(
            rows,
            half_dl,
            l_esc,
            coefs,
            starts,
            e_grid,
            omega_grid,
            delta_omega_grid,
            n_layers,
            n_pol,
            series_w2,
            &mut out,
            |_, _, _| {},
        );
    }
    Ok((out.into_pyarray(py), diagnostic))
}
