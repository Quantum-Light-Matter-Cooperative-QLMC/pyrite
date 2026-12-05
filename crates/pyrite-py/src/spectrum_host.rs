//! Bindings of the NumPy host routines of `montecarlo/spectrum`
//! (`cxr/_recoil.py`, `cxr/_batched.py`, `brem_lattice_share.py`,
//! `segment_escape.py`).
//!
//! One function per routed host routine, named `spectrum_host_` plus the
//! Python name without its leading underscore. The line-factor and
//! polarization routines take floats or float64 arrays of any shape and
//! strides (broadcast with NumPy's rules); the other routines require
//! C-contiguous float64 (or int64/bool where noted), else a `ValueError`
//! naming the argument.
//!
//! GIL convention. A binding either borrows its read-only inputs and runs
//! the kernel while HOLDING the GIL (no `py.detach`), or copies the inputs
//! into owned buffers and releases the GIL for the call. Holding the GIL is
//! safe because rayon workers never touch Python objects: no Python thread
//! can run while the call executes, so no input can be mutated mid-call, and
//! the borrowed `&[f64]` slices stay valid for the whole call. The cheap
//! elementwise kernels (`spectrum_host_quantum_line_factors`,
//! `spectrum_host_line_recoil_terms`, `spectrum_host_polarization_terms`,
//! `spectrum_host_in_medium_kinematics`, `spectrum_host_line_amplitudes`,
//! `spectrum_host_mean_transmission`, `spectrum_host_exact_mu`) borrow
//! C-contiguous inputs and hold the GIL -- copying them cost about as much
//! as the kernel pass itself.
//! Inputs that are not C-contiguous (Fortran order, strided or zero-stride
//! broadcast views) are still copied in logical order. The lattice-share
//! bindings (`spectrum_host_share_profiles`, `spectrum_host_kernel_at_T`)
//! likewise borrow their large read-only kernel table and hold the GIL. The
//! long-running reduction (`spectrum_host_piece_mean_transmission`) copies
//! its inputs and releases the GIL with `py.detach`, so other Python threads
//! keep running during the call; results are returned as new arrays, so no
//! slice into a Python-owned buffer is ever held while detached.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArrayDyn, PyReadwriteArray2,
    PyReadwriteArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use std::borrow::Cow;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_spectrum::cxr_block;
use pyrite_spectrum::cxr_incoherent;
use pyrite_spectrum::cxr_survivors;
use pyrite_spectrum::escape;
use pyrite_spectrum::formation;
use pyrite_spectrum::lattice_share::{self, KernelGrid};
use pyrite_spectrum::laue_modes;
use pyrite_spectrum::polarization;
use pyrite_spectrum::recoil::{self, BcastArg, BcastGrid, SpectrumHostError};
use pyrite_spectrum::window_plan::{self, WindowTail};

/// Map the kernel error to the binding's `ValueError`.
fn host_err(err: SpectrumHostError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// A C-contiguous 1-D array as a slice, or a `ValueError` naming the argument.
fn slice1<'a>(name: &str, array: &'a PyReadonlyArray1<'a, f64>) -> PyResult<&'a [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 1-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 1-D array")))
}

/// A C-contiguous 2-D array as a row-major slice, or a `ValueError` naming it.
fn slice2<'a>(name: &str, array: &'a PyReadonlyArray2<'a, f64>) -> PyResult<&'a [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 2-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 2-D array")))
}

/// A C-contiguous 3-D array as a row-major slice, or a `ValueError` naming it.
fn slice3<'a>(name: &str, array: &'a PyReadonlyArray3<'a, f64>) -> PyResult<&'a [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 3-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 3-D array")))
}

/// A C-contiguous 4-D array as a row-major slice, or a `ValueError` naming it.
fn slice4<'a>(name: &str, array: &'a PyReadonlyArray4<'a, f64>) -> PyResult<&'a [f64]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous 4-D array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous 4-D array")))
}

/// The `threads` keyword of a parallel binding as `usize`, or a `ValueError`.
///
/// `threads=1` runs the kernel inline without a rayon pool; larger values run
/// on the shared pool of that size; the result is bit-identical either way.
fn threads_arg(threads: i64) -> PyResult<usize> {
    usize::try_from(threads)
        .map_err(|_| PyValueError::new_err("threads must be a non-negative integer"))
}

/// One host-routine argument: a Python float or a float64 array of any shape
/// and strides, the array borrowed (not copied) for the call.
enum HostArg<'a> {
    /// A scalar, broadcast over every output element.
    Scalar(f64),
    /// A borrowed float64 array and its shape.
    Array {
        shape: Vec<usize>,
        array: PyReadonlyArrayDyn<'a, f64>,
    },
}

/// Extract one scalar-or-array argument, or a `ValueError` naming it.
///
/// Any ndarray must be float64 (another dtype is a `ValueError` naming the
/// argument). The array is borrowed for the rest of the call -- the caller
/// runs the kernel while holding the GIL, so no Python thread can mutate
/// it -- and `broadcast_args` copies it in logical order only when it is not
/// C-contiguous (Fortran order, strided or zero-stride ``np.broadcast_to``
/// views), without materializing the broadcast.
fn host_arg<'a>(name: &str, obj: &Bound<'a, PyAny>) -> PyResult<HostArg<'a>> {
    if obj.cast::<PyUntypedArray>().is_ok() {
        let array = obj
            .extract::<PyReadonlyArrayDyn<'a, f64>>()
            .map_err(|_| PyValueError::new_err(format!("{name} must be a float64 array")))?;
        let shape = array.shape().to_vec();
        return Ok(HostArg::Array { shape, array });
    }
    if let Ok(value) = obj.extract::<f64>() {
        return Ok(HostArg::Scalar(value));
    }
    Err(PyValueError::new_err(format!(
        "{name} must be a float or a float64 array"
    )))
}

/// Normalize scalar-or-array arguments to a broadcast grid: the
/// `np.broadcast_shapes` of the argument shapes (incompatible shapes raise
/// the NumPy-style `ValueError`) plus one [`BcastArg`] per argument.
///
/// C-contiguous arrays are borrowed as slices; the others are copied once in
/// logical order, element by element. `as_slice` alone is not enough: it also
/// accepts Fortran-contiguous arrays, which it would hand out as a row-major
/// slice. The returned args borrow `args`, which the binding keeps alive for
/// the whole kernel call.
fn broadcast_args<'a>(args: &'a [HostArg<'a>]) -> PyResult<(BcastGrid, Vec<BcastArg<'a>>)> {
    let shapes: Vec<Vec<usize>> = args
        .iter()
        .map(|arg| match arg {
            HostArg::Scalar(_) => Vec::new(),
            HostArg::Array { shape, .. } => shape.clone(),
        })
        .collect();
    let shape_refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let out_shape = recoil::broadcast_shape(&shape_refs).map_err(|_| {
        let listed = shapes
            .iter()
            .map(|s| {
                format!(
                    "({})",
                    s.iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        PyValueError::new_err(format!(
            "operands could not be broadcast together with shapes {listed}"
        ))
    })?;
    let grid = BcastGrid::new(out_shape).map_err(host_err)?;
    let bargs = args
        .iter()
        .map(|arg| match arg {
            HostArg::Scalar(v) => Ok(BcastArg::scalar(*v, grid.ndim())),
            HostArg::Array { shape, array } => {
                let data = if array.is_c_contiguous() {
                    match array.as_slice() {
                        Ok(slice) => Cow::Borrowed(slice),
                        Err(_) => {
                            Cow::Owned(array.as_array().iter().copied().collect::<Vec<f64>>())
                        }
                    }
                } else {
                    Cow::Owned(array.as_array().iter().copied().collect::<Vec<f64>>())
                };
                BcastArg::new(grid.shape(), shape, data)
            }
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(host_err)?;
    Ok((grid, bargs))
}

/// `cxr/_recoil.py::_quantum_line_factors`: `(pxr_num, f_cbs)` over the
/// broadcast grid.
///
/// Each of the ten kinematic arguments is a float or a float64 array of any
/// shape and strides; the output shape is `np.broadcast_shapes` of the
/// arguments (incompatible shapes raise the NumPy-style `ValueError`) and
/// both outputs are new C-contiguous float64 arrays of that shape (a 0-d
/// shape when every argument is a scalar). `threads` (default 1) is the
/// rayon worker count. C-contiguous array arguments are borrowed and the
/// call holds the GIL (see the module doc); other layouts are copied in
/// logical order.
#[pyfunction]
#[pyo3(name = "spectrum_host_quantum_line_factors")]
#[pyo3(signature = (h, gamma, vdg, k_dot_v, k_dot_g, g2, k2, v_dot_e, g_dot_e, k_dot_e, threads = 1))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn quantum_line_factors<'py>(
    py: Python<'py>,
    h: &Bound<'_, PyAny>,
    gamma: &Bound<'_, PyAny>,
    vdg: &Bound<'_, PyAny>,
    k_dot_v: &Bound<'_, PyAny>,
    k_dot_g: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    k2: &Bound<'_, PyAny>,
    v_dot_e: &Bound<'_, PyAny>,
    g_dot_e: &Bound<'_, PyAny>,
    k_dot_e: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
    let args = vec![
        host_arg("h", h)?,
        host_arg("gamma", gamma)?,
        host_arg("vdg", vdg)?,
        host_arg("k_dot_v", k_dot_v)?,
        host_arg("k_dot_g", k_dot_g)?,
        host_arg("g2", g2)?,
        host_arg("k2", k2)?,
        host_arg("v_dot_e", v_dot_e)?,
        host_arg("g_dot_e", g_dot_e)?,
        host_arg("k_dot_e", k_dot_e)?,
    ];
    let (grid, bargs) = broadcast_args(&args)?;
    let threads = threads_arg(threads)?;
    let mut out = vec![(0.0, 0.0); grid.len()];
    // Cheap elementwise kernel: the inputs are borrowed and the call holds
    // the GIL (no `py.detach`), so no Python thread can mutate them.
    recoil::quantum_line_factors(&bargs, &grid, &mut out, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    let pxr_num: Vec<f64> = out.iter().map(|pair| pair.0).collect();
    let f_cbs: Vec<f64> = out.iter().map(|pair| pair.1).collect();
    Ok((
        PyArray1::from_vec(py, pxr_num).reshape(shape.clone())?,
        PyArray1::from_vec(py, f_cbs).reshape(shape)?,
    ))
}

/// `cxr/_recoil.py::_line_recoil_terms`: `(r_num, r_den, inv_E)` over the
/// broadcast grid.
///
/// Each argument is a float or a float64 array of any shape and strides; the
/// output shape is `np.broadcast_shapes` of the arguments and all three
/// outputs are new C-contiguous float64 arrays of that shape (a 0-d shape
/// when every argument is a scalar). `threads` (default 1) is the rayon
/// worker count. C-contiguous array arguments are borrowed and the call
/// holds the GIL (see the module doc); other layouts are copied in logical
/// order.
#[pyfunction]
#[pyo3(name = "spectrum_host_line_recoil_terms")]
#[pyo3(signature = (gamma, g2, n_dot_g, threads = 1))]
#[allow(clippy::type_complexity)]
fn line_recoil_terms<'py>(
    py: Python<'py>,
    gamma: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    n_dot_g: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<(
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
)> {
    let args = vec![
        host_arg("gamma", gamma)?,
        host_arg("g2", g2)?,
        host_arg("n_dot_g", n_dot_g)?,
    ];
    let (grid, bargs) = broadcast_args(&args)?;
    let threads = threads_arg(threads)?;
    let n = grid.len();
    let (mut r_num, mut r_den, mut inv_e) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    // Cheap elementwise kernel: borrowed inputs, GIL held for the call.
    recoil::line_recoil_terms(&bargs, &grid, &mut r_num, &mut r_den, &mut inv_e, threads)
        .map_err(host_err)?;
    let shape = grid.shape().to_vec();
    Ok((
        PyArray1::from_vec(py, r_num).reshape(shape.clone())?,
        PyArray1::from_vec(py, r_den).reshape(shape.clone())?,
        PyArray1::from_vec(py, inv_e).reshape(shape)?,
    ))
}

/// `cxr/_batched.py::_polarization_terms`: `(v_dot_e, k_dot_e)` over the
/// broadcast grid.
///
/// Each of the eleven arguments (`vx, vy, vz, ex, ey, ez, g0, g1, g2,
/// omega_res, delta`) is a float or a float64 array of any shape and strides
/// -- production mixes `(nb, N_g)` blocks, `(1, N_g)` rows, `(nb, 1)` columns
/// and scalars. The output shape is `np.broadcast_shapes` of the arguments
/// and both outputs are new C-contiguous float64 arrays of that shape.
/// `threads` (default 1) is the rayon worker count. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc);
/// other layouts are copied in logical order.
#[pyfunction]
#[pyo3(name = "spectrum_host_polarization_terms")]
#[pyo3(signature = (vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta, threads = 1))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn polarization_terms<'py>(
    py: Python<'py>,
    vx: &Bound<'_, PyAny>,
    vy: &Bound<'_, PyAny>,
    vz: &Bound<'_, PyAny>,
    ex: &Bound<'_, PyAny>,
    ey: &Bound<'_, PyAny>,
    ez: &Bound<'_, PyAny>,
    g0: &Bound<'_, PyAny>,
    g1: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    omega_res: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
    let args = vec![
        host_arg("vx", vx)?,
        host_arg("vy", vy)?,
        host_arg("vz", vz)?,
        host_arg("ex", ex)?,
        host_arg("ey", ey)?,
        host_arg("ez", ez)?,
        host_arg("g0", g0)?,
        host_arg("g1", g1)?,
        host_arg("g2", g2)?,
        host_arg("omega_res", omega_res)?,
        host_arg("delta", delta)?,
    ];
    let (grid, bargs) = broadcast_args(&args)?;
    let threads = threads_arg(threads)?;
    let mut out = vec![(0.0, 0.0); grid.len()];
    // Cheap elementwise kernel: borrowed inputs, GIL held for the call.
    polarization::polarization_terms(&bargs, &grid, &mut out, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    let v_dot_e: Vec<f64> = out.iter().map(|pair| pair.0).collect();
    let k_dot_e: Vec<f64> = out.iter().map(|pair| pair.1).collect();
    Ok((
        PyArray1::from_vec(py, v_dot_e).reshape(shape.clone())?,
        PyArray1::from_vec(py, k_dot_e).reshape(shape)?,
    ))
}

/// `brem_lattice_share.py::_kernel_at_T`: `H` at `T_keV` as a `(S, theta, x)`
/// float64 array; `S` is `rows.len()` (all `g` nodes when `rows` is `None`).
///
/// `mass` is the C-contiguous row-major `(g, T, theta, x)` float64 kernel
/// array, `t_nodes` the 1-D `T` nodes [keV], `rows` an optional 1-D int64
/// index array into the `g` nodes, and `t_kev` the incident energy [keV] (the
/// caller checks it is inside the `T` node range). `threads` (default 1) is
/// the rayon worker count.
#[pyfunction]
#[pyo3(name = "spectrum_host_kernel_at_T")]
#[pyo3(signature = (mass, t_nodes, rows, t_kev, threads = 1))]
fn kernel_at_t<'py>(
    py: Python<'py>,
    mass: PyReadonlyArray4<'_, f64>,
    t_nodes: PyReadonlyArray1<'_, f64>,
    rows: Option<PyReadonlyArray1<'_, i64>>,
    t_kev: f64,
    threads: i64,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let dims = mass.shape();
    let dims = [dims[0], dims[1], dims[2], dims[3]];
    // The kernel table is large and read-only, and one call reads only a few
    // of its rows. Copying it before `py.detach` cost more than the whole
    // NumPy reference, so it is borrowed and the call holds the GIL: no
    // Python thread can mutate the table meanwhile.
    let mass = slice4("mass", &mass)?;
    let t_nodes = slice1("t_nodes", &t_nodes)?;
    let rows = match rows {
        Some(rows) => {
            if !rows.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "rows must be a C-contiguous 1-D int64 array",
                ));
            }
            Some(
                rows.as_slice()
                    .map_err(|_| {
                        PyValueError::new_err("rows must be a C-contiguous 1-D int64 array")
                    })?
                    .iter()
                    .map(|&r| usize::try_from(r))
                    .collect::<Result<Vec<usize>, _>>()
                    .map_err(|_| PyValueError::new_err("rows must hold non-negative indices"))?,
            )
        }
        None => None,
    };
    let threads = threads_arg(threads)?;
    let s = rows.as_ref().map_or(dims[0], |r| r.len());
    let mut out = vec![0.0; s * dims[2] * dims[3]];
    lattice_share::kernel_at_t(
        mass,
        dims,
        t_nodes,
        rows.as_deref(),
        t_kev,
        &mut out,
        threads,
    )
    .map_err(host_err)?;
    let shape = [s, dims[2], dims[3]];
    PyArray1::from_vec(py, out).reshape(shape)
}

/// `brem_lattice_share.py::_share_profiles`: `(rows, dens)` with `dens` the
/// row-major `(S, theta, k)` share density at unit weight, or `None` when no
/// `g` is inside the kernel's `|g|` range.
///
/// `g_nodes`, `g`, `t_nodes`, `theta_deg`, `x_edges` and `k` are 1-D
/// C-contiguous float64 arrays, `mass` the C-contiguous row-major
/// `(g, T, theta, x)` float64 kernel array, `used` an optional 1-D bool mask
/// over `g`, and `t_kev` the incident energy [keV] (the caller checks it is
/// inside the `T` node range). `threads` (default 1) is the rayon worker
/// count.
#[pyfunction]
#[pyo3(name = "spectrum_host_share_profiles")]
#[pyo3(signature = (g_nodes, g, t_nodes, mass, theta_deg, x_edges, t_kev, k, used, threads = 1))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn share_profiles<'py>(
    py: Python<'py>,
    g_nodes: PyReadonlyArray1<'_, f64>,
    g: PyReadonlyArray1<'_, f64>,
    t_nodes: PyReadonlyArray1<'_, f64>,
    mass: PyReadonlyArray4<'_, f64>,
    theta_deg: PyReadonlyArray1<'_, f64>,
    x_edges: PyReadonlyArray1<'_, f64>,
    t_kev: f64,
    k: PyReadonlyArray1<'_, f64>,
    used: Option<PyReadonlyArray1<'_, bool>>,
    threads: i64,
) -> PyResult<Option<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray3<f64>>)>> {
    let dims = mass.shape();
    // The kernel table is large and read-only, and one call reads only the
    // rows its `g` bracket. Copying it before `py.detach` (846 calls in a Cu
    // case) cost twenty times the NumPy reference, so the inputs are
    // borrowed and the call holds the GIL: no Python thread can mutate them
    // meanwhile.
    let mass_v = slice4("mass", &mass)?;
    let g_nodes_v = slice1("g_nodes", &g_nodes)?;
    let t_nodes_v = slice1("t_nodes", &t_nodes)?;
    let theta_deg_v = slice1("theta_deg", &theta_deg)?;
    let x_edges_v = slice1("x_edges", &x_edges)?;
    let g = slice1("g", &g)?;
    let k = slice1("k", &k)?;
    let used_v = match used {
        Some(used) => {
            if !used.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "used must be a C-contiguous 1-D bool array",
                ));
            }
            Some(
                used.as_slice()
                    .map_err(|_| {
                        PyValueError::new_err("used must be a C-contiguous 1-D bool array")
                    })?
                    .to_vec(),
            )
        }
        None => None,
    };
    let threads = threads_arg(threads)?;
    let grid = KernelGrid {
        mass: mass_v,
        g_nodes: g_nodes_v,
        t_nodes: t_nodes_v,
        theta_deg: theta_deg_v,
        x_edges: x_edges_v,
        g: dims[0],
        tn: dims[1],
        th: dims[2],
        x: dims[3],
    };
    let result = lattice_share::share_profiles(&grid, g, t_kev, k, used_v.as_deref(), threads)
        .map_err(host_err)?;
    match result {
        None => Ok(None),
        Some((rows, dens)) => {
            let rows: Vec<i64> = rows.iter().map(|&r| r as i64).collect();
            let s = rows.len();
            let shape = [s, dims[2], k.len()];
            Ok(Some((
                rows.into_pyarray(py),
                PyArray1::from_vec(py, dens).reshape(shape)?,
            )))
        }
    }
}

/// `segment_escape.py::mean_transmission`: the elementwise segment mean of
/// `exp(-tau)` as a 1-D float64 array.
///
/// `tau_start` and `tau_end` are equal-length C-contiguous 1-D float64
/// arrays. `threads` (default 1) is the rayon worker count. The inputs are
/// borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_mean_transmission")]
#[pyo3(signature = (tau_start, tau_end, threads = 1))]
fn mean_transmission<'py>(
    py: Python<'py>,
    tau_start: PyReadonlyArray1<'_, f64>,
    tau_end: PyReadonlyArray1<'_, f64>,
    threads: i64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // Cheap elementwise kernel: the C-contiguous inputs are borrowed and the
    // call holds the GIL (no `py.detach`).
    let tau_start = slice1("tau_start", &tau_start)?;
    let tau_end = slice1("tau_end", &tau_end)?;
    let threads = threads_arg(threads)?;
    let mut out = vec![0.0; tau_start.len()];
    escape::mean_transmission(tau_start, tau_end, &mut out, threads).map_err(host_err)?;
    Ok(out.into_pyarray(py))
}

/// `cxr/_escape_mu.py::ExactMuTable.__call__` on the CPU: the float64 `mu`
/// [1/Angstrom] of a folded EPDL table at each `energy` [eV].
///
/// `knots`, `value` and `slope` are C-contiguous 1-D float64 arrays of one
/// length (at least two nodes) and `energy` a C-contiguous 1-D float64 array;
/// outside `[e_min, e_max]` the value is NaN. `threads` (default 1) is the
/// rayon worker count; the result is bit-identical for any value. A cheap
/// elementwise kernel: the inputs are borrowed and the call holds the GIL
/// (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_exact_mu")]
#[pyo3(signature = (knots, value, slope, energy, e_min, e_max, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn exact_mu<'py>(
    py: Python<'py>,
    knots: PyReadonlyArray1<'_, f64>,
    value: PyReadonlyArray1<'_, f64>,
    slope: PyReadonlyArray1<'_, f64>,
    energy: PyReadonlyArray1<'_, f64>,
    e_min: f64,
    e_max: f64,
    threads: i64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let knots = slice1("knots", &knots)?;
    let value = slice1("value", &value)?;
    let slope = slice1("slope", &slope)?;
    let energy = slice1("energy", &energy)?;
    let threads = threads_arg(threads)?;
    let mut out = vec![0.0; energy.len()];
    escape::exact_mu(knots, value, slope, e_min, e_max, energy, &mut out, threads)
        .map_err(host_err)?;
    Ok(out.into_pyarray(py))
}

/// `segment_escape.py::piece_mean_transmission`: the `(N, M)` float64 array of
/// fraction-weighted piece transmission means.
///
/// `fraction` is a C-contiguous `(N, P)` float64 array, `path_start` and
/// `path_end` C-contiguous `(N, P, K)` float64 arrays, and `mu` a
/// C-contiguous `(N, M, K)` float64 array. `threads` (default 1) is the rayon
/// worker count.
#[pyfunction]
#[pyo3(name = "spectrum_host_piece_mean_transmission")]
#[pyo3(signature = (fraction, path_start, path_end, mu, threads = 1))]
fn piece_mean_transmission<'py>(
    py: Python<'py>,
    fraction: PyReadonlyArray2<'_, f64>,
    path_start: PyReadonlyArray3<'_, f64>,
    path_end: PyReadonlyArray3<'_, f64>,
    mu: PyReadonlyArray3<'_, f64>,
    threads: i64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let fr_shape = fraction.shape();
    let ps_shape = path_start.shape();
    let mu_shape = mu.shape();
    let fraction = slice2("fraction", &fraction)?.to_vec();
    let path_start = slice3("path_start", &path_start)?.to_vec();
    let path_end = slice3("path_end", &path_end)?.to_vec();
    let mu = slice3("mu", &mu)?.to_vec();
    let threads = threads_arg(threads)?;
    let (n, p) = (fr_shape[0], fr_shape[1]);
    let k = ps_shape[2];
    let m = mu_shape[1];
    let mut out = vec![0.0; n * m];
    py.detach(|| {
        escape::piece_mean_transmission(
            &fraction,
            &path_start,
            &path_end,
            &mu,
            n,
            p,
            k,
            m,
            &mut out,
            threads,
        )
    })
    .map_err(host_err)?;
    PyArray1::from_vec(py, out).reshape([n, m])
}

/// A 1-D float64 table argument (the `delta_tab`/`e_tab` columns): the array
/// plus, when it is not C-contiguous, a copy in logical order. The C-contiguous
/// case is borrowed and the call holds the GIL (see the module doc); the copy
/// keeps the borrowed-slice discipline for the other layouts.
fn table_arg<'a>(
    name: &str,
    obj: &'a Bound<'a, PyAny>,
) -> PyResult<(PyReadonlyArrayDyn<'a, f64>, Option<Vec<f64>>)> {
    let array = obj
        .extract::<PyReadonlyArrayDyn<'a, f64>>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1-D float64 array")))?;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1-D float64 array"
        )));
    }
    let copied = if array.is_c_contiguous() {
        None
    } else {
        Some(array.as_array().iter().copied().collect::<Vec<f64>>())
    };
    Ok((array, copied))
}

/// The borrowed-or-copied flat slice of a `table_arg` result.
fn table_slice<'a>(
    name: &str,
    array: &'a PyReadonlyArrayDyn<'a, f64>,
    copied: &'a Option<Vec<f64>>,
) -> PyResult<&'a [f64]> {
    match copied {
        Some(v) => Ok(v.as_slice()),
        None => array.as_slice().map_err(|_| {
            PyValueError::new_err(format!("{name} must be a C-contiguous 1-D float64 array"))
        }),
    }
}

/// `cxr/_kernels.py::_in_medium_kinematics`: the fused in-medium resonance
/// root, `(denom, delta)` over the broadcast grid.
///
/// `denom_vac`, `v_dot_g` and the optional `v_dot_grad`/`grad2` (`None` when
/// omitted; `v_dot_grad=None` applies the bulk default `denom_vac - 1`) are
/// floats or float64 arrays of any shape and strides, broadcast with NumPy's
/// rules. `delta_tab` and `e_tab` are 1-D float64 arrays of equal length
/// (`e_tab` ascending, at least two nodes). The outputs are new C-contiguous
/// float64 arrays of the broadcast shape, `denom` NaN where unsettled.
/// `threads` (default 1) is the rayon worker count. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc);
/// other layouts are copied in logical order.
#[pyfunction]
#[pyo3(name = "spectrum_host_in_medium_kinematics")]
#[pyo3(signature = (denom_vac, v_dot_g, v_dot_grad, grad2, delta_tab, e_tab, hbarc, rtol, threads = 1))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn in_medium_kinematics<'py>(
    py: Python<'py>,
    denom_vac: &Bound<'_, PyAny>,
    v_dot_g: &Bound<'_, PyAny>,
    v_dot_grad: &Bound<'_, PyAny>,
    grad2: &Bound<'_, PyAny>,
    delta_tab: &Bound<'_, PyAny>,
    e_tab: &Bound<'_, PyAny>,
    hbarc: f64,
    rtol: f64,
    threads: i64,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
    let has_v_dot_grad = !v_dot_grad.is_none();
    let has_grad2 = !grad2.is_none();
    let mut host_args = vec![
        host_arg("denom_vac", denom_vac)?,
        host_arg("v_dot_g", v_dot_g)?,
    ];
    if has_v_dot_grad {
        host_args.push(host_arg("v_dot_grad", v_dot_grad)?);
    }
    if has_grad2 {
        host_args.push(host_arg("grad2", grad2)?);
    }
    let (delta_arr, delta_copy) = table_arg("delta_tab", delta_tab)?;
    let (e_arr, e_copy) = table_arg("e_tab", e_tab)?;
    let delta_tab_v = table_slice("delta_tab", &delta_arr, &delta_copy)?;
    let e_tab_v = table_slice("e_tab", &e_arr, &e_copy)?;
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    // Cheap elementwise kernel: borrowed (or once-copied) inputs, GIL held.
    let v_dot_grad_a = if has_v_dot_grad {
        Some(&bargs[2])
    } else {
        None
    };
    let grad2_a = if has_grad2 {
        Some(&bargs[usize::from(has_v_dot_grad) + 2])
    } else {
        None
    };
    let root = cxr_block::in_medium_root(
        &bargs[0],
        &bargs[1],
        v_dot_grad_a,
        grad2_a,
        delta_tab_v,
        e_tab_v,
        hbarc,
        rtol,
        &grid,
        threads,
    )
    .map_err(host_err)?;
    let shape = grid.shape().to_vec();
    Ok((
        PyArray1::from_vec(py, root.denom).reshape(shape.clone())?,
        PyArray1::from_vec(py, root.delta).reshape(shape)?,
    ))
}

/// `cxr/_batched.py::_line_amplitudes`: the fused two-polarization line
/// amplitude, `(A2, A2_pxr, A2_cbs)` over the broadcast grid.
///
/// Each of the 28 kinematic arguments (`vx, vy, vz, ex_s, ey_s, ez_s, ex_p,
/// ey_p, ez_p, g0, g1, g2_grad, omega_res, delta, g_dot_es, g_dot_ep, chi_re,
/// chi_im, u_re, u_im, g2, om, vdg, k_dot_g, k_dot_v, gamma, detuning, h`) is
/// a float or a float64 array of any shape and strides, broadcast with NumPy's
/// rules (`(nb, N_g)` blocks, `(nb, 1)` columns, `(1, N_g)` rows, scalars).
/// `A2` is `|A|^2` summed over both polarizations in the reference order; with
/// `with_components`, `A2_pxr` and `A2_cbs` are the summed PXR/CBS components,
/// else both are `None`. `threads` (default 1) is the rayon worker count.
/// C-contiguous array arguments are borrowed and the call holds the GIL (see
/// the module doc); other layouts are copied in logical order.
#[pyfunction]
#[pyo3(name = "spectrum_host_line_amplitudes")]
#[pyo3(signature = (vx, vy, vz, ex_s, ey_s, ez_s, ex_p, ey_p, ez_p, g0, g1, g2_grad, omega_res, delta, g_dot_es, g_dot_ep, chi_re, chi_im, u_re, u_im, g2, om, vdg, k_dot_g, k_dot_v, gamma, detuning, h, with_components, threads = 1))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn line_amplitudes<'py>(
    py: Python<'py>,
    vx: &Bound<'_, PyAny>,
    vy: &Bound<'_, PyAny>,
    vz: &Bound<'_, PyAny>,
    ex_s: &Bound<'_, PyAny>,
    ey_s: &Bound<'_, PyAny>,
    ez_s: &Bound<'_, PyAny>,
    ex_p: &Bound<'_, PyAny>,
    ey_p: &Bound<'_, PyAny>,
    ez_p: &Bound<'_, PyAny>,
    g0: &Bound<'_, PyAny>,
    g1: &Bound<'_, PyAny>,
    g2_grad: &Bound<'_, PyAny>,
    omega_res: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
    g_dot_es: &Bound<'_, PyAny>,
    g_dot_ep: &Bound<'_, PyAny>,
    chi_re: &Bound<'_, PyAny>,
    chi_im: &Bound<'_, PyAny>,
    u_re: &Bound<'_, PyAny>,
    u_im: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    om: &Bound<'_, PyAny>,
    vdg: &Bound<'_, PyAny>,
    k_dot_g: &Bound<'_, PyAny>,
    k_dot_v: &Bound<'_, PyAny>,
    gamma: &Bound<'_, PyAny>,
    detuning: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    with_components: bool,
    threads: i64,
) -> PyResult<(
    Bound<'py, PyArrayDyn<f64>>,
    Option<Bound<'py, PyArrayDyn<f64>>>,
    Option<Bound<'py, PyArrayDyn<f64>>>,
)> {
    const NAMES: [&str; 28] = [
        "vx",
        "vy",
        "vz",
        "ex_s",
        "ey_s",
        "ez_s",
        "ex_p",
        "ey_p",
        "ez_p",
        "g0",
        "g1",
        "g2_grad",
        "omega_res",
        "delta",
        "g_dot_es",
        "g_dot_ep",
        "chi_re",
        "chi_im",
        "u_re",
        "u_im",
        "g2",
        "om",
        "vdg",
        "k_dot_g",
        "k_dot_v",
        "gamma",
        "detuning",
        "h",
    ];
    let objs: [&Bound<'_, PyAny>; 28] = [
        vx, vy, vz, ex_s, ey_s, ez_s, ex_p, ey_p, ez_p, g0, g1, g2_grad, omega_res, delta,
        g_dot_es, g_dot_ep, chi_re, chi_im, u_re, u_im, g2, om, vdg, k_dot_g, k_dot_v, gamma,
        detuning, h,
    ];
    let mut host_args = Vec::with_capacity(28);
    for (name, obj) in NAMES.iter().zip(objs) {
        host_args.push(host_arg(name, obj)?);
    }
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    // Cheap elementwise kernel: borrowed (or once-copied) inputs, GIL held.
    let amps =
        cxr_block::line_amplitudes(&bargs, &grid, with_components, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    let a2 = PyArray1::from_vec(py, amps.a2).reshape(shape.clone())?;
    let a2_pxr = amps
        .a2_pxr
        .map(|v| PyArray1::from_vec(py, v).reshape(shape.clone()))
        .transpose()?;
    let a2_cbs = amps
        .a2_cbs
        .map(|v| PyArray1::from_vec(py, v).reshape(shape))
        .transpose()?;
    Ok((a2, a2_pxr, a2_cbs))
}

/// Register the spectrum host bindings.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(quantum_line_factors, m)?)?;
    m.add_function(wrap_pyfunction!(line_recoil_terms, m)?)?;
    m.add_function(wrap_pyfunction!(polarization_terms, m)?)?;
    m.add_function(wrap_pyfunction!(in_medium_kinematics, m)?)?;
    m.add_function(wrap_pyfunction!(line_amplitudes, m)?)?;
    m.add_function(wrap_pyfunction!(kernel_at_t, m)?)?;
    m.add_function(wrap_pyfunction!(share_profiles, m)?)?;
    m.add_function(wrap_pyfunction!(mean_transmission, m)?)?;
    m.add_function(wrap_pyfunction!(piece_mean_transmission, m)?)?;
    m.add_function(wrap_pyfunction!(exact_mu, m)?)?;
    m.add_function(wrap_pyfunction!(share_integrals, m)?)?;
    m.add_function(wrap_pyfunction!(share_theta_delta, m)?)?;
    m.add_function(wrap_pyfunction!(block_kinematics, m)?)?;
    m.add_function(wrap_pyfunction!(slope_allowed, m)?)?;
    m.add_function(wrap_pyfunction!(escape_weights, m)?)?;
    m.add_function(wrap_pyfunction!(escape_survivors, m)?)?;
    m.add_function(wrap_pyfunction!(incoherent_block, m)?)?;
    m.add_function(wrap_pyfunction!(laue_mode_grid, m)?)?;
    m.add_function(wrap_pyfunction!(formation_factor, m)?)?;
    m.add_function(wrap_pyfunction!(recoil_pair_tail, m)?)?;
    m.add_function(wrap_pyfunction!(window_plan_binding, m)?)?;
    Ok(())
}

/// Integrate base and corrected DDCS on the selected incident-energy rows.
#[pyfunction]
#[pyo3(name = "spectrum_host_share_integrals")]
#[pyo3(signature = (base, ddcs, touched, widths, cosine, sine, *, threads=1))]
#[allow(clippy::too_many_arguments)]
fn share_integrals<'py>(
    py: Python<'py>,
    base: &Bound<'py, PyAny>,
    ddcs: &Bound<'py, PyAny>,
    touched: &Bound<'py, PyAny>,
    widths: &Bound<'py, PyAny>,
    cosine: &Bound<'py, PyAny>,
    sine: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = share_threads)] threads: usize,
) -> PyResult<[Bound<'py, PyArray2<f64>>; 2]> {
    let base: PyReadonlyArray3<'_, f64> = share_array(base, "base")?;
    let ddcs: PyReadonlyArray3<'_, f64> = share_array(ddcs, "ddcs")?;
    let touched: PyReadonlyArray1<'_, bool> = share_array(touched, "touched")?;
    let widths = share_array(widths, "widths")?;
    let cosine = share_array(cosine, "cosine")?;
    let sine = share_array(sine, "sine")?;
    let [nt, nk, theta] = [ddcs.shape()[0], ddcs.shape()[1], ddcs.shape()[2]];
    if base.shape() != ddcs.shape() {
        return Err(PyValueError::new_err(
            "base must have the same shape as ddcs",
        ));
    }
    if touched.len() != nt {
        return Err(PyValueError::new_err(
            "touched must match the ddcs energy axis",
        ));
    }
    for (name, array) in [("widths", &widths), ("cosine", &cosine), ("sine", &sine)] {
        if array.len().checked_add(1) != Some(theta) {
            return Err(PyValueError::new_err(format!(
                "{name} must match the ddcs theta intervals"
            )));
        }
    }
    let touched = touched
        .as_slice()
        .map_err(|_| PyValueError::new_err("touched must be a C-contiguous 1-D bool array"))?;
    let result = lattice_share::solid_angle_integrals(
        slice3("base", &base)?,
        slice3("ddcs", &ddcs)?,
        touched,
        nk,
        [
            slice1("widths", &widths)?,
            slice1("cosine", &cosine)?,
            slice1("sine", &sine)?,
        ],
        threads,
    )
    .map_err(PyValueError::new_err)?;
    let (old, new): (Vec<_>, Vec<_>) = result.into_iter().map(|[old, new]| (old, new)).unzip();
    let shape = [nt, nk];
    Ok([
        PyArray1::from_vec(py, old).reshape(shape)?,
        PyArray1::from_vec(py, new).reshape(shape)?,
    ])
}

/// Interpolate all photon-energy columns of a correction onto the table grid.
#[pyfunction]
#[pyo3(name = "spectrum_host_share_theta_delta")]
#[pyo3(signature = (theta, nodes, delta, *, threads=1))]
fn share_theta_delta<'py>(
    py: Python<'py>,
    theta: &Bound<'py, PyAny>,
    nodes: &Bound<'py, PyAny>,
    delta: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = share_threads)] threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let theta = share_array(theta, "theta")?;
    let nodes = share_array(nodes, "nodes")?;
    let delta: PyReadonlyArray2<'_, f64> = share_array(delta, "delta")?;
    if delta.shape()[0] != nodes.len() {
        return Err(PyValueError::new_err("delta rows must match nodes"));
    }
    let k_count = delta.shape()[1];
    let result = lattice_share::interpolate_theta_delta(
        slice1("theta", &theta)?,
        slice1("nodes", &nodes)?,
        slice2("delta", &delta)?,
        k_count,
        threads,
    )
    .map_err(PyValueError::new_err)?;
    PyArray1::from_vec(py, result).reshape([k_count, theta.len()])
}

fn share_array<'py, T: numpy::Element, D: numpy::ndarray::Dimension>(
    argument: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<numpy::PyReadonlyArray<'py, T, D>> {
    let array = argument.cast::<numpy::PyArray<T, D>>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be an array with the expected rank and dtype"
        ))
    })?;
    array
        .try_readonly()
        .map_err(|err| PyValueError::new_err(format!("{name}: {err}")))
}

/// Decode a lattice-share worker count and report invalid values as `ValueError`.
pub(crate) fn share_threads(argument: &Bound<'_, PyAny>) -> PyResult<usize> {
    argument
        .extract()
        .map_err(|_| PyValueError::new_err("threads must be a non-negative integer"))
}

/// The six `_cxr_kin_core` outputs of `spectrum_host_block_kinematics`.
type BlockKinematicsArrays<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// `cxr/_block_prologue.py::block_n_dot_g` followed by
/// `cxr/_kernels.py::_cxr_kin_core`: `(omega_res, v_dot_g, detuning, k_dot_g,
/// v_dot_kg, k_dot_v)` on the broadcast grid of the 15 arguments.
///
/// Each argument is a float or a float64 array of any shape and strides, and
/// they must broadcast together. `threads` (default 1) is the rayon worker
/// count; the result is bit-identical for any value. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_block_kinematics")]
#[pyo3(signature = (vx, vy, vz, gx, gy, gz, g0, g1, g2_grad, n_dot_g, delta, denom, g2, r_num, r_den, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn block_kinematics<'py>(
    py: Python<'py>,
    vx: &Bound<'_, PyAny>,
    vy: &Bound<'_, PyAny>,
    vz: &Bound<'_, PyAny>,
    gx: &Bound<'_, PyAny>,
    gy: &Bound<'_, PyAny>,
    gz: &Bound<'_, PyAny>,
    g0: &Bound<'_, PyAny>,
    g1: &Bound<'_, PyAny>,
    g2_grad: &Bound<'_, PyAny>,
    n_dot_g: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
    denom: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    r_num: &Bound<'_, PyAny>,
    r_den: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<BlockKinematicsArrays<'py>> {
    const NAMES: [&str; 15] = [
        "vx", "vy", "vz", "gx", "gy", "gz", "g0", "g1", "g2_grad", "n_dot_g", "delta", "denom",
        "g2", "r_num", "r_den",
    ];
    let objs: [&Bound<'_, PyAny>; 15] = [
        vx, vy, vz, gx, gy, gz, g0, g1, g2_grad, n_dot_g, delta, denom, g2, r_num, r_den,
    ];
    let mut host_args = Vec::with_capacity(15);
    for (name, obj) in NAMES.iter().zip(objs) {
        host_args.push(host_arg(name, obj)?);
    }
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    // Cheap elementwise kernel: borrowed (or once-copied) inputs, GIL held.
    let kin = cxr_block::block_kinematics(&bargs, &grid, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    let out = |values: Vec<f64>| PyArray1::from_vec(py, values).reshape(shape.clone());
    Ok((
        out(kin.omega_res)?,
        out(kin.v_dot_g)?,
        out(kin.detuning)?,
        out(kin.k_dot_g)?,
        out(kin.v_dot_kg)?,
        out(kin.k_dot_v)?,
    ))
}

/// The `(slope, allowed)` outputs of `spectrum_host_slope_allowed`.
type SlopeAllowedArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<bool>>);

/// `cxr/_block_prologue.py::block_slope_keep` without the final `keep &`:
/// `(slope, allowed)` on the broadcast grid of `denom, omega_res, inv_e,
/// gamma`, with `slope = denom * (1 / (1 - omega_res inv_e))` and `allowed =
/// (denom > 0) & (omega_res inv_e <= 1 - 1/gamma)`.
///
/// Each argument is a float or a float64 array of any shape and strides, and
/// they must broadcast together. `threads` (default 1) is the rayon worker
/// count; the result is bit-identical for any value. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_slope_allowed")]
#[pyo3(signature = (denom, omega_res, inv_e, gamma, threads = 1))]
fn slope_allowed<'py>(
    py: Python<'py>,
    denom: &Bound<'_, PyAny>,
    omega_res: &Bound<'_, PyAny>,
    inv_e: &Bound<'_, PyAny>,
    gamma: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<SlopeAllowedArrays<'py>> {
    let host_args = vec![
        host_arg("denom", denom)?,
        host_arg("omega_res", omega_res)?,
        host_arg("inv_E", inv_e)?,
        host_arg("gamma", gamma)?,
    ];
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    let (slope, allowed) = cxr_block::slope_allowed(&bargs, &grid, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    Ok((
        PyArray1::from_vec(py, slope).reshape(shape.clone())?,
        PyArray1::from_vec(py, allowed).reshape(shape)?,
    ))
}

/// The `(T_abs, pref, a_width, weight, ok)` outputs of `spectrum_host_escape_weights`.
type EscapeWeightArrays<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<bool>>,
);

/// `cxr/_batched.py::_escape_weights` after the transmission call:
/// `(T_abs, pref, a_width, weight, ok)` on the broadcast grid, with
/// `ok = isfinite(weight) & (weight > 0)` (the caller applies `keep & ok`).
///
/// Each argument is a float or a float64 array of any shape and strides, and
/// they must broadcast together. `threads` (default 1) is the rayon worker
/// count; the result is bit-identical for any value. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_escape_weights")]
#[pyo3(signature = (omega_res, t_l, t_raw, piece_fraction, denom, a2, wm, alpha_fs, pref_c1, two_hbarc, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn escape_weights<'py>(
    py: Python<'py>,
    omega_res: &Bound<'_, PyAny>,
    t_l: &Bound<'_, PyAny>,
    t_raw: &Bound<'_, PyAny>,
    piece_fraction: &Bound<'_, PyAny>,
    denom: &Bound<'_, PyAny>,
    a2: &Bound<'_, PyAny>,
    wm: &Bound<'_, PyAny>,
    alpha_fs: &Bound<'_, PyAny>,
    pref_c1: &Bound<'_, PyAny>,
    two_hbarc: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<EscapeWeightArrays<'py>> {
    const NAMES: [&str; 10] = [
        "omega_res",
        "t_L",
        "T_raw",
        "piece_fraction",
        "denom",
        "A2",
        "WM",
        "alpha_fs",
        "pref_c1",
        "two_hbarc",
    ];
    let objs: [&Bound<'_, PyAny>; 10] = [
        omega_res,
        t_l,
        t_raw,
        piece_fraction,
        denom,
        a2,
        wm,
        alpha_fs,
        pref_c1,
        two_hbarc,
    ];
    let mut host_args = Vec::with_capacity(10);
    for (name, obj) in NAMES.iter().zip(objs) {
        host_args.push(host_arg(name, obj)?);
    }
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    let w = cxr_block::escape_weights(&bargs, &grid, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    let out = |values: Vec<f64>| PyArray1::from_vec(py, values).reshape(shape.clone());
    Ok((
        out(w.t_abs)?,
        out(w.pref)?,
        out(w.a_width)?,
        out(w.weight)?,
        PyArray1::from_vec(py, w.ok).reshape(shape.clone())?,
    ))
}

/// The `(gm_idx, E_r, a_width, weight)` outputs of `spectrum_host_escape_survivors`.
type SurvivorArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `cxr/_batched.py::_escape_weights` after the transmission call, then the
/// survivor compaction of `_batched_incoherent_block`: `(gm_idx, E_r,
/// a_width, weight)` of the pairs where `keep & isfinite(weight) & (weight >
/// 0)`, in `flatnonzero` order.
///
/// The eleven float arguments are floats or float64 arrays of any shape and
/// strides that broadcast together; `keep` is a C-contiguous bool array of the
/// broadcast grid's shape. `threads` (default 1) is the rayon worker count;
/// the result is bit-identical for any value. C-contiguous array arguments are
/// borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_escape_survivors")]
#[pyo3(signature = (omega_res, t_l, t_raw, piece_fraction, denom, a2, wm, alpha_fs, pref_c1, two_hbarc, e_res, keep, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn escape_survivors<'py>(
    py: Python<'py>,
    omega_res: &Bound<'_, PyAny>,
    t_l: &Bound<'_, PyAny>,
    t_raw: &Bound<'_, PyAny>,
    piece_fraction: &Bound<'_, PyAny>,
    denom: &Bound<'_, PyAny>,
    a2: &Bound<'_, PyAny>,
    wm: &Bound<'_, PyAny>,
    alpha_fs: &Bound<'_, PyAny>,
    pref_c1: &Bound<'_, PyAny>,
    two_hbarc: &Bound<'_, PyAny>,
    e_res: &Bound<'_, PyAny>,
    keep: PyReadonlyArrayDyn<'_, bool>,
    threads: i64,
) -> PyResult<SurvivorArrays<'py>> {
    const NAMES: [&str; 11] = [
        "omega_res",
        "t_L",
        "T_raw",
        "piece_fraction",
        "denom",
        "A2",
        "WM",
        "alpha_fs",
        "pref_c1",
        "two_hbarc",
        "E_res",
    ];
    let objs: [&Bound<'_, PyAny>; 11] = [
        omega_res,
        t_l,
        t_raw,
        piece_fraction,
        denom,
        a2,
        wm,
        alpha_fs,
        pref_c1,
        two_hbarc,
        e_res,
    ];
    let mut host_args = Vec::with_capacity(11);
    for (name, obj) in NAMES.iter().zip(objs) {
        host_args.push(host_arg(name, obj)?);
    }
    let (grid, bargs) = broadcast_args(&host_args)?;
    if keep.shape() != grid.shape() || !keep.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "keep must be a C-contiguous bool array of the broadcast grid's shape",
        ));
    }
    let keep = keep
        .as_slice()
        .map_err(|_| PyValueError::new_err("keep must be C-contiguous"))?;
    let threads = threads_arg(threads)?;
    let s = cxr_survivors::escape_survivors(&bargs, keep, &grid, threads).map_err(host_err)?;
    Ok((
        PyArray1::from_vec(py, s.index),
        PyArray1::from_vec(py, s.e_res),
        PyArray1::from_vec(py, s.a_width),
        PyArray1::from_vec(py, s.weight),
    ))
}

fn vectors3<'a>(name: &str, a: &'a PyReadonlyArray2<'a, f64>) -> PyResult<&'a [[f64; 3]]> {
    if a.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have three columns"
        )));
    }
    Ok(slice2(name, a)?.as_chunks::<3>().0)
}

type ExactMuArrays<'a> = (
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
    PyReadonlyArray1<'a, f64>,
);

/// The complete incoherent block chain, returning only its surviving lines.
/// All inputs are borrowed C-contiguous host arrays while holding the GIL.
#[pyfunction]
#[pyo3(name = "spectrum_host_incoherent_block")]
#[pyo3(signature = (velocity, gradient, gradient_sq, velocity_dot_gradient, denom, gamma, t_l, electron, piece_fraction, fraction, path_start, path_end, g, es, ep, g2, n_dot_g, g_dot_es, g_dot_ep, wm, table_row, energy, delta, couplings, log_mu, exact_mu, params, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn incoherent_block<'py>(
    py: Python<'py>,
    velocity: PyReadonlyArray2<'_, f64>,
    gradient: PyReadonlyArray2<'_, f64>,
    gradient_sq: PyReadonlyArray1<'_, f64>,
    velocity_dot_gradient: PyReadonlyArray1<'_, f64>,
    denom: PyReadonlyArray1<'_, f64>,
    gamma: PyReadonlyArray1<'_, f64>,
    t_l: PyReadonlyArray1<'_, f64>,
    electron: PyReadonlyArray1<'_, bool>,
    piece_fraction: PyReadonlyArray1<'_, f64>,
    fraction: PyReadonlyArray2<'_, f64>,
    path_start: PyReadonlyArray3<'_, f64>,
    path_end: PyReadonlyArray3<'_, f64>,
    g: PyReadonlyArray2<'_, f64>,
    es: PyReadonlyArray2<'_, f64>,
    ep: PyReadonlyArray2<'_, f64>,
    g2: PyReadonlyArray1<'_, f64>,
    n_dot_g: PyReadonlyArray1<'_, f64>,
    g_dot_es: PyReadonlyArray1<'_, f64>,
    g_dot_ep: PyReadonlyArray1<'_, f64>,
    wm: PyReadonlyArray1<'_, f64>,
    table_row: PyReadonlyArray1<'_, i32>,
    energy: PyReadonlyArray1<'_, f64>,
    delta: PyReadonlyArray1<'_, f64>,
    couplings: [PyReadonlyArray2<'_, f64>; 4],
    log_mu: PyReadonlyArray2<'_, f64>,
    exact_mu: Option<(Vec<ExactMuArrays<'_>>, f64, f64)>,
    params: [f64; 7],
    threads: i64,
) -> PyResult<SurvivorArrays<'py>> {
    let n_tab = energy.shape()[0];
    if log_mu.shape()[1] != n_tab
        || couplings.iter().any(|a| a.shape()[1] != n_tab)
        || fraction.shape()[0] != velocity.shape()[0]
    {
        return Err(PyValueError::new_err(
            "incompatible line or fraction table shape",
        ));
    }
    let layers = exact_mu.as_ref().map_or(1, |(tables, ..)| tables.len());
    let path_shape = [fraction.shape()[0], fraction.shape()[1], layers];
    if path_start.shape() != path_shape || path_end.shape() != path_shape {
        return Err(PyValueError::new_err("incompatible escape piece shape"));
    }
    let [chi_re, chi_im, u_re, u_im] = &couplings;
    let couplings = cxr_incoherent::Couplings {
        energy: slice1("energy", &energy)?,
        delta: slice1("delta", &delta)?,
        values: [
            slice2("chi_re", chi_re)?,
            slice2("chi_im", chi_im)?,
            slice2("u_re", u_re)?,
            slice2("u_im", u_im)?,
        ],
    };
    let rows = cxr_incoherent::Segments {
        velocity: vectors3("velocity", &velocity)?,
        gradient: vectors3("gradient", &gradient)?,
        gradient_sq: slice1("gradient_sq", &gradient_sq)?,
        velocity_dot_gradient: slice1("velocity_dot_gradient", &velocity_dot_gradient)?,
        denom: slice1("denom", &denom)?,
        gamma: slice1("gamma", &gamma)?,
        t_l: slice1("t_l", &t_l)?,
        electron: electron
            .as_slice()
            .map_err(|_| PyValueError::new_err("electron must be contiguous"))?,
        piece_fraction: slice1("piece_fraction", &piece_fraction)?,
        fraction: slice2("fraction", &fraction)?,
        path_start: slice3("path_start", &path_start)?,
        path_end: slice3("path_end", &path_end)?,
        pieces: fraction.shape()[1],
    };
    let reflections = cxr_incoherent::Reflections {
        g: vectors3("g", &g)?,
        es: vectors3("es", &es)?,
        ep: vectors3("ep", &ep)?,
        g2: slice1("g2", &g2)?,
        n_dot_g: slice1("n_dot_g", &n_dot_g)?,
        g_dot_es: slice1("g_dot_es", &g_dot_es)?,
        g_dot_ep: slice1("g_dot_ep", &g_dot_ep)?,
        wm: slice1("wm", &wm)?,
        table_row: table_row
            .as_slice()
            .map_err(|_| PyValueError::new_err("table_row must be contiguous"))?,
    };
    let tables;
    let attenuation = if let Some((exact, e_min, e_max)) = &exact_mu {
        tables = exact
            .iter()
            .map(|(knots, value, slope)| {
                Ok(cxr_incoherent::ExactMu {
                    knots: slice1("knots", knots)?,
                    value: slice1("value", value)?,
                    slope: slice1("slope", slope)?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        cxr_incoherent::Attenuation::Layered {
            tables: &tables,
            e_min: *e_min,
            e_max: *e_max,
        }
    } else {
        cxr_incoherent::Attenuation::Slab(slice2("log_mu", &log_mu)?)
    };
    let [hbarc, rtol, lo_keep, hi_keep, compton, alpha_fs, pref_c1] = params;
    let params = cxr_incoherent::Parameters {
        hbarc,
        rtol,
        lo_keep,
        hi_keep,
        compton,
        alpha_fs,
        pref_c1,
    };
    let s = cxr_incoherent::incoherent_block(
        &rows,
        &reflections,
        &couplings,
        &attenuation,
        &params,
        threads_arg(threads)?,
    )
    .map_err(host_err)?;
    Ok((
        PyArray1::from_vec(py, s.index),
        PyArray1::from_vec(py, s.e_res),
        PyArray1::from_vec(py, s.a_width),
        PyArray1::from_vec(py, s.weight),
    ))
}

/// Fill the `(depth, energy)` grids of `diffracted_brem.laue_mode_intensities`.
///
/// `terms` holds the per-energy terms of the s and p polarizations, shape
/// `(2, n_E, 10)` in `laue_modes::TERMS` order. `d2`, and `t2` when given,
/// are `(n_depth, n_E)` float64 arrays; `x`, for the cross term, is the
/// `(n_depth, n_E, 2)` float64 view of a complex128 array. Every element is
/// overwritten. Returns false, with the grids partly written, where an
/// argument of the complex `exp` lies outside its modeled domain, so the
/// caller keeps NumPy. Arrays are borrowed while holding the GIL.
#[pyfunction]
#[pyo3(name = "spectrum_host_laue_modes")]
#[pyo3(signature = (depth, terms, d2, t2 = None, x = None, threads = 1))]
fn laue_mode_grid(
    depth: PyReadonlyArray1<'_, f64>,
    terms: PyReadonlyArray3<'_, f64>,
    mut d2: PyReadwriteArray2<'_, f64>,
    mut t2: Option<PyReadwriteArray2<'_, f64>>,
    mut x: Option<PyReadwriteArray3<'_, f64>>,
    threads: i64,
) -> PyResult<bool> {
    let &[polarizations, n_e, width] = terms.shape() else {
        unreachable!("a 3-D array has three extents");
    };
    if polarizations != 2 || width != laue_modes::TERMS {
        return Err(PyValueError::new_err(format!(
            "terms must have shape (2, n_E, {})",
            laue_modes::TERMS
        )));
    }
    let (rows, _) = slice3("terms", &terms)?.as_chunks::<{ laue_modes::TERMS }>();
    let (s, p) = rows.split_at(n_e);
    let depth = slice1("depth", &depth)?;
    let grid = [depth.len(), n_e];
    let mismatch = |name: &str| PyValueError::new_err(format!("{name} does not match the grid"));
    if d2.shape() != grid {
        return Err(mismatch("d2"));
    }
    if t2.as_ref().is_some_and(|t2| t2.shape() != grid) {
        return Err(mismatch("t2"));
    }
    if x.as_ref()
        .is_some_and(|x| x.shape() != [grid[0], grid[1], 2])
    {
        return Err(mismatch("x"));
    }
    let contiguous = |name: &str| PyValueError::new_err(format!("{name} must be C-contiguous"));
    let d2 = d2.as_slice_mut().map_err(|_| contiguous("d2"))?;
    let t2 = match t2.as_mut() {
        Some(t2) => Some(t2.as_slice_mut().map_err(|_| contiguous("t2"))?),
        None => None,
    };
    let x = match x.as_mut() {
        Some(x) => Some(
            x.as_slice_mut()
                .map_err(|_| contiguous("x"))?
                .as_chunks_mut::<2>()
                .0,
        ),
        None => None,
    };
    let grids = laue_modes::LaueGrids { d2, t2, x };
    Ok(laue_modes::laue_mode_intensities(
        depth,
        [s, p],
        grids,
        threads_arg(threads)?,
    ))
}

/// The `(re, im)` outputs of `spectrum_host_formation_factor`.
type FormationArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// `cxr/_formation.py::formation_factor` before its complex assembly: the
/// real and imaginary parts `(re, im)` on the broadcast grid of `v`, `apb`,
/// `bma` and `q`, with `series_w2` the series switch `FORMATION_SERIES_W2`.
///
/// Each argument is a float or a float64 array of any shape and strides, and
/// they must broadcast together. `threads` (default 1) is the rayon worker
/// count; the result is bit-identical for any value. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_formation_factor")]
#[pyo3(signature = (v, apb, bma, q, series_w2, threads = 1))]
fn formation_factor<'py>(
    py: Python<'py>,
    v: &Bound<'_, PyAny>,
    apb: &Bound<'_, PyAny>,
    bma: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    series_w2: f64,
    threads: i64,
) -> PyResult<FormationArrays<'py>> {
    let host_args = [
        host_arg("v", v)?,
        host_arg("apb", apb)?,
        host_arg("bma", bma)?,
        host_arg("q", q)?,
    ];
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    let (re, im) =
        formation::formation_factor(&bargs, &grid, series_w2, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    Ok((
        PyArray1::from_vec(py, re).reshape(shape.clone())?,
        PyArray1::from_vec(py, im).reshape(shape)?,
    ))
}

/// The `(denom_vac, v_dot_g)` outputs of `spectrum_host_recoil_pair_tail`.
type RecoilTailArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// The tail of `cxr/_block_prologue.py::block_recoil_pair`: `(denom_vac,
/// v_dot_g)` on the broadcast grid, with `denom_vac = denom_row + r_den` and
/// `v_dot_g = (vx gx + vy gy + vz gz) - r_num`.
///
/// Each argument is a float or a float64 array of any shape and strides, and
/// they must broadcast together. `threads` (default 1) is the rayon worker
/// count; the result is bit-identical for any value. C-contiguous array
/// arguments are borrowed and the call holds the GIL (see the module doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_recoil_pair_tail")]
#[pyo3(signature = (vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn recoil_pair_tail<'py>(
    py: Python<'py>,
    vx: &Bound<'_, PyAny>,
    vy: &Bound<'_, PyAny>,
    vz: &Bound<'_, PyAny>,
    gx: &Bound<'_, PyAny>,
    gy: &Bound<'_, PyAny>,
    gz: &Bound<'_, PyAny>,
    r_num: &Bound<'_, PyAny>,
    denom_row: &Bound<'_, PyAny>,
    r_den: &Bound<'_, PyAny>,
    threads: i64,
) -> PyResult<RecoilTailArrays<'py>> {
    const NAMES: [&str; 9] = [
        "vx",
        "vy",
        "vz",
        "gx",
        "gy",
        "gz",
        "r_num",
        "denom_row",
        "r_den",
    ];
    let objs: [&Bound<'_, PyAny>; 9] = [vx, vy, vz, gx, gy, gz, r_num, denom_row, r_den];
    let mut host_args = Vec::with_capacity(9);
    for (name, obj) in NAMES.iter().zip(objs) {
        host_args.push(host_arg(name, obj)?);
    }
    let (grid, bargs) = broadcast_args(&host_args)?;
    let threads = threads_arg(threads)?;
    let (denom_vac, v_dot_g) =
        cxr_block::recoil_pair_tail(&bargs, &grid, threads).map_err(host_err)?;
    let shape = grid.shape().to_vec();
    Ok((
        PyArray1::from_vec(py, denom_vac).reshape(shape.clone())?,
        PyArray1::from_vec(py, v_dot_g).reshape(shape)?,
    ))
}

/// The `(node, lo, hi, mode, mu2, mu3, mu4)` outputs of `spectrum_host_window_plan`.
type WindowPlanArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `cxr/_node_window.py::row_window_plan`: the per-line `(node, lo, hi, mode,
/// mu2, mu3, mu4)` of the `sinc^2` route.
///
/// `e_r` and `a` are C-contiguous 1-D float64 arrays of one length; the
/// scalars are the `NodeTail` fields `E0`, `step`, `x_c`, `n`, `pad`,
/// `length` and `resolved_only`. `threads` (default 1) is the rayon worker
/// count; the result is bit-identical for any value. A cheap elementwise
/// kernel: the inputs are borrowed and the call holds the GIL (see the module
/// doc).
#[pyfunction]
#[pyo3(name = "spectrum_host_window_plan")]
#[pyo3(signature = (e_r, a, e0, step, x_c, n, pad, length, resolved_only, threads = 1))]
#[allow(clippy::too_many_arguments)]
fn window_plan_binding<'py>(
    py: Python<'py>,
    e_r: PyReadonlyArray1<'_, f64>,
    a: PyReadonlyArray1<'_, f64>,
    e0: f64,
    step: f64,
    x_c: f64,
    n: i64,
    pad: i64,
    length: i64,
    resolved_only: bool,
    threads: i64,
) -> PyResult<WindowPlanArrays<'py>> {
    let e_r = slice1("E_r", &e_r)?;
    let a = slice1("a_width", &a)?;
    let threads = threads_arg(threads)?;
    let tail = WindowTail {
        e0,
        step,
        x_c,
        n,
        pad,
        length,
        resolved_only,
    };
    let plan = window_plan::row_window_plan(e_r, a, &tail, threads)
        .ok_or_else(|| PyValueError::new_err("E_r and a_width must have one length"))?;
    Ok((
        plan.node.into_pyarray(py),
        plan.lo.into_pyarray(py),
        plan.hi.into_pyarray(py),
        plan.mode.into_pyarray(py),
        plan.mu2.into_pyarray(py),
        plan.mu3.into_pyarray(py),
        plan.mu4.into_pyarray(py),
    ))
}
