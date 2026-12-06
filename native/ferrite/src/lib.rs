//! Private PyRITE CPU extension. The binding approach comes from Ferrite
//! commit 061da137324ce077e2d108e1075ac501777c3e58 (crates/pyrite-py/src/lib.rs).

use pyo3::prelude::*;
mod line_interp;

/// Return the version of the private interface understood by this extension.
#[pyfunction]
fn abi_version() -> u32 {
    1
}

#[pymodule(gil_used = true)]
fn _pyrite_ferrite(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(abi_version, module)?)?;
    module.add_function(wrap_pyfunction!(line_interp::line_bracket, module)?)?;
    module.add_function(wrap_pyfunction!(line_interp::line_gather, module)?)?;
    Ok(())
}
