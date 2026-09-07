//! Image-stack combination and rejection kernels, with optional Python bindings.

#[cfg(feature = "python")]
use pyo3::prelude::*;

pub mod kernel;
#[cfg(feature = "python")]
mod pyapi;

#[cfg(feature = "python")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyapi::register(m)
}
