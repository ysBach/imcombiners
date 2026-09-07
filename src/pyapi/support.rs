//! Shared helpers for the PyO3 layer (dtype dispatch + tuple builders).

use ndarray::Array1;
use numpy::{Element, IntoPyArray};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::kernel::reject::{RejectOutput, RejectOutput1d};
use crate::kernel::utils::Float;

/// Pack a `RejectOutput<T>` into the standard 6-tuple
/// `(mask_rej, std, low, upp, nit, output_flags)`.
pub(crate) fn reject_to_tuple<T: Float + Element>(
    py: Python<'_>,
    out: RejectOutput<T>,
) -> Bound<'_, PyTuple> {
    let mask = out.mask.into_pyarray(py).into_any();
    let low = out.low.into_pyarray(py).into_any();
    let upp = out.upp.into_pyarray(py).into_any();
    let nit = out.nit.into_pyarray(py).into_any();
    let output_flags = out.output_flags.into_pyarray(py).into_any();
    let std = out.std.into_pyarray(py).into_any();
    PyTuple::new(py, [mask, std, low, upp, nit, output_flags]).unwrap()
}

/// Pack a 1-D rejection output into the same 6-tuple convention.
///
/// Diagnostic scalars are length-1 arrays so Python can use the same scalar
/// unwrapping path without allocating stack-shaped `(1, 1)` diagnostics.
pub(crate) fn reject_1d_to_tuple<T: Float + Element>(
    py: Python<'_>,
    out: RejectOutput1d<T>,
) -> Bound<'_, PyTuple> {
    let mask = Array1::from_vec(out.mask).into_pyarray(py).into_any();
    let low = Array1::from_vec(vec![out.low]).into_pyarray(py).into_any();
    let upp = Array1::from_vec(vec![out.upp]).into_pyarray(py).into_any();
    let nit = Array1::from_vec(vec![out.nit]).into_pyarray(py).into_any();
    let output_flags = Array1::from_vec(vec![out.output_flags])
        .into_pyarray(py)
        .into_any();
    let std = Array1::from_vec(vec![out.std]).into_pyarray(py).into_any();
    PyTuple::new(py, [mask, std, low, upp, nit, output_flags]).unwrap()
}
