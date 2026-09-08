//! ndarray adapters for reducers mask operations.

use ndarray::{ArrayD, ArrayViewD};

/// Dilate a C-contiguous stack mask over its spatial axes with an exact Euclidean radius.
///
/// Axis 0 is the stack axis and is never grown across. For each input plane,
/// every `true` sample marks all spatial samples whose integer-grid Euclidean
/// distance is `<= grow`.
pub fn grow_mask(mask: &ArrayViewD<bool>, grow: f64) -> Result<ArrayD<bool>, String> {
    let data = mask
        .as_slice()
        .ok_or_else(|| "grow mask must be C-contiguous".to_string())?;
    let grown = reducers::mask::grow_mask(data, mask.shape(), grow)?;
    ArrayD::from_shape_vec(mask.raw_dim(), grown).map_err(|err| err.to_string())
}
