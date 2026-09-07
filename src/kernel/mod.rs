//! Pure-Rust kernel layer, using `ndarray`, `rayon`, and `reducers`.
//!
//! This split makes the kernels callable from `cargo test` and from any future
//! Rust consumer, and isolates the optional Python bindings in `crate::pyapi`.

pub mod combine;
pub mod mask;
pub mod reject;
pub mod utils;
