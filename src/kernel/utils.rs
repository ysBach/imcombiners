//! Shared kernel imports.
//!
//! `Float` is re-exported from `reducers` so the image kernels and the generic
//! sigma-clipping implementation use one trait contract. This is a deliberate
//! API boundary: downstream Rust element types must implement
//! [`reducers::Float`] when implementing custom kernel integrations.

pub use reducers::Float;
