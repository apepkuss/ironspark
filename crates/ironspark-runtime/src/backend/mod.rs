//! Backend entry points for accelerator-specific runtime code.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "metal")]
pub mod metal;
