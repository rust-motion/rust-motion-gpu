//! Errors returned by this crate.

use thiserror::Error;

/// Error returned by GPU operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// No supported Metal device was found on this system.
    #[error("no Metal device is available")]
    NoDevice,
    /// A requested buffer, texture, or readback size is invalid.
    #[error("invalid size: {0}")]
    InvalidSize(String),
    /// WGSL parsing, validation, translation, or MSL compilation failed.
    #[error("shader: {0}")]
    Shader(String),
    /// Pipeline creation or pipeline compatibility validation failed.
    #[error("pipeline: {0}")]
    Pipeline(String),
    /// Resource binding or pass target validation failed.
    #[error("binding: {0}")]
    Binding(String),
    /// Creating a Metal object failed.
    #[error("could not create {0}")]
    Allocation(&'static str),
    /// Submitting, waiting on, or reading back GPU work failed.
    #[error("GPU execution failed: {0}")]
    Execution(String),
    /// The supplied pixel buffer cannot be wrapped as a Metal render target.
    #[error("unsupported pixel buffer: {0}")]
    PixelBuffer(String),
}
