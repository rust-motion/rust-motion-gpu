//! A narrow GPU layer for the [Rust Motion] renderer.
//!
//! The crate is meant to replace `wgpu` in Rust Motion: Metal first, then Vulkan, with WGSL
//! shaders translated by `naga`. It is not a general-purpose graphics API.
//!
//! [Rust Motion]: https://github.com/rust-motion/rust-motion

mod error;
#[cfg(target_os = "macos")]
mod metal;
mod shader;
mod types;

pub use error::Error;
#[cfg(target_os = "macos")]
pub use metal::{
    Buffer, CVPixelBuffer, CommandEncoder, ComputePass, ComputePipeline, Device, Readback,
    RenderPass, RenderPipeline, ShaderModule, Submission, Texture,
};
pub use types::{Blend, Format, LoadOp, TextureDescriptor, TextureUsage};
