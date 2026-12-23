//! Metal backend implementation.

mod device;
mod encoder;
mod pipeline;
mod resource;

pub use device::Device;
pub use encoder::{CommandEncoder, RenderPass, Submission};
pub use pipeline::{RenderPipeline, ShaderModule};
pub use resource::{Buffer, Readback, Texture};
