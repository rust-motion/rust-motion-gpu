//! Metal backend implementation.

mod device;
mod encoder;
mod interop;
mod pipeline;
mod resource;

pub use device::Device;
pub use encoder::{CommandEncoder, ComputePass, RenderPass, Submission};
pub use interop::CVPixelBuffer;
pub use pipeline::{ComputePipeline, RenderPipeline, ShaderModule};
pub use resource::{Buffer, Readback, Texture};
