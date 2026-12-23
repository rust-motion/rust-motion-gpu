//! Metal backend implementation.

mod device;
mod encoder;
mod resource;

pub use device::Device;
pub use encoder::{CommandEncoder, RenderPass, Submission};
pub use resource::{Buffer, Readback, Texture};
