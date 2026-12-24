//! Metal device and resource creation.

use std::ptr::NonNull;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLoadAction, MTLPixelFormat,
    MTLRenderPassDescriptor, MTLResourceOptions, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};

use crate::metal::encoder::CommandEncoder;
use crate::metal::pipeline::{ComputePipeline, RenderPipeline, ShaderModule};
use crate::metal::resource::{Buffer, Readback, Texture};
use crate::{Blend, Error, Format, TextureDescriptor};

// `MTLCreateSystemDefaultDevice` returns `nil` on macOS unless CoreGraphics is linked.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// Handle to the system Metal GPU device and its command queue.
#[derive(Debug)]
pub struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Device {
    /// Maximum supported texture width or height in pixels.
    pub const MAX_TEXTURE_DIMENSION: u32 = 16_384;

    /// Returns the system default Metal device.
    pub fn system_default() -> Result<Self, Error> {
        autoreleasepool(|_| Self::create_system_default())
    }

    fn create_system_default() -> Result<Self, Error> {
        let device = MTLCreateSystemDefaultDevice().ok_or(Error::NoDevice)?;
        let queue = device
            .newCommandQueue()
            .ok_or(Error::Allocation("command queue"))?;
        Ok(Self { device, queue })
    }

    /// Creates an immutable GPU buffer initialized with `bytes`.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<Buffer, Error> {
        autoreleasepool(|_| self.new_buffer(bytes))
    }

    fn new_buffer(&self, bytes: &[u8]) -> Result<Buffer, Error> {
        if bytes.is_empty() {
            return Err(Error::InvalidSize("buffer must not be empty".into()));
        }
        let len = bytes.len();
        let ptr = NonNull::new(bytes.as_ptr().cast_mut().cast())
            .ok_or(Error::Allocation("buffer pointer"))?;
        // SAFETY: `bytes` is a valid non-empty slice of length `len`, and Metal copies `len`
        // bytes synchronously before `newBufferWithBytes:length:options:` returns.
        let buffer = unsafe {
            self.device.newBufferWithBytes_length_options(
                ptr,
                len,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or(Error::Allocation("buffer"))?;
        Ok(Buffer::new(buffer, len as u64))
    }

    /// Creates an offscreen texture with private GPU storage, cleared to transparent black.
    pub fn texture(&self, descriptor: &TextureDescriptor) -> Result<Texture, Error> {
        autoreleasepool(|_| self.new_texture(descriptor))
    }

    fn new_texture(&self, descriptor: &TextureDescriptor) -> Result<Texture, Error> {
        validate_texture_size(descriptor.width, descriptor.height)?;
        // SAFETY: `validate_texture_size` guarantees width and height are non-zero and within
        // `MAX_TEXTURE_DIMENSION`, and the pixel format is a valid 2D color format.
        let metal_descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                pixel_format(descriptor.format),
                descriptor.width as usize,
                descriptor.height as usize,
                false,
            )
        };
        metal_descriptor.setStorageMode(MTLStorageMode::Private);
        // Every texture is a Metal render target so that it can be cleared; `render_pass` still
        // checks the usage the caller asked for.
        let mut usage = MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget;
        if descriptor.usage.storage {
            usage |= MTLTextureUsage::ShaderWrite;
        }
        metal_descriptor.setUsage(usage);
        let texture = self
            .device
            .newTextureWithDescriptor(&metal_descriptor)
            .ok_or(Error::Allocation("texture"))?;
        self.clear(&texture)?;
        Ok(Texture::new(
            texture,
            descriptor.width,
            descriptor.height,
            descriptor.format,
            descriptor.usage,
        ))
    }

    /// Creates a shared-memory buffer sized for tightly packed readback of `width x height`.
    pub fn readback(&self, width: u32, height: u32, format: Format) -> Result<Readback, Error> {
        autoreleasepool(|_| self.new_readback(width, height, format))
    }

    fn new_readback(&self, width: u32, height: u32, format: Format) -> Result<Readback, Error> {
        validate_texture_size(width, height)?;
        let row_bytes = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| Error::InvalidSize(format!("row size overflows for width {width}")))?;
        let byte_len = usize::try_from(height)
            .ok()
            .and_then(|h| row_bytes.checked_mul(h))
            .ok_or_else(|| {
                Error::InvalidSize(format!("readback size overflows for {width}x{height}"))
            })?;
        let buffer = self
            .device
            .newBufferWithLength_options(byte_len, MTLResourceOptions::StorageModeShared)
            .ok_or(Error::Allocation("readback buffer"))?;
        Ok(Readback::new(
            buffer, width, height, format, row_bytes, byte_len,
        ))
    }

    /// Creates a new command encoder backed by a Metal command buffer.
    pub fn encoder(&self) -> Result<CommandEncoder, Error> {
        autoreleasepool(|_| CommandEncoder::new(&self.queue))
    }

    /// Parses, validates, translates, and compiles a WGSL shader module.
    pub fn shader_module(&self, wgsl: &str) -> Result<ShaderModule, Error> {
        autoreleasepool(|_| ShaderModule::from_wgsl(&self.device, wgsl))
    }

    /// Builds a render pipeline from the named vertex and fragment entry points of `module`.
    pub fn render_pipeline(
        &self,
        module: &ShaderModule,
        vertex: &str,
        fragment: &str,
        target: Format,
        blend: Blend,
    ) -> Result<RenderPipeline, Error> {
        autoreleasepool(|_| {
            RenderPipeline::new(&self.device, module, vertex, fragment, target, blend)
        })
    }

    /// Builds a compute pipeline from the named compute entry point of `module`.
    pub fn compute_pipeline(
        &self,
        module: &ShaderModule,
        entry: &str,
    ) -> Result<ComputePipeline, Error> {
        autoreleasepool(|_| ComputePipeline::new(&self.device, module, entry))
    }

    /// Clears a new texture: Metal leaves private storage undefined, and safe code must not be
    /// able to read it. Work committed later to the same queue runs after this.
    fn clear(&self, texture: &ProtocolObject<dyn MTLTexture>) -> Result<(), Error> {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: Attachment 0 is always a valid index in `colorAttachments`.
        let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(texture));
        attachment.setLoadAction(MTLLoadAction::Clear);
        attachment.setStoreAction(MTLStoreAction::Store);
        attachment.setClearColor(MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 0.0,
        });
        let command_buffer = self
            .queue
            .commandBuffer()
            .ok_or(Error::Allocation("command buffer"))?;
        command_buffer
            .renderCommandEncoderWithDescriptor(&pass)
            .ok_or(Error::Allocation("render command encoder"))?
            .endEncoding();
        command_buffer.commit();
        Ok(())
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }
}

pub(crate) fn validate_texture_size(width: u32, height: u32) -> Result<(), Error> {
    let max = Device::MAX_TEXTURE_DIMENSION;
    if width == 0 || height == 0 || width > max || height > max {
        return Err(Error::InvalidSize(format!(
            "texture dimensions {width}x{height} must be in 1..={max}"
        )));
    }
    Ok(())
}

pub(crate) fn pixel_format(format: Format) -> MTLPixelFormat {
    match format {
        Format::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        Format::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
    }
}
