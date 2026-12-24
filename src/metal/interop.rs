//! Zero-copy `CVPixelBuffer` import backed by `IOSurface`.

pub use objc2_core_video::CVPixelBuffer;

use objc2::rc::autoreleasepool;
use objc2_core_video::{
    CVPixelBufferGetHeight, CVPixelBufferGetIOSurface, CVPixelBufferGetPixelFormatType,
    CVPixelBufferGetWidth, CVPixelBufferIsPlanar, kCVPixelFormatType_32BGRA,
};
use objc2_metal::{
    MTLDevice, MTLPixelFormat, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage,
};

use crate::metal::device::{Device, validate_texture_size};
use crate::metal::resource::Texture;
use crate::{Error, Format, TextureUsage};

impl Device {
    /// Wraps an `IOSurface`-backed 32BGRA pixel buffer as a render target, without copying.
    ///
    /// The GPU writes are visible after [`Submission::wait`](crate::Submission::wait).
    pub fn texture_from_pixel_buffer(
        &self,
        pixel_buffer: &CVPixelBuffer,
    ) -> Result<Texture, Error> {
        autoreleasepool(|_| self.import_pixel_buffer(pixel_buffer))
    }

    fn import_pixel_buffer(&self, pixel_buffer: &CVPixelBuffer) -> Result<Texture, Error> {
        let format_type = CVPixelBufferGetPixelFormatType(pixel_buffer);
        if format_type != kCVPixelFormatType_32BGRA {
            return Err(Error::PixelBuffer(format!(
                "expected 32BGRA (0x{kCVPixelFormatType_32BGRA:08x}), got 0x{format_type:08x}"
            )));
        }
        if CVPixelBufferIsPlanar(pixel_buffer) {
            return Err(Error::PixelBuffer(
                "planar pixel buffers are not supported".into(),
            ));
        }
        let iosurface = CVPixelBufferGetIOSurface(Some(pixel_buffer)).ok_or_else(|| {
            Error::PixelBuffer("pixel buffer is not backed by an IOSurface".into())
        })?;

        let width_usize = CVPixelBufferGetWidth(pixel_buffer);
        let height_usize = CVPixelBufferGetHeight(pixel_buffer);
        let width = u32::try_from(width_usize).map_err(|_| {
            Error::InvalidSize(format!("pixel buffer width {width_usize} overflows u32"))
        })?;
        let height = u32::try_from(height_usize).map_err(|_| {
            Error::InvalidSize(format!("pixel buffer height {height_usize} overflows u32"))
        })?;
        validate_texture_size(width, height)?;

        // Metal asserts, aborting the process, on a surface it cannot lay a texture over.
        if iosurface.width() != width_usize || iosurface.height() != height_usize {
            return Err(Error::PixelBuffer(format!(
                "IOSurface is {}x{}, pixel buffer is {width}x{height}",
                iosurface.width(),
                iosurface.height()
            )));
        }
        let alignment = self
            .raw()
            .minimumLinearTextureAlignmentForPixelFormat(MTLPixelFormat::BGRA8Unorm);
        let bytes_per_row = iosurface.bytes_per_row();
        if !bytes_per_row.is_multiple_of(alignment) {
            return Err(Error::PixelBuffer(format!(
                "IOSurface row stride of {bytes_per_row} bytes is not a multiple of {alignment}"
            )));
        }

        // SAFETY: `validate_texture_size` guarantees width and height are non-zero and within
        // `MAX_TEXTURE_DIMENSION`, and `BGRA8Unorm` is a valid 2D color format.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::BGRA8Unorm,
                width_usize,
                height_usize,
                false,
            )
        };
        descriptor.setStorageMode(MTLStorageMode::Shared);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);

        let texture = self
            .raw()
            .newTextureWithDescriptor_iosurface_plane(&descriptor, &iosurface, 0)
            .ok_or(Error::Allocation("IOSurface texture"))?;

        Ok(Texture::new(
            texture,
            width,
            height,
            Format::Bgra8Unorm,
            TextureUsage {
                render_target: true,
                storage: false,
            },
        ))
    }
}
