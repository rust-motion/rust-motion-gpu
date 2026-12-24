//! Gate backend implemented on top of `rust-motion-gpu`.

use std::error::Error;
use std::ptr::{NonNull, null_mut};

use objc2_core_foundation::{CFBoolean, CFDictionary, CFRetained, CFString, CFType};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey,
    kCVPixelFormatType_32BGRA, kCVReturnSuccess,
};
use rust_motion_gpu::{
    Blend, Buffer, ComputePipeline, Device, Format, LoadOp, Readback, RenderPipeline, Texture,
    TextureDescriptor, TextureUsage,
};

use crate::scenes::{BLUR_RADIUS, Rect, Scene};

const RECTS_WGSL: &str = include_str!("../../shaders/rects.wgsl");
const BLUR_WGSL: &str = include_str!("../../shaders/blur.wgsl");
const CLEAR: [f32; 4] = [0.05, 0.05, 0.08, 1.0];

pub struct Ours {
    scene: Scene,
    width: u32,
    height: u32,
    device: Device,
    rects_pipeline: RenderPipeline,
    globals_buf: Buffer,
    blur_x: Option<ComputePipeline>,
    blur_y: Option<ComputePipeline>,
    blur_params_buf: Option<Buffer>,
    target: Texture,
    blur_scratch: Option<Texture>,
    blur_output: Option<Texture>,
    readback: Option<Readback>,
    readback_scratch: Vec<u8>,
    pixel_buffer: Option<CFRetained<CVPixelBuffer>>,
}

impl Ours {
    pub fn new(scene: Scene, width: u32, height: u32) -> Result<Self, Box<dyn Error>> {
        let device = Device::system_default()?;
        let rects_module = device.shader_module(RECTS_WGSL)?;
        let format = match scene {
            Scene::Rects | Scene::Blur => Format::Rgba8Unorm,
            Scene::PixelBuffer => Format::Bgra8Unorm,
        };
        let rects_pipeline = device.render_pipeline(
            &rects_module,
            "vs_main",
            "fs_main",
            format,
            Blend::PremultipliedSourceOver,
        )?;
        let globals = [width as f32, height as f32, 0.0, 0.0];
        let globals_buf = device.buffer_from_bytes(bytemuck::bytes_of(&globals))?;

        let (pixel_buffer, target) = match scene {
            Scene::PixelBuffer => {
                let pb = create_bgra_pixel_buffer(width as usize, height as usize)?;
                let tex = device.texture_from_pixel_buffer(&pb)?;
                (Some(pb), tex)
            }
            Scene::Rects | Scene::Blur => {
                let tex = device.texture(&TextureDescriptor {
                    width,
                    height,
                    format: Format::Rgba8Unorm,
                    usage: TextureUsage {
                        render_target: true,
                        storage: false,
                    },
                })?;
                (None, tex)
            }
        };

        let (blur_x, blur_y, blur_params_buf, blur_scratch, blur_output) = if scene == Scene::Blur {
            let blur_module = device.shader_module(BLUR_WGSL)?;
            let bx = device.compute_pipeline(&blur_module, "blur_x")?;
            let by = device.compute_pipeline(&blur_module, "blur_y")?;
            let params = [BLUR_RADIUS, 0, 0, 0];
            let params_buf = device.buffer_from_bytes(bytemuck::bytes_of(&params))?;
            let desc = TextureDescriptor {
                width,
                height,
                format: Format::Rgba8Unorm,
                usage: TextureUsage {
                    render_target: false,
                    storage: true,
                },
            };
            let scratch = device.texture(&desc)?;
            let output = device.texture(&desc)?;
            (
                Some(bx),
                Some(by),
                Some(params_buf),
                Some(scratch),
                Some(output),
            )
        } else {
            (None, None, None, None, None)
        };

        let readback = match scene {
            Scene::Rects | Scene::Blur => {
                Some(device.readback(width, height, Format::Rgba8Unorm)?)
            }
            Scene::PixelBuffer => None,
        };

        Ok(Self {
            scene,
            width,
            height,
            device,
            rects_pipeline,
            globals_buf,
            blur_x,
            blur_y,
            blur_params_buf,
            target,
            blur_scratch,
            blur_output,
            readback,
            readback_scratch: Vec::new(),
            pixel_buffer,
        })
    }

    pub fn render(&mut self, rects: &[Rect]) -> Result<(), Box<dyn Error>> {
        let rects_buf = self.device.buffer_from_bytes(bytemuck::cast_slice(rects))?;
        let instances = u32::try_from(rects.len())?;
        let mut encoder = self.device.encoder()?;
        encoder.render_pass(&self.target, LoadOp::Clear(CLEAR), |pass| {
            pass.set_pipeline(&self.rects_pipeline);
            pass.set_buffer(0, &self.globals_buf);
            pass.set_buffer(1, &rects_buf);
            pass.draw(6, instances)
        })?;

        match self.scene {
            Scene::Rects => {
                let readback = self.readback.as_ref().ok_or("missing readback buffer")?;
                encoder.copy_to_readback(&self.target, readback)?;
                encoder.submit().wait()?;
                readback.read(&mut self.readback_scratch)?;
            }
            Scene::Blur => {
                let blur_x = self.blur_x.as_ref().ok_or("missing blur_x pipeline")?;
                let blur_y = self.blur_y.as_ref().ok_or("missing blur_y pipeline")?;
                let params_buf = self
                    .blur_params_buf
                    .as_ref()
                    .ok_or("missing blur params buffer")?;
                let scratch = self.blur_scratch.as_ref().ok_or("missing blur scratch")?;
                let output = self.blur_output.as_ref().ok_or("missing blur output")?;
                let readback = self.readback.as_ref().ok_or("missing readback buffer")?;
                let gx = self.width.div_ceil(8);
                let gy = self.height.div_ceil(8);
                encoder.compute_pass(|pass| {
                    pass.set_pipeline(blur_x);
                    pass.set_texture(0, &self.target);
                    pass.set_texture(1, scratch);
                    pass.set_buffer(2, params_buf);
                    pass.dispatch(gx, gy, 1)
                })?;
                encoder.compute_pass(|pass| {
                    pass.set_pipeline(blur_y);
                    pass.set_texture(0, scratch);
                    pass.set_texture(1, output);
                    pass.set_buffer(2, params_buf);
                    pass.dispatch(gx, gy, 1)
                })?;
                encoder.copy_to_readback(output, readback)?;
                encoder.submit().wait()?;
                readback.read(&mut self.readback_scratch)?;
            }
            Scene::PixelBuffer => {
                encoder.submit().wait()?;
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Result<Vec<u8>, Box<dyn Error>> {
        match self.scene {
            Scene::Rects | Scene::Blur => {
                let readback = self.readback.as_ref().ok_or("missing readback buffer")?;
                let mut out = Vec::new();
                readback.read(&mut out)?;
                Ok(out)
            }
            Scene::PixelBuffer => {
                let pb = self.pixel_buffer.as_ref().ok_or("missing pixel buffer")?;
                read_bgra_pixel_buffer_as_rgba(pb, self.width as usize, self.height as usize)
            }
        }
    }
}

pub fn create_bgra_pixel_buffer(
    width: usize,
    height: usize,
) -> Result<CFRetained<CVPixelBuffer>, Box<dyn Error>> {
    let empty: CFRetained<CFDictionary<CFString, CFType>> = CFDictionary::empty();
    let keys: [&CFString; 2] = [
        // SAFETY: CoreVideo exposes these keys as immutable global `CFString` constants.
        unsafe { kCVPixelBufferIOSurfacePropertiesKey },
        // SAFETY: CoreVideo exposes these keys as immutable global `CFString` constants.
        unsafe { kCVPixelBufferMetalCompatibilityKey },
    ];
    let values: [&CFType; 2] = [empty.as_ref(), CFBoolean::new(true).as_ref()];
    let attrs = CFDictionary::from_slices(&keys, &values);

    let mut raw: *mut CVPixelBuffer = null_mut();
    // SAFETY: `raw` is a valid out-pointer; on success CoreVideo transfers ownership of one
    // retained `CVPixelBuffer` reference.
    let status = unsafe {
        CVPixelBufferCreate(
            None,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            Some(attrs.as_opaque()),
            NonNull::from(&mut raw),
        )
    };
    if status != kCVReturnSuccess {
        return Err(format!("CVPixelBufferCreate failed with status {status}").into());
    }
    let non_null = NonNull::new(raw).ok_or("CVPixelBufferCreate returned null")?;
    // SAFETY: `CVPixelBufferCreate` succeeded and transferred one retained reference to us.
    Ok(unsafe { CFRetained::from_raw(non_null) })
}

pub fn read_bgra_pixel_buffer_as_rgba(
    buffer: &CVPixelBuffer,
    width: usize,
    height: usize,
) -> Result<Vec<u8>, Box<dyn Error>> {
    // SAFETY: Callers wait for GPU work on `buffer` to finish before locking it read-only.
    let status = unsafe { CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
    if status != kCVReturnSuccess {
        return Err(format!("CVPixelBufferLockBaseAddress failed with status {status}").into());
    }
    let base = CVPixelBufferGetBaseAddress(buffer).cast::<u8>();
    if base.is_null() {
        // SAFETY: Balances the successful lock above.
        unsafe { CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
        return Err("CVPixelBuffer base address is null".into());
    }
    let stride = CVPixelBufferGetBytesPerRow(buffer);
    let mut out = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        // SAFETY: `buffer` is locked read-only and each row has at least `width * 4` bytes.
        let row = unsafe { std::slice::from_raw_parts(base.add(y * stride), width * 4) };
        for px in row.as_chunks::<4>().0 {
            out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
    }
    // SAFETY: Balances the successful lock above.
    let unlock =
        unsafe { CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
    if unlock != kCVReturnSuccess {
        return Err(format!("CVPixelBufferUnlockBaseAddress failed with status {unlock}").into());
    }
    Ok(out)
}
