//! Gate baseline backend implemented on `wgpu` 22.

use std::error::Error;
use std::num::NonZeroU32;

use objc2_core_foundation::CFRetained;
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    kCVReturnSuccess,
};

use crate::ours::{create_bgra_pixel_buffer, read_bgra_pixel_buffer_as_rgba};
use crate::scenes::{BLUR_RADIUS, Rect, Scene};

const RECTS_WGSL: &str = include_str!("../../shaders/rects.wgsl");
const BLUR_WGSL: &str = include_str!("../../shaders/blur.wgsl");
const CLEAR: wgpu::Color = wgpu::Color {
    r: 0.05,
    g: 0.05,
    b: 0.08,
    a: 1.0,
};

pub struct Baseline {
    scene: Scene,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    rects_pipeline: wgpu::RenderPipeline,
    rects_bind_group: wgpu::BindGroup,
    rects_buffer: wgpu::Buffer,
    blur_x_pipeline: Option<wgpu::ComputePipeline>,
    blur_y_pipeline: Option<wgpu::ComputePipeline>,
    blur_x_bg: Option<wgpu::BindGroup>,
    blur_y_bg: Option<wgpu::BindGroup>,
    target: wgpu::Texture,
    blur_output: Option<wgpu::Texture>,
    readback_buffer: wgpu::Buffer,
    pixel_buffer: Option<CFRetained<CVPixelBuffer>>,
    frame: Vec<u8>,
}

impl Baseline {
    pub fn new(scene: Scene, width: u32, height: u32) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or("no Metal wgpu adapter available")?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("gate-baseline"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
            },
            None,
        ))?;

        let format = match scene {
            Scene::Rects | Scene::Blur => wgpu::TextureFormat::Rgba8Unorm,
            Scene::PixelBuffer => wgpu::TextureFormat::Bgra8Unorm,
        };

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gate-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let rects_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rects"),
            source: wgpu::ShaderSource::Wgsl(RECTS_WGSL.into()),
        });

        let rects_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rects-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let rects_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rects-layout"),
            bind_group_layouts: &[&rects_bgl],
            push_constant_ranges: &[],
        });

        let rects_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rects-pipeline"),
            layout: Some(&rects_layout),
            vertex: wgpu::VertexState {
                module: &rects_module,
                entry_point: "vs_main",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &rects_module,
                entry_point: "fs_main",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let globals = [width as f32, height as f32, 0.0, 0.0];
        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of_val(&globals) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&globals_buffer, 0, bytemuck::bytes_of(&globals));

        let initial_rect_bytes = (crate::scenes::RECT_COUNT * std::mem::size_of::<Rect>()) as u64;
        let rects_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rects"),
            size: initial_rect_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let rects_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rects-bg"),
            layout: &rects_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: rects_buffer.as_entire_binding(),
                },
            ],
        });

        let (blur_x_pipeline, blur_y_pipeline, blur_x_bg, blur_y_bg, blur_output) =
            if scene == Scene::Blur {
                let blur_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("blur"),
                    source: wgpu::ShaderSource::Wgsl(BLUR_WGSL.into()),
                });
                let storage_desc = wgpu::TextureDescriptor {
                    label: Some("blur-tex"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                };
                let scratch = device.create_texture(&storage_desc);
                let output = device.create_texture(&storage_desc);
                let params = [BLUR_RADIUS, 0, 0, 0];
                let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("blur-params"),
                    size: std::mem::size_of_val(&params) as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&params_buffer, 0, bytemuck::bytes_of(&params));

                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("blur-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("blur-layout"),
                    bind_group_layouts: &[&bgl],
                    push_constant_ranges: &[],
                });
                let bx = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("blur-x"),
                    layout: Some(&layout),
                    module: &blur_module,
                    entry_point: "blur_x",
                    compilation_options: Default::default(),
                    cache: None,
                });
                let by = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("blur-y"),
                    layout: Some(&layout),
                    module: &blur_module,
                    entry_point: "blur_y",
                    compilation_options: Default::default(),
                    cache: None,
                });

                let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
                let scratch_view = scratch.create_view(&wgpu::TextureViewDescriptor::default());
                let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
                let bx_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("blur-x-bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&target_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&scratch_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: params_buffer.as_entire_binding(),
                        },
                    ],
                });
                let by_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("blur-y-bg"),
                    layout: &bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&scratch_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&output_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: params_buffer.as_entire_binding(),
                        },
                    ],
                });
                (Some(bx), Some(by), Some(bx_bg), Some(by_bg), Some(output))
            } else {
                (None, None, None, None, None)
            };

        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let unpadded = width * 4;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gate-readback"),
            size: u64::from(padded_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let pixel_buffer = match scene {
            Scene::PixelBuffer => Some(create_bgra_pixel_buffer(width as usize, height as usize)?),
            Scene::Rects | Scene::Blur => None,
        };

        Ok(Self {
            scene,
            width,
            height,
            padded_bytes_per_row,
            device,
            queue,
            rects_pipeline,
            rects_bind_group,
            rects_buffer,
            blur_x_pipeline,
            blur_y_pipeline,
            blur_x_bg,
            blur_y_bg,
            target,
            blur_output,
            readback_buffer,
            pixel_buffer,
            frame: Vec::new(),
        })
    }

    pub fn render(&mut self, rects: &[Rect]) -> Result<(), Box<dyn Error>> {
        let bytes = bytemuck::cast_slice(rects);
        if bytes.len() as u64 > self.rects_buffer.size() {
            return Err("rect slice exceeds baseline storage buffer".into());
        }
        self.queue.write_buffer(&self.rects_buffer, 0, bytes);
        let instances = u32::try_from(rects.len())?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gate-encoder"),
            });
        let target_view = self
            .target
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gate-render"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(CLEAR),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.rects_pipeline);
            pass.set_bind_group(0, &self.rects_bind_group, &[]);
            pass.draw(0..6, 0..instances);
        }

        let copy_src = if self.scene == Scene::Blur {
            let bx = self.blur_x_pipeline.as_ref().ok_or("missing blur_x")?;
            let by = self.blur_y_pipeline.as_ref().ok_or("missing blur_y")?;
            let bx_bg = self.blur_x_bg.as_ref().ok_or("missing blur_x bg")?;
            let by_bg = self.blur_y_bg.as_ref().ok_or("missing blur_y bg")?;
            let gx = self.width.div_ceil(8);
            let gy = self.height.div_ceil(8);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gate-blur-x"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(bx);
                pass.set_bind_group(0, bx_bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gate-blur-y"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(by);
                pass.set_bind_group(0, by_bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            self.blur_output.as_ref().ok_or("missing blur output")?
        } else {
            &self.target
        };

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: copy_src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &self.readback_buffer,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: NonZeroU32::new(self.padded_bytes_per_row).map(u32::from),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;

        let mapped = slice.get_mapped_range();
        if let Some(pb) = self.pixel_buffer.as_ref() {
            copy_rows_into_pixel_buffer(
                &mapped,
                self.padded_bytes_per_row as usize,
                self.width as usize,
                self.height as usize,
                pb,
            )?;
        } else {
            // Both backends end a frame with tightly packed pixels in a reused `Vec`.
            self.frame.clear();
            for row in mapped.chunks(self.padded_bytes_per_row as usize) {
                self.frame
                    .extend_from_slice(&row[..self.width as usize * 4]);
            }
        }
        drop(mapped);
        self.readback_buffer.unmap();
        Ok(())
    }

    pub fn snapshot(&self) -> Result<Vec<u8>, Box<dyn Error>> {
        if let Some(pb) = self.pixel_buffer.as_ref() {
            return read_bgra_pixel_buffer_as_rgba(pb, self.width as usize, self.height as usize);
        }
        let slice = self.readback_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let mapped = slice.get_mapped_range();
        let row_bytes = (self.width * 4) as usize;
        let stride = self.padded_bytes_per_row as usize;
        let mut out = Vec::with_capacity(row_bytes * self.height as usize);
        for y in 0..self.height as usize {
            let start = y * stride;
            out.extend_from_slice(&mapped[start..start + row_bytes]);
        }
        drop(mapped);
        self.readback_buffer.unmap();
        Ok(out)
    }
}

fn copy_rows_into_pixel_buffer(
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    dst: &CVPixelBuffer,
) -> Result<(), Box<dyn Error>> {
    // SAFETY: Caller has completed GPU rendering and owns exclusive write access to `dst`.
    let status = unsafe { CVPixelBufferLockBaseAddress(dst, CVPixelBufferLockFlags(0)) };
    if status != kCVReturnSuccess {
        return Err(format!("CVPixelBufferLockBaseAddress failed with status {status}").into());
    }
    let base = CVPixelBufferGetBaseAddress(dst).cast::<u8>();
    if base.is_null() {
        // SAFETY: Balances the successful lock above.
        unsafe { CVPixelBufferUnlockBaseAddress(dst, CVPixelBufferLockFlags(0)) };
        return Err("CVPixelBuffer base address is null".into());
    }
    let dst_stride = CVPixelBufferGetBytesPerRow(dst);
    let row_bytes = width * 4;
    for y in 0..height {
        let src_row = &src[y * src_stride..y * src_stride + row_bytes];
        // SAFETY: `dst` is locked read-write and each row has at least `width * 4` bytes.
        let dst_row =
            unsafe { std::slice::from_raw_parts_mut(base.add(y * dst_stride), row_bytes) };
        dst_row.copy_from_slice(src_row);
    }
    // SAFETY: Balances the successful lock above.
    let unlock = unsafe { CVPixelBufferUnlockBaseAddress(dst, CVPixelBufferLockFlags(0)) };
    if unlock != kCVReturnSuccess {
        return Err(format!("CVPixelBufferUnlockBaseAddress failed with status {unlock}").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenes::{SEED, rects};

    #[test]
    fn rendering_copies_the_frame_to_cpu_memory_like_the_other_backend() {
        let mut baseline = Baseline::new(Scene::Rects, 100, 50).unwrap();
        baseline.render(&rects(8, 100, 50, SEED)).unwrap();
        assert_eq!(baseline.frame.len(), 100 * 50 * 4);
        assert_eq!(baseline.frame, baseline.snapshot().unwrap());
    }
}
