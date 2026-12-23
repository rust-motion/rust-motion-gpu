//! Metal command encoding, passes, and submissions.

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLLoadAction, MTLOrigin, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLSize, MTLStoreAction,
};

use crate::metal::pipeline::{ComputePipeline, RenderPipeline};
use crate::metal::resource::{
    Buffer, CommandBufferSlot, Readback, Texture, wait_for_command_buffer,
};
use crate::shader::{Binding, BindingKind, SIZES_BUFFER_SLOT};
use crate::{Error, Format, LoadOp, TextureUsage};

const USER_BINDING_COUNT: usize = 30;

/// Records render passes and readback copies into a single Metal command buffer.
#[derive(Debug)]
pub struct CommandEncoder {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    submission_slot: CommandBufferSlot,
}

impl CommandEncoder {
    pub(crate) fn new(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<Self, Error> {
        let command_buffer = queue
            .commandBuffer()
            .ok_or(Error::Allocation("command buffer"))?;
        Ok(Self {
            command_buffer,
            submission_slot: Rc::new(RefCell::new(None)),
        })
    }

    /// Encodes a render pass targeting `target`.
    pub fn render_pass<F>(&mut self, target: &Texture, load: LoadOp, encode: F) -> Result<(), Error>
    where
        F: FnOnce(&mut RenderPass<'_>) -> Result<(), Error>,
    {
        autoreleasepool(|_| self.record_render_pass(target, load, encode))
    }

    fn record_render_pass<F>(
        &mut self,
        target: &Texture,
        load: LoadOp,
        encode: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut RenderPass<'_>) -> Result<(), Error>,
    {
        if !target.usage().render_target {
            return Err(Error::Binding(
                "render pass target texture was not created with render_target usage".into(),
            ));
        }
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: Attachment 0 is always a valid index in `colorAttachments`.
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(target.raw()));
        attachment.setStoreAction(MTLStoreAction::Store);
        match load {
            LoadOp::Load => attachment.setLoadAction(MTLLoadAction::Load),
            LoadOp::Clear([r, g, b, a]) => {
                attachment.setLoadAction(MTLLoadAction::Clear);
                attachment.setClearColor(MTLClearColor {
                    red: f64::from(r),
                    green: f64::from(g),
                    blue: f64::from(b),
                    alpha: f64::from(a),
                });
            }
        }

        let encoder = self
            .command_buffer
            .renderCommandEncoderWithDescriptor(&descriptor)
            .ok_or(Error::Allocation("render command encoder"))?;
        let guard = RenderEncoderGuard { encoder };
        let mut pass = RenderPass {
            encoder: &guard.encoder,
            target_format: target.format(),
            pipeline: None,
            pipeline_dirty: false,
            buffer_sizes: [None; USER_BINDING_COUNT],
        };
        encode(&mut pass)
    }

    /// Encodes a compute pass.
    pub fn compute_pass<F>(&mut self, encode: F) -> Result<(), Error>
    where
        F: FnOnce(&mut ComputePass<'_>) -> Result<(), Error>,
    {
        autoreleasepool(|_| self.record_compute_pass(encode))
    }

    fn record_compute_pass<F>(&mut self, encode: F) -> Result<(), Error>
    where
        F: FnOnce(&mut ComputePass<'_>) -> Result<(), Error>,
    {
        let encoder = self
            .command_buffer
            .computeCommandEncoder()
            .ok_or(Error::Allocation("compute command encoder"))?;
        let guard = ComputeEncoderGuard { encoder };
        let mut pass = ComputePass {
            encoder: &guard.encoder,
            pipeline: None,
            pipeline_dirty: false,
            buffer_sizes: [None; USER_BINDING_COUNT],
            textures: [None; USER_BINDING_COUNT],
        };
        encode(&mut pass)
    }

    /// Copies the entire contents of `texture` into `readback` as tightly packed rows.
    pub fn copy_to_readback(
        &mut self,
        texture: &Texture,
        readback: &Readback,
    ) -> Result<(), Error> {
        autoreleasepool(|_| self.record_copy(texture, readback))
    }

    fn record_copy(&mut self, texture: &Texture, readback: &Readback) -> Result<(), Error> {
        if texture.width() != readback.width() || texture.height() != readback.height() {
            return Err(Error::Binding(format!(
                "readback dimensions {}x{} do not match texture dimensions {}x{}",
                readback.width(),
                readback.height(),
                texture.width(),
                texture.height()
            )));
        }
        if texture.format() != readback.format() {
            return Err(Error::Binding(format!(
                "readback format {:?} does not match texture format {:?}",
                readback.format(),
                texture.format()
            )));
        }

        let blit = self
            .command_buffer
            .blitCommandEncoder()
            .ok_or(Error::Allocation("blit command encoder"))?;
        let guard = BlitEncoderGuard { encoder: blit };
        // SAFETY: `texture` and `readback` have matching dimensions and 4-byte pixel formats,
        // `readback.buffer()` has capacity `byte_len == row_bytes * height`, and `origin`/`size`
        // stay strictly within mip level 0 and slice 0.
        unsafe {
            guard
                .encoder
                .copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    texture.raw(),
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize {
                        width: texture.width() as usize,
                        height: texture.height() as usize,
                        depth: 1,
                    },
                    readback.buffer(),
                    0,
                    readback.row_bytes(),
                    readback.byte_len(),
                );
        }
        drop(guard);
        readback.record_copy(Rc::clone(&self.submission_slot));
        Ok(())
    }

    /// Commits the recorded work to the GPU queue.
    pub fn submit(self) -> Submission {
        autoreleasepool(|_| self.command_buffer.commit());
        *self.submission_slot.borrow_mut() = Some(self.command_buffer.clone());
        Submission {
            command_buffer: self.command_buffer,
        }
    }
}

/// Active render pass encoder.
pub struct RenderPass<'a> {
    encoder: &'a ProtocolObject<dyn MTLRenderCommandEncoder>,
    target_format: Format,
    pipeline: Option<RenderPipeline>,
    pipeline_dirty: bool,
    buffer_sizes: [Option<u64>; USER_BINDING_COUNT],
}

impl RenderPass<'_> {
    /// Binds the render pipeline used by subsequent draws.
    ///
    /// The state is applied to Metal lazily in [`Self::draw`] after validating target-format
    /// compatibility so a mismatched pipeline cannot trigger a Metal validation assertion.
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.pipeline = Some(pipeline.clone());
        self.pipeline_dirty = true;
    }

    /// Binds a buffer at `slot` for both the vertex and fragment stages.
    pub fn set_buffer(&mut self, slot: u32, buffer: &Buffer) {
        let Ok(index) = usize::try_from(slot) else {
            return;
        };
        if index >= USER_BINDING_COUNT {
            return;
        }
        // SAFETY: `index` is strictly less than 30 (leaving slot 30 reserved for buffer sizes),
        // `offset` is 0, and Metal retains the bound buffer for the command buffer's lifetime.
        unsafe {
            self.encoder
                .setVertexBuffer_offset_atIndex(Some(buffer.raw()), 0, index);
            self.encoder
                .setFragmentBuffer_offset_atIndex(Some(buffer.raw()), 0, index);
        }
        self.buffer_sizes[index] = Some(buffer.len());
    }

    /// Checks pipeline compatibility and resource bindings, then records an instanced draw.
    pub fn draw(&mut self, vertices: u32, instances: u32) -> Result<(), Error> {
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| Error::Pipeline("no render pipeline is bound".into()))?;
        let meta = pipeline.meta();
        if meta.target != self.target_format {
            return Err(Error::Pipeline(format!(
                "pipeline target format {:?} does not match render pass target format {:?}",
                meta.target, self.target_format
            )));
        }
        check_buffer_bindings(&meta.bindings, &self.buffer_sizes)?;
        if vertices == 0 || instances == 0 {
            return Ok(());
        }

        if self.pipeline_dirty {
            self.encoder.setRenderPipelineState(pipeline.raw());
            self.pipeline_dirty = false;
        }

        if !meta.sized_bindings.is_empty() {
            let sizes = collect_buffer_sizes(&meta.sized_bindings, &self.buffer_sizes)?;
            let byte_len = std::mem::size_of_val(sizes.as_slice());
            let ptr = NonNull::new(sizes.as_ptr().cast_mut().cast::<c_void>())
                .ok_or(Error::Allocation("buffer sizes pointer"))?;
            // SAFETY: `sizes` is a non-empty Vec<u32> of at most 30 elements (<= 120 bytes, well
            // under Metal's 4096-byte `setBytes` limit), and Metal copies it synchronously.
            unsafe {
                self.encoder.setVertexBytes_length_atIndex(
                    ptr,
                    byte_len,
                    usize::from(SIZES_BUFFER_SLOT),
                );
                self.encoder.setFragmentBytes_length_atIndex(
                    ptr,
                    byte_len,
                    usize::from(SIZES_BUFFER_SLOT),
                );
            }
        }

        // SAFETY: Pipeline, target format, all required bindings, and the runtime-array sizes
        // buffer have been validated and bound; `vertices` and `instances` are both non-zero.
        unsafe {
            self.encoder
                .drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::Triangle,
                    0,
                    vertices as usize,
                    instances as usize,
                );
        }
        Ok(())
    }
}

pub(crate) fn check_buffer_bindings(
    bindings: &[Binding],
    buffer_sizes: &[Option<u64>; USER_BINDING_COUNT],
) -> Result<(), Error> {
    for binding in bindings {
        let slot = usize::try_from(binding.slot)
            .ok()
            .filter(|&i| i < USER_BINDING_COUNT)
            .ok_or_else(|| Error::Binding(format!("slot {} is out of range", binding.slot)))?;
        match binding.kind {
            BindingKind::Buffer { min_size } => {
                let bound = buffer_sizes[slot].ok_or_else(|| {
                    Error::Binding(format!("missing buffer at slot {}", binding.slot))
                })?;
                if bound < min_size {
                    return Err(Error::Binding(format!(
                        "buffer at slot {} is {bound} bytes, shader requires at least {min_size}",
                        binding.slot
                    )));
                }
            }
            BindingKind::Texture | BindingKind::StorageTexture { .. } => {
                return Err(Error::Binding(format!(
                    "texture binding at slot {} is not supported in render passes",
                    binding.slot
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn collect_buffer_sizes(
    sized_bindings: &[u32],
    buffer_sizes: &[Option<u64>; USER_BINDING_COUNT],
) -> Result<Vec<u32>, Error> {
    let mut out = Vec::with_capacity(sized_bindings.len());
    for &slot in sized_bindings {
        let len = usize::try_from(slot)
            .ok()
            .filter(|&i| i < USER_BINDING_COUNT)
            .and_then(|i| buffer_sizes[i])
            .unwrap_or(0);
        let len_u32 = u32::try_from(len).map_err(|_| {
            Error::Binding(format!(
                "buffer at slot {slot} is {len} bytes, exceeding u32::MAX"
            ))
        })?;
        out.push(len_u32);
    }
    Ok(out)
}

/// Active compute pass encoder.
pub struct ComputePass<'a> {
    encoder: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: Option<ComputePipeline>,
    pipeline_dirty: bool,
    buffer_sizes: [Option<u64>; USER_BINDING_COUNT],
    textures: [Option<(Format, TextureUsage)>; USER_BINDING_COUNT],
}

impl ComputePass<'_> {
    /// Binds the compute pipeline used by subsequent dispatches.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.pipeline = Some(pipeline.clone());
        self.pipeline_dirty = true;
    }

    /// Binds a buffer at `slot`.
    pub fn set_buffer(&mut self, slot: u32, buffer: &Buffer) {
        let Ok(index) = usize::try_from(slot) else {
            return;
        };
        if index >= USER_BINDING_COUNT {
            return;
        }
        // SAFETY: `index` is strictly less than 30 (leaving slot 30 reserved for buffer sizes),
        // `offset` is 0, and Metal retains the bound buffer for the command buffer's lifetime.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(buffer.raw()), 0, index);
        }
        self.buffer_sizes[index] = Some(buffer.len());
    }

    /// Binds a texture at `slot`.
    pub fn set_texture(&mut self, slot: u32, texture: &Texture) {
        let Ok(index) = usize::try_from(slot) else {
            return;
        };
        if index >= USER_BINDING_COUNT {
            return;
        }
        // SAFETY: `index` is strictly less than 30, and Metal retains the bound texture for the
        // command buffer's lifetime.
        unsafe {
            self.encoder.setTexture_atIndex(Some(texture.raw()), index);
        }
        self.textures[index] = Some((texture.format(), texture.usage()));
    }

    /// Checks resource bindings, then dispatches `(x, y, z)` workgroups.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), Error> {
        let pipeline = self
            .pipeline
            .as_ref()
            .ok_or_else(|| Error::Pipeline("no compute pipeline is bound".into()))?;
        let meta = pipeline.meta();
        check_compute_bindings(&meta.bindings, &self.buffer_sizes, &self.textures)?;
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }

        if self.pipeline_dirty {
            self.encoder.setComputePipelineState(pipeline.raw());
            for (index, &length) in meta.workgroup_memory.iter().enumerate() {
                // SAFETY: `index` counts the pipeline's `threadgroup` arguments, and each
                // `length` is a multiple of 16 whose total `ComputePipeline::new` checked
                // against the device limit.
                unsafe {
                    self.encoder
                        .setThreadgroupMemoryLength_atIndex(length as usize, index);
                }
            }
            self.pipeline_dirty = false;
        }

        if !meta.sized_bindings.is_empty() {
            let sizes = collect_buffer_sizes(&meta.sized_bindings, &self.buffer_sizes)?;
            let byte_len = std::mem::size_of_val(sizes.as_slice());
            let ptr = NonNull::new(sizes.as_ptr().cast_mut().cast::<c_void>())
                .ok_or(Error::Allocation("buffer sizes pointer"))?;
            // SAFETY: `sizes` is a non-empty Vec<u32> of at most 30 elements (<= 120 bytes, well
            // under Metal's 4096-byte `setBytes` limit), and Metal copies it synchronously.
            unsafe {
                self.encoder
                    .setBytes_length_atIndex(ptr, byte_len, usize::from(SIZES_BUFFER_SLOT));
            }
        }

        let [wx, wy, wz] = meta.workgroup_size;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: x as usize,
                height: y as usize,
                depth: z as usize,
            },
            MTLSize {
                width: wx as usize,
                height: wy as usize,
                depth: wz as usize,
            },
        );
        Ok(())
    }
}

pub(crate) fn check_compute_bindings(
    bindings: &[Binding],
    buffer_sizes: &[Option<u64>; USER_BINDING_COUNT],
    textures: &[Option<(Format, TextureUsage)>; USER_BINDING_COUNT],
) -> Result<(), Error> {
    for binding in bindings {
        let slot = usize::try_from(binding.slot)
            .ok()
            .filter(|&i| i < USER_BINDING_COUNT)
            .ok_or_else(|| Error::Binding(format!("slot {} is out of range", binding.slot)))?;
        match binding.kind {
            BindingKind::Buffer { min_size } => {
                let bound = buffer_sizes[slot].ok_or_else(|| {
                    Error::Binding(format!("missing buffer at slot {}", binding.slot))
                })?;
                if bound < min_size {
                    return Err(Error::Binding(format!(
                        "buffer at slot {} is {bound} bytes, shader requires at least {min_size}",
                        binding.slot
                    )));
                }
            }
            BindingKind::Texture => {
                if textures[slot].is_none() {
                    return Err(Error::Binding(format!(
                        "missing texture at slot {}",
                        binding.slot
                    )));
                }
            }
            BindingKind::StorageTexture { format } => {
                let (bound_format, usage) = textures[slot].ok_or_else(|| {
                    Error::Binding(format!("missing storage texture at slot {}", binding.slot))
                })?;
                if !usage.storage {
                    return Err(Error::Binding(format!(
                        "texture at slot {} was not created with storage usage",
                        binding.slot
                    )));
                }
                if bound_format != format {
                    return Err(Error::Binding(format!(
                        "storage texture at slot {} has format {bound_format:?}, shader requires {format:?}",
                        binding.slot
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Submitted GPU command buffer handle.
#[derive(Debug)]
pub struct Submission {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Submission {
    /// Blocks until the submitted GPU work finishes and returns any execution error.
    pub fn wait(self) -> Result<(), Error> {
        autoreleasepool(|_| wait_for_command_buffer(&self.command_buffer))
    }
}

struct RenderEncoderGuard {
    encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>,
}

impl Drop for RenderEncoderGuard {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}

struct ComputeEncoderGuard {
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl Drop for ComputeEncoderGuard {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}

struct BlitEncoderGuard {
    encoder: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
}

impl Drop for BlitEncoderGuard {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}
