//! Metal command encoding, passes, and submissions.

use std::cell::RefCell;
use std::rc::Rc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLLoadAction, MTLOrigin, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLSize,
    MTLStoreAction,
};

use crate::metal::resource::{CommandBufferSlot, Readback, Texture, wait_for_command_buffer};
use crate::{Error, LoadOp};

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
            _encoder: &guard.encoder,
        };
        encode(&mut pass)
    }

    /// Copies the entire contents of `texture` into `readback` as tightly packed rows.
    pub fn copy_to_readback(
        &mut self,
        texture: &Texture,
        readback: &Readback,
    ) -> Result<(), Error> {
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
        self.command_buffer.commit();
        *self.submission_slot.borrow_mut() = Some(self.command_buffer.clone());
        Submission {
            command_buffer: self.command_buffer,
        }
    }
}

/// Active render pass encoder.
pub struct RenderPass<'a> {
    _encoder: &'a ProtocolObject<dyn MTLRenderCommandEncoder>,
}

/// Submitted GPU command buffer handle.
#[derive(Debug)]
pub struct Submission {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Submission {
    /// Blocks until the submitted GPU work finishes and returns any execution error.
    pub fn wait(self) -> Result<(), Error> {
        wait_for_command_buffer(&self.command_buffer)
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

struct BlitEncoderGuard {
    encoder: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
}

impl Drop for BlitEncoderGuard {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}
