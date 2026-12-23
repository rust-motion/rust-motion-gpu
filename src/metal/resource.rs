//! Metal buffers, textures, and CPU readback buffers.

use std::cell::RefCell;
use std::rc::Rc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLTexture};

use crate::{Error, Format, TextureUsage};

pub(crate) type CommandBufferSlot =
    Rc<RefCell<Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>>;

/// Immutable GPU buffer containing bytes uploaded at creation time.
#[derive(Debug)]
pub struct Buffer {
    #[allow(dead_code)] // used by Task 3/4
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: u64,
}

impl Buffer {
    pub(crate) fn new(raw: Retained<ProtocolObject<dyn MTLBuffer>>, len: u64) -> Self {
        Self { raw, len }
    }

    /// Size of the buffer in bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Returns `true` if the buffer has zero length.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[allow(dead_code)] // used by Task 3/4
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

/// 2D GPU texture.
#[derive(Debug)]
pub struct Texture {
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    width: u32,
    height: u32,
    format: Format,
    usage: TextureUsage,
}

impl Texture {
    pub(crate) fn new(
        raw: Retained<ProtocolObject<dyn MTLTexture>>,
        width: u32,
        height: u32,
        format: Format,
        usage: TextureUsage,
    ) -> Self {
        Self {
            raw,
            width,
            height,
            format,
            usage,
        }
    }

    /// Texture width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Texture height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Texture pixel format.
    pub fn format(&self) -> Format {
        self.format
    }

    pub(crate) fn usage(&self) -> TextureUsage {
        self.usage
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.raw
    }
}

#[derive(Debug, Default)]
struct ReadbackState {
    has_completed: bool,
    pending: Vec<CommandBufferSlot>,
}

/// Shared-memory buffer receiving tightly packed texels copied from a [`Texture`].
#[derive(Debug)]
pub struct Readback {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    width: u32,
    height: u32,
    format: Format,
    row_bytes: usize,
    byte_len: usize,
    state: RefCell<ReadbackState>,
}

impl Readback {
    pub(crate) fn new(
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        width: u32,
        height: u32,
        format: Format,
        row_bytes: usize,
        byte_len: usize,
    ) -> Self {
        Self {
            buffer,
            width,
            height,
            format,
            row_bytes,
            byte_len,
            state: RefCell::new(ReadbackState::default()),
        }
    }

    /// Waits for all submitted copies into this readback and copies tightly packed rows into `out`.
    pub fn read(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        if !state.has_completed && state.pending.is_empty() {
            return Err(Error::Execution(
                "no copy has been recorded into this readback".into(),
            ));
        }
        if state.pending.iter().any(|slot| slot.borrow().is_none()) {
            return Err(Error::Execution(
                "a copy into this readback has not been submitted".into(),
            ));
        }
        for slot in state.pending.drain(..) {
            let cmd_buf = slot
                .borrow()
                .clone()
                .ok_or_else(|| Error::Execution("readback copy was not submitted".into()))?;
            wait_for_command_buffer(&cmd_buf)?;
        }
        state.has_completed = true;
        drop(state);

        let ptr = self.buffer.contents().as_ptr().cast::<u8>();
        // SAFETY: `self.buffer` is a shared-memory Metal buffer of at least `self.byte_len` bytes,
        // and all submitted GPU copies into it have completed before this slice is created.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, self.byte_len) };
        out.clear();
        out.extend_from_slice(bytes);
        Ok(())
    }

    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    pub(crate) fn height(&self) -> u32 {
        self.height
    }

    pub(crate) fn format(&self) -> Format {
        self.format
    }

    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub(crate) fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub(crate) fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    pub(crate) fn record_copy(&self, slot: CommandBufferSlot) {
        self.state.borrow_mut().pending.push(slot);
    }
}

pub(crate) fn wait_for_command_buffer(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
) -> Result<(), Error> {
    command_buffer.waitUntilCompleted();
    let status = command_buffer.status();
    if status == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let detail = command_buffer
        .error()
        .map(|error| error.localizedDescription().to_string())
        .unwrap_or_else(|| format!("command buffer status {status:?}"));
    Err(Error::Execution(detail))
}
