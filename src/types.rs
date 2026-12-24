//! Platform-independent resource and format types.

/// Pixel format supported by offscreen textures and readbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// 8-bit unsigned normalized red, green, blue, and alpha.
    Rgba8Unorm,
    /// 8-bit unsigned normalized blue, green, red, and alpha.
    Bgra8Unorm,
}

/// Optional usages for an offscreen texture.
///
/// Shader reads and copies from the texture are always allowed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextureUsage {
    /// Allows using the texture as a render pass color attachment.
    pub render_target: bool,
    /// Allows writing to the texture as a compute storage texture.
    pub storage: bool,
}

/// Description of an offscreen texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDescriptor {
    /// Texture width in pixels. Must be in `1..=Device::MAX_TEXTURE_DIMENSION`.
    pub width: u32,
    /// Texture height in pixels. Must be in `1..=Device::MAX_TEXTURE_DIMENSION`.
    pub height: u32,
    /// Pixel format of the texture.
    pub format: Format,
    /// Permitted usages in addition to reads and copies.
    pub usage: TextureUsage,
}

/// Action performed when beginning a render pass on a color target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp {
    /// Preserve the existing contents of the target.
    Load,
    /// Clear the target to the given RGBA color before drawing.
    Clear([f32; 4]),
}

/// Color blending mode for a render pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blend {
    /// Overwrite the destination pixel with the fragment output.
    Replace,
    /// Standard premultiplied-alpha source-over blending.
    PremultipliedSourceOver,
}
