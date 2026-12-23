//! Platform-independent resource and format types.

/// Pixel format supported by offscreen textures and readbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// 8-bit unsigned normalized red, green, blue, and alpha.
    Rgba8Unorm,
    /// 8-bit unsigned normalized blue, green, red, and alpha.
    Bgra8Unorm,
}
