//! Shared scene definitions and deterministic rectangle generator for the gate harness.

#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

pub const RECT_COUNT: usize = 2_000;
pub const BLUR_RADIUS: u32 = 16;
pub const SEED: u64 = 0x5EED;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scene {
    Rects,
    Blur,
    PixelBuffer,
}

impl Scene {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rects => "rects",
            Self::Blur => "blur",
            Self::PixelBuffer => "pixel-buffer",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "rects" => Ok(Self::Rects),
            "blur" => Ok(Self::Blur),
            "pixel-buffer" => Ok(Self::PixelBuffer),
            other => Err(format!(
                "unknown scene `{other}`; expected rects, blur, or pixel-buffer"
            )),
        }
    }
}

/// Instance layout matching `shaders/rects.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rect {
    pub rect: [f32; 4],
    pub color: [f32; 4],
    pub params: [f32; 4],
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

/// Generates `count` deterministic rounded rectangles scaled to `width x height`.
pub fn rects(count: usize, width: u32, height: u32, seed: u64) -> Vec<Rect> {
    let mut rng = XorShift64::new(seed);
    let scale = width as f32 / 1920.0;
    let w_f = width as f32;
    let h_f = height as f32;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let rw = rng.range(8.0, 200.0) * scale;
        let rh = rng.range(8.0, 200.0) * scale;
        let x = rng.range(0.0, (w_f - rw).max(0.0));
        let y = rng.range(0.0, (h_f - rh).max(0.0));
        let r = rng.next_f32();
        let g = rng.next_f32();
        let b = rng.next_f32();
        let a = rng.range(0.3, 1.0);
        let radius = rng.range(0.0, 32.0) * scale;
        out.push(Rect {
            rect: [x, y, rw, rh],
            color: [r, g, b, a],
            params: [radius, 0.0, 0.0, 0.0],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_is_deterministic_and_seed_sensitive() {
        assert_eq!(rects(10, 1920, 1080, 1), rects(10, 1920, 1080, 1));
        assert_ne!(rects(10, 1920, 1080, 1), rects(10, 1920, 1080, 2));
    }
}
