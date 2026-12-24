#![allow(dead_code)]

use rust_motion_gpu::{
    Blend, CommandEncoder, Device, Error, Format, LoadOp, Texture, TextureDescriptor, TextureUsage,
};

pub const RECTS_WGSL: &str = include_str!("../../shaders/rects.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rect {
    pub rect: [f32; 4],
    pub color: [f32; 4],
    pub params: [f32; 4],
}

pub fn rect(xywh: [f32; 4], color: [f32; 4], radius: f32) -> Rect {
    Rect {
        rect: xywh,
        color,
        params: [radius, 0.0, 0.0, 0.0],
    }
}

/// The system Metal device, or `None` when there is none and `RUST_MOTION_REQUIRE_GPU` is unset.
pub fn device() -> Option<Device> {
    let required =
        std::env::var_os("RUST_MOTION_REQUIRE_GPU").is_some_and(|v| !v.is_empty() && v != "0");
    match Device::system_default() {
        Ok(device) => Some(device),
        Err(Error::NoDevice) if !required => {
            eprintln!("skipped: no Metal device");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

pub fn encode_rects(
    device: &Device,
    encoder: &mut CommandEncoder,
    target: &Texture,
    clear: [f32; 4],
    rects: &[Rect],
    instances: u32,
) {
    let module = device.shader_module(RECTS_WGSL).unwrap();
    let pipeline = device
        .render_pipeline(
            &module,
            "vs_main",
            "fs_main",
            target.format(),
            Blend::PremultipliedSourceOver,
        )
        .unwrap();
    let globals = [target.width() as f32, target.height() as f32, 0.0, 0.0];
    let globals_buf = device
        .buffer_from_bytes(bytemuck::bytes_of(&globals))
        .unwrap();
    let rects_buf = device
        .buffer_from_bytes(bytemuck::cast_slice(rects))
        .unwrap();
    encoder
        .render_pass(target, LoadOp::Clear(clear), |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_buffer(0, &globals_buf);
            pass.set_buffer(1, &rects_buf);
            pass.draw(6, instances)
        })
        .unwrap();
}

pub fn draw_rects(
    device: &Device,
    size: (u32, u32),
    clear: [f32; 4],
    rects: &[Rect],
    instances: u32,
) -> Vec<u8> {
    let (width, height) = size;
    let target = device
        .texture(&TextureDescriptor {
            width,
            height,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: true,
                storage: false,
            },
        })
        .unwrap();
    let readback = device.readback(width, height, Format::Rgba8Unorm).unwrap();
    let mut encoder = device.encoder().unwrap();
    encode_rects(device, &mut encoder, &target, clear, rects, instances);
    encoder.copy_to_readback(&target, &readback).unwrap();
    encoder.submit().wait().unwrap();
    let mut bytes = Vec::new();
    readback.read(&mut bytes).unwrap();
    bytes
}

pub fn pixel(bytes: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let start = ((y * width + x) * 4) as usize;
    bytes[start..start + 4].try_into().unwrap()
}
