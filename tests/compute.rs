//! Integration tests for Metal compute pipelines and separable Gaussian blur.

#![cfg(target_os = "macos")]

mod common;

use common::{encode_rects, pixel, rect};
use rust_motion_gpu::*;

const BLUR_WGSL: &str = include_str!("../shaders/blur.wgsl");

const CLAMP_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = values[id.x + 1000u];
    textureStore(dst, vec2<u32>(0u), vec4<f32>(v, v, v, 1.0));
}
"#;

fn run_blur(device: &Device, source: &Texture, radius: u32) -> Vec<u8> {
    let width = source.width();
    let height = source.height();
    let storage_desc = TextureDescriptor {
        width,
        height,
        format: Format::Rgba8Unorm,
        usage: TextureUsage {
            render_target: false,
            storage: true,
        },
    };
    let scratch = device.texture(&storage_desc).unwrap();
    let output = device.texture(&storage_desc).unwrap();
    let readback = device.readback(width, height, Format::Rgba8Unorm).unwrap();

    let module = device.shader_module(BLUR_WGSL).unwrap();
    let blur_x = device.compute_pipeline(&module, "blur_x").unwrap();
    let blur_y = device.compute_pipeline(&module, "blur_y").unwrap();
    let params = [radius, 0, 0, 0];
    let params_buf = device
        .buffer_from_bytes(bytemuck::bytes_of(&params))
        .unwrap();

    let gx = width.div_ceil(8);
    let gy = height.div_ceil(8);
    let mut encoder = device.encoder().unwrap();
    encoder
        .compute_pass(|pass| {
            pass.set_pipeline(&blur_x);
            pass.set_texture(0, source);
            pass.set_texture(1, &scratch);
            pass.set_buffer(2, &params_buf);
            pass.dispatch(gx, gy, 1)
        })
        .unwrap();
    encoder
        .compute_pass(|pass| {
            pass.set_pipeline(&blur_y);
            pass.set_texture(0, &scratch);
            pass.set_texture(1, &output);
            pass.set_buffer(2, &params_buf);
            pass.dispatch(gx, gy, 1)
        })
        .unwrap();
    encoder.copy_to_readback(&output, &readback).unwrap();
    encoder.submit().wait().unwrap();

    let mut bytes = Vec::new();
    readback.read(&mut bytes).unwrap();
    bytes
}

#[test]
fn blur_leaves_a_uniform_image_unchanged() {
    let Some(device) = common::device() else {
        return;
    };
    let source = device
        .texture(&TextureDescriptor {
            width: 9,
            height: 9,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: true,
                storage: false,
            },
        })
        .unwrap();
    let mut encoder = device.encoder().unwrap();
    encoder
        .render_pass(&source, LoadOp::Clear([0.2, 0.4, 0.6, 1.0]), |_| Ok(()))
        .unwrap();
    encoder.submit().wait().unwrap();

    assert_eq!(
        run_blur(&device, &source, 4),
        [51, 102, 153, 255].repeat(81)
    );
}

#[test]
fn blur_spreads_an_impulse_symmetrically() {
    let Some(device) = common::device() else {
        return;
    };
    let source = device
        .texture(&TextureDescriptor {
            width: 17,
            height: 17,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: true,
                storage: false,
            },
        })
        .unwrap();
    let mut encoder = device.encoder().unwrap();
    let white = rect([8.0, 8.0, 1.0, 1.0], [1.0; 4], 0.0);
    encode_rects(
        &device,
        &mut encoder,
        &source,
        [0.0, 0.0, 0.0, 1.0],
        &[white],
        1,
    );
    encoder.submit().wait().unwrap();

    let out = run_blur(&device, &source, 3);
    let at = |x, y| pixel(&out, 17, x, y);
    for k in 1..=3 {
        assert_eq!(at(8 - k, 8), at(8 + k, 8));
        assert_eq!(at(8, 8 - k), at(8, 8 + k));
    }
    assert!(at(8, 8)[0] >= at(9, 8)[0] && at(9, 8)[0] > 0);
    assert_eq!(at(12, 8), [0, 0, 0, 255]);
}

#[test]
fn out_of_bounds_indices_are_clamped_to_the_last_element() {
    let Some(device) = common::device() else {
        return;
    };
    let module = device.shader_module(CLAMP_WGSL).unwrap();
    let pipeline = device.compute_pipeline(&module, "main").unwrap();
    let values = device
        .buffer_from_bytes(bytemuck::cast_slice(&[0.2_f32, 0.4, 0.6, 0.8]))
        .unwrap();
    let dst = device
        .texture(&TextureDescriptor {
            width: 1,
            height: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: false,
                storage: true,
            },
        })
        .unwrap();
    let readback = device.readback(1, 1, Format::Rgba8Unorm).unwrap();

    let mut encoder = device.encoder().unwrap();
    encoder
        .compute_pass(|pass| {
            pass.set_pipeline(&pipeline);
            pass.set_buffer(0, &values);
            pass.set_texture(1, &dst);
            pass.dispatch(1, 1, 1)
        })
        .unwrap();
    encoder.copy_to_readback(&dst, &readback).unwrap();
    encoder.submit().wait().unwrap();

    let mut out = Vec::new();
    readback.read(&mut out).unwrap();
    assert_eq!(out, [204, 204, 204, 255]);
}

#[test]
fn dispatches_are_checked_against_the_shader() {
    let Some(device) = common::device() else {
        return;
    };
    let module = device.shader_module(CLAMP_WGSL).unwrap();
    let pipeline = device.compute_pipeline(&module, "main").unwrap();
    let too_small = device.buffer_from_bytes(&[0; 2]).unwrap();
    let valid = device
        .buffer_from_bytes(bytemuck::cast_slice(&[0.5_f32]))
        .unwrap();
    let no_storage = device
        .texture(&TextureDescriptor {
            width: 1,
            height: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: true,
                storage: false,
            },
        })
        .unwrap();
    let bgra_storage = device
        .texture(&TextureDescriptor {
            width: 1,
            height: 1,
            format: Format::Bgra8Unorm,
            usage: TextureUsage {
                render_target: false,
                storage: true,
            },
        })
        .unwrap();

    let mut encoder = device.encoder().unwrap();
    encoder
        .compute_pass(|pass| {
            assert!(matches!(pass.dispatch(1, 1, 1), Err(Error::Pipeline(_))));
            pass.set_pipeline(&pipeline);
            pass.set_buffer(0, &too_small);
            pass.set_texture(1, &no_storage);
            assert!(matches!(pass.dispatch(1, 1, 1), Err(Error::Binding(_))));
            pass.set_buffer(0, &valid);
            assert!(matches!(pass.dispatch(1, 1, 1), Err(Error::Binding(_))));
            pass.set_texture(1, &bgra_storage);
            assert!(matches!(pass.dispatch(1, 1, 1), Err(Error::Binding(_))));
            Ok(())
        })
        .unwrap();
}

#[test]
fn an_oversized_workgroup_is_an_error() {
    let Some(device) = common::device() else {
        return;
    };
    // Metal may reject it when it compiles the library or when it builds the pipeline.
    let result = device
        .shader_module("@compute @workgroup_size(2048) fn main() {}")
        .and_then(|module| device.compute_pipeline(&module, "main"));
    assert!(matches!(result, Err(Error::Shader(_) | Error::Pipeline(_))));
}

#[test]
fn workgroup_memory_is_bound_and_keeps_its_values() {
    let Some(device) = common::device() else {
        return;
    };
    let module = device
        .shader_module(
            r#"
var<workgroup> first: array<f32, 4>;
var<workgroup> second: vec3<f32>;
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main() {
    first[3] = 0.6;
    second = vec3<f32>(0.2);
    workgroupBarrier();
    textureStore(dst, vec2<u32>(0u), vec4<f32>(first[3], second.z, first[0], 1.0));
}
"#,
        )
        .unwrap();
    let pipeline = device.compute_pipeline(&module, "main").unwrap();
    let output = device
        .texture(&TextureDescriptor {
            width: 1,
            height: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: false,
                storage: true,
            },
        })
        .unwrap();
    let readback = device.readback(1, 1, Format::Rgba8Unorm).unwrap();
    let mut encoder = device.encoder().unwrap();
    encoder
        .compute_pass(|pass| {
            pass.set_pipeline(&pipeline);
            pass.set_texture(0, &output);
            pass.dispatch(1, 1, 1)
        })
        .unwrap();
    encoder.copy_to_readback(&output, &readback).unwrap();
    encoder.submit().wait().unwrap();
    let mut bytes = Vec::new();
    readback.read(&mut bytes).unwrap();
    assert_eq!(bytes, [153, 51, 0, 255]);
}

#[test]
fn workgroup_memory_over_the_device_limit_is_an_error() {
    let Some(device) = common::device() else {
        return;
    };
    let module = device
        .shader_module(
            r#"
var<workgroup> big: array<f32, 100000>;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1)
fn main() {
    out[0] = big[99999];
}
"#,
        )
        .unwrap();
    assert!(matches!(
        device.compute_pipeline(&module, "main"),
        Err(Error::Pipeline(_))
    ));
}
