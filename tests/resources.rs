//! Integration tests for Metal device, texture, and readback handling.

#![cfg(target_os = "macos")]

mod common;

use rust_motion_gpu::*;

const TARGET: TextureUsage = TextureUsage {
    render_target: true,
    storage: false,
};

fn texture(
    device: &Device,
    width: u32,
    height: u32,
    format: Format,
    usage: TextureUsage,
) -> Texture {
    device
        .texture(&TextureDescriptor {
            width,
            height,
            format,
            usage,
        })
        .unwrap()
}

fn cleared(device: &Device, format: Format) -> Vec<u8> {
    let target = texture(device, 4, 2, format, TARGET);
    let readback = device.readback(4, 2, format).unwrap();
    let mut encoder = device.encoder().unwrap();
    encoder
        .render_pass(&target, LoadOp::Clear([0.2, 0.4, 0.6, 1.0]), |_| Ok(()))
        .unwrap();
    encoder.copy_to_readback(&target, &readback).unwrap();
    encoder.submit().wait().unwrap();
    let mut bytes = Vec::new();
    readback.read(&mut bytes).unwrap();
    bytes
}

#[test]
fn clear_then_readback_returns_texel_bytes() {
    let Some(device) = common::device() else {
        return;
    };
    assert_eq!(
        cleared(&device, Format::Rgba8Unorm),
        [51, 102, 153, 255].repeat(8)
    );
}

#[test]
fn bgra_targets_store_blue_first() {
    let Some(device) = common::device() else {
        return;
    };
    assert_eq!(
        cleared(&device, Format::Bgra8Unorm),
        [153, 102, 51, 255].repeat(8)
    );
}

#[test]
fn reading_without_a_submitted_copy_is_an_error() {
    let Some(device) = common::device() else {
        return;
    };
    let source = texture(&device, 4, 2, Format::Rgba8Unorm, TARGET);
    let readback = device.readback(4, 2, Format::Rgba8Unorm).unwrap();
    let mut bytes = Vec::new();
    assert!(matches!(
        readback.read(&mut bytes),
        Err(Error::Execution(_))
    ));
    let mut encoder = device.encoder().unwrap();
    encoder.copy_to_readback(&source, &readback).unwrap();
    assert!(matches!(
        readback.read(&mut bytes),
        Err(Error::Execution(_))
    ));
}

#[test]
fn invalid_sizes_are_errors_not_metal_assertions() {
    let Some(device) = common::device() else {
        return;
    };
    for (width, height) in [(0, 1), (1, 0), (16_385, 1), (1, 16_385)] {
        let descriptor = TextureDescriptor {
            width,
            height,
            format: Format::Rgba8Unorm,
            usage: TARGET,
        };
        assert!(
            matches!(device.texture(&descriptor), Err(Error::InvalidSize(_))),
            "{width}x{height}"
        );
        assert!(matches!(
            device.readback(width, height, Format::Rgba8Unorm),
            Err(Error::InvalidSize(_))
        ));
    }
    assert!(matches!(
        device.buffer_from_bytes(&[]),
        Err(Error::InvalidSize(_))
    ));
}

#[test]
fn mismatched_resources_are_rejected() {
    let Some(device) = common::device() else {
        return;
    };
    let source = texture(&device, 4, 4, Format::Rgba8Unorm, TARGET);
    let storage_only = texture(
        &device,
        4,
        4,
        Format::Rgba8Unorm,
        TextureUsage {
            render_target: false,
            storage: true,
        },
    );
    let small = device.readback(2, 2, Format::Rgba8Unorm).unwrap();
    let bgra = device.readback(4, 4, Format::Bgra8Unorm).unwrap();
    let mut encoder = device.encoder().unwrap();
    assert!(matches!(
        encoder.copy_to_readback(&source, &small),
        Err(Error::Binding(_))
    ));
    assert!(matches!(
        encoder.copy_to_readback(&source, &bgra),
        Err(Error::Binding(_))
    ));
    let pass = encoder.render_pass(&storage_only, LoadOp::Load, |_| Ok(()));
    assert!(matches!(pass, Err(Error::Binding(_))));
}

#[test]
fn a_dropped_encoder_does_not_poison_the_readback() {
    let Some(device) = common::device() else {
        return;
    };
    let target = texture(&device, 4, 2, Format::Rgba8Unorm, TARGET);
    let readback = device.readback(4, 2, Format::Rgba8Unorm).unwrap();
    let mut abandoned = device.encoder().unwrap();
    abandoned.copy_to_readback(&target, &readback).unwrap();
    drop(abandoned);

    let mut bytes = Vec::new();
    assert!(matches!(
        readback.read(&mut bytes),
        Err(Error::Execution(_))
    ));

    let mut encoder = device.encoder().unwrap();
    encoder
        .render_pass(&target, LoadOp::Clear([0.2, 0.4, 0.6, 1.0]), |_| Ok(()))
        .unwrap();
    encoder.copy_to_readback(&target, &readback).unwrap();
    encoder.submit().wait().unwrap();
    readback.read(&mut bytes).unwrap();
    assert_eq!(bytes, [51, 102, 153, 255].repeat(8));
}

#[test]
fn new_textures_are_transparent_black() {
    let Some(device) = common::device() else {
        return;
    };
    let storage_only = TextureUsage {
        render_target: false,
        storage: true,
    };
    for (format, usage) in [
        (Format::Rgba8Unorm, TARGET),
        (Format::Bgra8Unorm, TARGET),
        (Format::Rgba8Unorm, storage_only),
        (Format::Rgba8Unorm, TextureUsage::default()),
    ] {
        let source = texture(&device, 512, 512, format, usage);
        let readback = device.readback(512, 512, format).unwrap();
        let mut encoder = device.encoder().unwrap();
        encoder.copy_to_readback(&source, &readback).unwrap();
        encoder.submit().wait().unwrap();
        let mut bytes = Vec::new();
        readback.read(&mut bytes).unwrap();
        let dirty = bytes.iter().filter(|&&byte| byte != 0).count();
        assert_eq!(dirty, 0, "{format:?} {usage:?}");
    }
}
