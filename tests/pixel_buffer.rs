//! Integration tests for zero-copy `CVPixelBuffer` rendering via `IOSurface`.

#![cfg(target_os = "macos")]

mod common;

use std::ptr::{NonNull, null_mut};

use common::{encode_rects, rect};
use objc2_core_foundation::{CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferCreateWithIOSurface,
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
    kCVPixelBufferMetalCompatibilityKey, kCVPixelFormatType_32BGRA,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVReturnSuccess,
};
use objc2_io_surface::{
    IOSurfaceRef, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceHeight,
    kIOSurfacePixelFormat, kIOSurfaceWidth,
};
use rust_motion_gpu::Error;

fn pixel_buffer(
    width: usize,
    height: usize,
    format: u32,
    io_surface: bool,
) -> CFRetained<CVPixelBuffer> {
    let attrs: Option<CFRetained<CFDictionary<CFString, CFType>>> = if io_surface {
        let empty: CFRetained<CFDictionary<CFString, CFType>> = CFDictionary::empty();
        let keys: [&CFString; 2] = [
            // SAFETY: CoreVideo exposes these keys as immutable global `CFString` constants.
            unsafe { kCVPixelBufferIOSurfacePropertiesKey },
            // SAFETY: CoreVideo exposes these keys as immutable global `CFString` constants.
            unsafe { kCVPixelBufferMetalCompatibilityKey },
        ];
        let values: [&CFType; 2] = [empty.as_ref(), CFBoolean::new(true).as_ref()];
        Some(CFDictionary::from_slices(&keys, &values))
    } else {
        None
    };

    let mut raw: *mut CVPixelBuffer = null_mut();
    let raw_attrs = attrs.as_deref().map(CFDictionary::as_opaque);
    // SAFETY: `raw` is a valid out-pointer; on success CoreVideo transfers one retained
    // `CVPixelBuffer` reference to us, which `CFRetained::from_raw` adopts.
    let status = unsafe {
        CVPixelBufferCreate(
            None,
            width,
            height,
            format,
            raw_attrs,
            NonNull::from(&mut raw),
        )
    };
    assert_eq!(status, kCVReturnSuccess, "CVPixelBufferCreate failed");
    let non_null = NonNull::new(raw).expect("CVPixelBufferCreate returned null");
    // SAFETY: `CVPixelBufferCreate` returned `kCVReturnSuccess` and transferred ownership of one
    // retained object.
    unsafe { CFRetained::from_raw(non_null) }
}

fn read_pixel(buffer: &CVPixelBuffer, x: usize, y: usize) -> [u8; 4] {
    // SAFETY: The GPU submission writing to `buffer` has completed before `read_pixel` is called.
    let status = unsafe { CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
    assert_eq!(
        status, kCVReturnSuccess,
        "CVPixelBufferLockBaseAddress failed"
    );
    let base = CVPixelBufferGetBaseAddress(buffer).cast::<u8>();
    assert!(!base.is_null(), "pixel buffer base address is null");
    let bytes_per_row = CVPixelBufferGetBytesPerRow(buffer);
    // SAFETY: The buffer is locked read-only and `(x, y)` is within the pixel buffer bounds.
    let pixel = unsafe {
        let ptr = base.add(y * bytes_per_row + x * 4);
        std::slice::from_raw_parts(ptr, 4).try_into().unwrap()
    };
    // SAFETY: Balances the successful `CVPixelBufferLockBaseAddress` call above.
    let unlock =
        unsafe { CVPixelBufferUnlockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
    assert_eq!(
        unlock, kCVReturnSuccess,
        "CVPixelBufferUnlockBaseAddress failed"
    );
    pixel
}

#[test]
fn renders_into_a_pixel_buffer_without_a_copy() {
    let Some(device) = common::device() else {
        return;
    };
    let buffer = pixel_buffer(64, 32, kCVPixelFormatType_32BGRA, true);
    let target = device.texture_from_pixel_buffer(&buffer).unwrap();
    let mut encoder = device.encoder().unwrap();
    let red = rect([8.0, 8.0, 16.0, 16.0], [1.0, 0.0, 0.0, 1.0], 0.0);
    encode_rects(
        &device,
        &mut encoder,
        &target,
        [0.0, 0.0, 0.0, 1.0],
        &[red],
        1,
    );
    encoder.submit().wait().unwrap();
    assert_eq!(read_pixel(&buffer, 16, 16), [0, 0, 255, 255]); // BGRA
    assert_eq!(read_pixel(&buffer, 0, 0), [0, 0, 0, 255]);
}

#[test]
fn unsupported_pixel_buffers_are_rejected() {
    let Some(device) = common::device() else {
        return;
    };
    let without_surface = pixel_buffer(16, 16, kCVPixelFormatType_32BGRA, false);
    let yuv = pixel_buffer(
        16,
        16,
        kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        true,
    );
    for buffer in [without_surface, yuv] {
        assert!(matches!(
            device.texture_from_pixel_buffer(&buffer),
            Err(Error::PixelBuffer(_))
        ));
    }
}

/// A 32BGRA pixel buffer over a caller-made surface with an unaligned row stride.
fn pixel_buffer_with_stride(
    width: i32,
    height: i32,
    bytes_per_row: i32,
) -> CFRetained<CVPixelBuffer> {
    // SAFETY: IOSurface exposes these keys as immutable global `CFString` constants.
    let keys: [&CFString; 5] = unsafe {
        [
            kIOSurfaceWidth,
            kIOSurfaceHeight,
            kIOSurfaceBytesPerElement,
            kIOSurfaceBytesPerRow,
            kIOSurfacePixelFormat,
        ]
    };
    let numbers = [
        width,
        height,
        4,
        bytes_per_row,
        kCVPixelFormatType_32BGRA as i32,
    ]
    .map(CFNumber::new_i32);
    let values: [&CFType; 5] = [0, 1, 2, 3, 4].map(|i| numbers[i].as_ref());
    let properties: CFRetained<CFDictionary<CFString, CFType>> =
        CFDictionary::from_slices(&keys, &values);
    // SAFETY: Every key is an IOSurface property key and every value is a `CFNumber`.
    let surface = unsafe { IOSurfaceRef::new(properties.as_opaque()) }.expect("IOSurfaceCreate");

    let mut raw: *mut CVPixelBuffer = null_mut();
    // SAFETY: `surface` is a live IOSurface and `raw` is a valid out-pointer.
    let status =
        unsafe { CVPixelBufferCreateWithIOSurface(None, &surface, None, NonNull::from(&mut raw)) };
    assert_eq!(status, kCVReturnSuccess, "CVPixelBufferCreateWithIOSurface");
    let non_null = NonNull::new(raw).expect("null pixel buffer");
    // SAFETY: The call succeeded and transferred ownership of one retained object.
    unsafe { CFRetained::from_raw(non_null) }
}

#[test]
fn an_unaligned_row_stride_is_rejected() {
    let Some(device) = common::device() else {
        return;
    };
    let buffer = pixel_buffer_with_stride(5, 4, 20);
    assert!(matches!(
        device.texture_from_pixel_buffer(&buffer),
        Err(Error::PixelBuffer(_))
    ));
    let aligned = pixel_buffer_with_stride(5, 4, 32);
    device.texture_from_pixel_buffer(&aligned).unwrap();
}
