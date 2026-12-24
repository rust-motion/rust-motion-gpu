//! Heap growth of a render loop on a thread without an autorelease pool.
//!
//! This file holds one test so that no other test allocates while it measures.

#![cfg(target_os = "macos")]

mod common;

use common::{encode_rects, rect};
use rust_motion_gpu::*;

#[repr(C)]
#[derive(Default)]
struct MallocStatistics {
    blocks_in_use: u32,
    size_in_use: usize,
    max_size_in_use: usize,
    size_allocated: usize,
}

unsafe extern "C" {
    fn malloc_zone_statistics(zone: *mut std::ffi::c_void, stats: *mut MallocStatistics);
}

fn heap_in_use() -> usize {
    let mut stats = MallocStatistics::default();
    // SAFETY: A null zone asks for the sum over all zones, and `stats` is a valid out-pointer with
    // the layout of `malloc_statistics_t`.
    unsafe { malloc_zone_statistics(std::ptr::null_mut(), &mut stats) };
    stats.size_in_use
}

#[test]
fn frames_do_not_accumulate_objects_without_an_autorelease_pool() {
    let Some(device) = common::device() else {
        return;
    };
    let target = device
        .texture(&TextureDescriptor {
            width: 16,
            height: 16,
            format: Format::Rgba8Unorm,
            usage: TextureUsage {
                render_target: true,
                storage: false,
            },
        })
        .unwrap();
    let readback = device.readback(16, 16, Format::Rgba8Unorm).unwrap();
    let mut bytes = Vec::new();
    let square = rect([2.0, 2.0, 8.0, 8.0], [1.0, 0.0, 0.0, 1.0], 0.0);
    let mut frames = |count: usize| {
        for _ in 0..count {
            let mut encoder = device.encoder().unwrap();
            encode_rects(&device, &mut encoder, &target, [0.0; 4], &[square], 1);
            encoder.compute_pass(|_| Ok(())).unwrap();
            encoder.copy_to_readback(&target, &readback).unwrap();
            encoder.submit().wait().unwrap();
            readback.read(&mut bytes).unwrap();
        }
    };

    // Let caches fill before measuring.
    frames(300);
    let before = heap_in_use();
    frames(1_000);
    let grown = heap_in_use().saturating_sub(before);

    // Leaked frames cost kilobytes each; the bound allows 512 bytes a frame of cache noise.
    assert!(
        grown < 512_000,
        "heap grew by {grown} bytes over 1000 frames"
    );
}
