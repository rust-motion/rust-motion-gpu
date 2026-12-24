//! Integration tests for Metal render pipelines and instanced rounded rectangles.

#![cfg(target_os = "macos")]

mod common;

use common::{RECTS_WGSL, Rect, draw_rects, pixel, rect};
use rust_motion_gpu::*;

const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const WHITE: [f32; 4] = [1.0; 4];

fn tiny_skia_render(width: u32, height: u32, background: [f32; 4], shapes: &[Rect]) -> Vec<u8> {
    let mut pixmap = tiny_skia::Pixmap::new(width, height).unwrap();
    pixmap.fill(
        tiny_skia::Color::from_rgba(background[0], background[1], background[2], background[3])
            .unwrap(),
    );

    const KAPPA: f32 = 0.552_284_8;
    for shape in shapes {
        let [x, y, w, h] = shape.rect;
        if w <= 0.0 || h <= 0.0 {
            continue;
        }
        let r = shape.params[0].clamp(0.0, (w * 0.5).min(h * 0.5));
        let k = r * KAPPA;
        let mut pb = tiny_skia::PathBuilder::new();
        if r <= 0.0 {
            pb.push_rect(tiny_skia::Rect::from_xywh(x, y, w, h).unwrap());
        } else {
            pb.move_to(x + r, y);
            pb.line_to(x + w - r, y);
            pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
            pb.line_to(x + w, y + h - r);
            pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
            pb.line_to(x + r, y + h);
            pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
            pb.line_to(x, y + r);
            pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
            pb.close();
        }
        let path = pb.finish().unwrap();
        let mut paint = tiny_skia::Paint::default();
        paint.set_color_rgba8(
            (shape.color[0] * 255.0).round() as u8,
            (shape.color[1] * 255.0).round() as u8,
            (shape.color[2] * 255.0).round() as u8,
            (shape.color[3] * 255.0).round() as u8,
        );
        paint.anti_alias = true;
        pixmap.fill_path(
            &path,
            &paint,
            tiny_skia::FillRule::Winding,
            tiny_skia::Transform::identity(),
            None,
        );
    }
    pixmap.take()
}

#[test]
fn an_opaque_rect_covers_exactly_its_pixels() {
    let Some(device) = common::device() else {
        return;
    };
    let image = draw_rects(
        &device,
        (16, 16),
        BLACK,
        &[rect([4.0, 4.0, 8.0, 8.0], RED, 0.0)],
        1,
    );
    for (x, y) in [(4, 4), (11, 11), (4, 11), (11, 4)] {
        assert_eq!(pixel(&image, 16, x, y), [255, 0, 0, 255], "({x},{y})");
    }
    for (x, y) in [(3, 4), (12, 4), (4, 3), (4, 12)] {
        assert_eq!(pixel(&image, 16, x, y), [0, 0, 0, 255], "({x},{y})");
    }
}

#[test]
fn blending_is_premultiplied_source_over() {
    let Some(device) = common::device() else {
        return;
    };
    let half_red = rect([0.0, 0.0, 8.0, 8.0], [1.0, 0.0, 0.0, 0.5], 0.0);
    let image = draw_rects(&device, (8, 8), [0.0, 0.0, 1.0, 1.0], &[half_red], 1);
    let [r, g, b, a] = pixel(&image, 8, 4, 4);
    assert!(
        (127..=128).contains(&r) && g == 0 && (127..=128).contains(&b) && a == 255,
        "{r} {g} {b} {a}"
    );
}

#[test]
fn a_radius_larger_than_the_shape_is_clamped() {
    let Some(device) = common::device() else {
        return;
    };
    let draw = |radius| {
        draw_rects(
            &device,
            (44, 24),
            BLACK,
            &[rect([2.0, 2.0, 40.0, 20.0], WHITE, radius)],
            1,
        )
    };
    let large = draw(1000.0);
    assert_eq!(large, draw(10.0));
    assert_eq!(pixel(&large, 44, 2, 2), [0, 0, 0, 255]);
}

#[test]
fn empty_rects_draw_nothing() {
    let Some(device) = common::device() else {
        return;
    };
    let empty = [
        rect([2.0, 2.0, 0.0, 4.0], WHITE, 0.0),
        rect([6.0, 6.0, 4.0, -4.0], WHITE, 0.0),
    ];
    assert_eq!(
        draw_rects(&device, (8, 8), BLACK, &empty, 2),
        [0, 0, 0, 255].repeat(64)
    );
}

#[test]
fn instances_past_the_buffer_repeat_the_last_element() {
    let Some(device) = common::device() else {
        return;
    };
    let one = [rect([1.0, 1.0, 4.0, 4.0], RED, 0.0)];
    assert_eq!(
        draw_rects(&device, (8, 8), BLACK, &one, 10),
        draw_rects(&device, (8, 8), BLACK, &one, 1)
    );
}

#[test]
fn draws_are_checked_against_the_shader() {
    let Some(device) = common::device() else {
        return;
    };
    let module = device.shader_module(RECTS_WGSL).unwrap();
    let build = |vertex| {
        device.render_pipeline(
            &module,
            vertex,
            "fs_main",
            Format::Rgba8Unorm,
            Blend::PremultipliedSourceOver,
        )
    };
    assert!(matches!(build("nope"), Err(Error::Pipeline(_))));
    assert!(matches!(build("fs_main"), Err(Error::Pipeline(_))));
    let pipeline = build("vs_main").unwrap();
    let globals = device
        .buffer_from_bytes(bytemuck::bytes_of(&[16.0_f32, 16.0, 0.0, 0.0]))
        .unwrap();
    let too_small = device.buffer_from_bytes(&[0; 16]).unwrap();
    let rects = device.buffer_from_bytes(&[0; 48]).unwrap();
    let usage = TextureUsage {
        render_target: true,
        storage: false,
    };
    let target = |format| {
        device
            .texture(&TextureDescriptor {
                width: 16,
                height: 16,
                format,
                usage,
            })
            .unwrap()
    };
    let mut encoder = device.encoder().unwrap();
    encoder
        .render_pass(&target(Format::Rgba8Unorm), LoadOp::Load, |pass| {
            assert!(matches!(pass.draw(6, 1), Err(Error::Pipeline(_))));
            pass.set_pipeline(&pipeline);
            pass.set_buffer(0, &globals);
            assert!(matches!(pass.draw(6, 1), Err(Error::Binding(_))));
            pass.set_buffer(1, &too_small);
            assert!(matches!(pass.draw(6, 1), Err(Error::Binding(_))));
            pass.set_buffer(1, &rects);
            pass.draw(6, 0)?;
            pass.draw(6, 1)
        })
        .unwrap();
    encoder
        .render_pass(&target(Format::Bgra8Unorm), LoadOp::Load, |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_buffer(0, &globals);
            pass.set_buffer(1, &rects);
            assert!(matches!(pass.draw(6, 1), Err(Error::Pipeline(_))));
            Ok(())
        })
        .unwrap();
}

#[test]
fn rounded_rects_match_the_cpu_reference() {
    let Some(device) = common::device() else {
        return;
    };
    let background = [0.2, 0.2, 0.2, 1.0];
    let shapes = [
        rect([8.0, 8.0, 64.0, 64.0], [1.0, 0.0, 0.0, 0.9], 0.0),
        rect([40.0, 30.0, 70.0, 50.0], [0.0, 1.0, 0.0, 0.5], 12.0),
        rect([20.0, 60.0, 96.0, 48.0], [0.0, 0.0, 1.0, 1.0], 64.0),
    ];
    let ours = draw_rects(&device, (128, 128), background, &shapes, 3);
    let oracle = tiny_skia_render(128, 128, background, &shapes);
    let mean = ours
        .iter()
        .zip(&oracle)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / ours.len() as f64;
    assert!(mean <= 2.0, "mean absolute difference {mean:.3}");
}
