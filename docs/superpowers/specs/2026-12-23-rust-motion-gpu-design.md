# rust-motion-gpu design

Date: 2026-12-23. Status: approved by the maintainer.

## Intent

[Rust Motion](https://github.com/rust-motion/rust-motion) gets its own GPU layer and stops
depending on `wgpu`. The layer has to serve the renderer's targets: 8K and higher frame rates,
and zero-copy hand-off from the GPU to the video encoder
([rust-motion#164](https://github.com/rust-motion/rust-motion/issues/164)).

## Current state (Rust Motion 1.3.0)

- `wgpu` 22 is used only by `rust-motion-rasterizer`, behind the optional `gpu` feature. The
  default build renders on the CPU. The `wgpu` backend and the custom shader runner are about
  12,000 lines without tests.
- A native Metal executor exists behind the `metal` feature. It already draws basic shapes and
  gradients and runs some compute kernels.
- Release binaries for Linux, macOS and Windows are built with the `gpu` feature.

## Goals

- A Rust library with only what the renderer needs: offscreen render and compute passes,
  buffers, textures, samplers, readback, GPU timestamps, and zero-copy output to VideoToolbox
  on macOS.
- Metal first, then Vulkan for Linux and Windows.
- WGSL as the shader language, translated to MSL and SPIR-V with `naga`.

## Non-goals

- A general-purpose graphics API, or a `wgpu`-compatible API.
- Direct3D 12, OpenGL or WebGPU backends.
- A shader compiler of our own.
- Window surfaces. Rendering is offscreen only.

## Constraints

- Scenes can carry user WGSL (`SceneNode::Shader`), so WGSL must keep working.
- `WgpuBackend::render_frame_gpu` hands out a `wgpu::TextureView`, so removing `wgpu` is a
  breaking change for Rust Motion.
- Rust Motion's CPU reference renderer defines correct output (Rust Motion ADR 0001).
- `rust-motion-rasterizer` is a published crate, so this crate has to be published to
  crates.io before Rust Motion can depend on it.
- One crate, `MIT OR Apache-2.0`, English.

## Approaches considered

1. Keep `wgpu` and extend the Metal executor inside Rust Motion. Least work, but it covers
   Apple only, leaves two GPU paths and keeps the dependency.
2. **Chosen:** a narrow library of our own in a separate repository. It reaches every release
   platform in two stages and has a clear boundary, at the cost of more work and a second
   repository to release.
3. Rebuild a `wgpu`-compatible API. Existing code would not change, but the `wgpu` 22 stack is
   about 190,000 lines including `naga`.

## Stages

### 1. Metal vertical slice

An offscreen target, an instanced pipeline for solid and rounded rectangles with
premultiplied-alpha blending, one compute pass (blur), CPU readback, and rendering into an
`IOSurface`-backed `CVPixelBuffer`. WGSL is compiled to MSL with `naga`.

**Gate:** on Apple Silicon, run the same scenes at 1080p, 4K and 8K on this layer and on the
`wgpu` version Rust Motion ships. Continue only if this layer is faster by more than the
run-to-run spread, or does something the `wgpu` path cannot. Record the machine, the inputs,
the numbers and the spread.

### 2. Vulkan

The same API on Vulkan. CI checks correctness on a software driver; performance claims come
from hardware only.

### 3. Adoption

Rust Motion runs its Render IR on this crate behind an opt-in feature. Once the conformance
suite passes against the CPU reference on every release platform, `wgpu` is removed in a major
release.

## Relation to the Rust Motion roadmap

[rust-motion#159](https://github.com/rust-motion/rust-motion/issues/159) ruled out replicating
`wgpu-hal`. This design replaces that decision for the Metal and Vulkan paths above. The rule
against a general-purpose graphics API still holds.

## Left to the implementation

- Metal bindings. `objc2-metal` is the likely choice, because the `metal` crate is deprecated
  in favor of it.
- The public API and the error types.
- How Windows CI gets a software Vulkan driver. Rust Motion tests Windows on WARP, which is
  Direct3D.
