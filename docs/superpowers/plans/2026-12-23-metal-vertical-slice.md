# Metal Vertical Slice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build stage 1 of the design (rounded rectangles, blur, readback and zero-copy output into a `CVPixelBuffer` on Metal) and measure it against `wgpu` 22.

**Architecture:** WGSL is parsed, validated and reflected with `naga`, then translated to MSL. A small Metal layer over `objc2-metal` records render and compute passes, and checks every binding against the reflection before it encodes a draw or dispatch. A gate harness runs the same WGSL on this layer and on `wgpu`.

**Tech Stack:** Rust 1.100.0 (edition 2024), `naga` 31.0.1, `objc2` 0.6.5, `objc2-foundation`, `objc2-metal` and `objc2-core-video` 0.3.2, `thiserror` 2. Dev only: `wgpu` 22, `tiny-skia` 0.12, `bytemuck` 1, `pollster` 1, `objc2-core-foundation` 0.3.2.

**Spec:** [`docs/superpowers/specs/2026-12-23-rust-motion-gpu-design.md`](../specs/2026-12-23-rust-motion-gpu-design.md)

## Global Constraints

- Work on the branch `feat/metal-vertical-slice` and open one pull request at the end.
- One crate. Everything in English. Public items have doc comments.
- The Metal module is `cfg(target_os = "macos")`; the crate must still build and test on Linux.
- Every `unsafe` block has a `// SAFETY:` comment.
- Never pass Metal a value it rejects: check first, because a Metal assertion aborts the process.
- Shader safety: every `naga` bounds-check policy is `Restrict`, `fake_missing_bindings` is `false`, and every draw and dispatch checks its bindings first. The size check is required: for a buffer shorter than the shader's type, the MSL clamp limit underflows and the index is not clamped.
- Binding model: only `@group(0)`; `@binding(n)` with `n <= 29` is Metal buffer or texture index `n`; buffer index 30 holds the byte sizes of runtime arrays.
- Command buffers retain their resources (the Metal default), so dropping a resource after encoding is safe.
- Before each commit, `cargo fmt --all -- --check`, `cargo clippy --locked --all-targets -- -D warnings` and `MTL_DEBUG_LAYER=1 cargo test --locked` pass.
- Anti-aliased output matches the CPU reference to a mean absolute per-channel difference of at most 2.0 (Rust Motion's parity tolerance).
- Commit messages: `type(scope): summary`.

Not in this plan: samplers, textures sampled in render passes and GPU timestamps. Adoption (stage 3) needs them.

## Review Focus

1. A corner radius larger than half the rectangle renders as a pill, as the CPU reference does (Task 3).
2. Invalid or unsupported WGSL from a scene returns `Error::Shader` with the compiler's message, never a panic or abort (Task 1).
3. A shader that indexes past a buffer, or a buffer smaller than the shader's type, never reads other memory: the index is clamped or the call fails (Tasks 3 and 4).
4. A zero or oversized size (0, 16385) is `Error::InvalidSize`, and a workgroup larger than the device allows is an error, never an abort (Tasks 2 and 4).
5. A pixel buffer without an `IOSurface`, or not 32BGRA, is `Error::PixelBuffer` (Task 5).

## Files

| Path | Responsibility |
|---|---|
| `src/lib.rs` | module declarations and re-exports |
| `src/error.rs` | `Error` |
| `src/types.rs` | `Format`, `TextureUsage`, `TextureDescriptor`, `LoadOp`, `Blend` |
| `src/shader.rs` | WGSL to MSL with reflection (all platforms) |
| `src/metal/device.rs` | `Device` |
| `src/metal/resource.rs` | `Buffer`, `Texture`, `Readback` |
| `src/metal/pipeline.rs` | `ShaderModule`, `RenderPipeline`, `ComputePipeline` |
| `src/metal/encoder.rs` | `CommandEncoder`, passes, `Submission`, binding checks |
| `src/metal/interop.rs` | `CVPixelBuffer` import |
| `shaders/rects.wgsl`, `shaders/blur.wgsl` | slice shaders, shared by the tests and the gate |
| `tests/common/mod.rs` | device and rectangle helpers |
| `examples/gate/` | stage 1 gate harness |

---

### Task 1: WGSL to MSL with reflection

**Files:**
- Modify: `Cargo.toml`, `src/lib.rs`
- Create: `src/error.rs`, `src/types.rs`, `src/shader.rs`, `shaders/rects.wgsl`, `shaders/blur.wgsl`, `tests/fixtures/rust_motion_wrapper.wgsl`

**Interfaces:**
- Produces, public:

```rust
// src/error.rs: thiserror, #[non_exhaustive]
pub enum Error {
    NoDevice,                  // "no Metal device is available"
    InvalidSize(String),       // "invalid size: {0}"
    Shader(String),            // "shader: {0}"
    Pipeline(String),          // "pipeline: {0}"
    Binding(String),           // "binding: {0}"
    Allocation(&'static str),  // "could not create {0}"
    Execution(String),         // "GPU execution failed: {0}"
    PixelBuffer(String),       // "unsupported pixel buffer: {0}"
}
// src/types.rs
pub enum Format { Rgba8Unorm, Bgra8Unorm } // Debug, Clone, Copy, PartialEq, Eq
```

- Produces, crate-private (`src/shader.rs`):

```rust
pub(crate) const SIZES_BUFFER_SLOT: u8 = 30;
pub(crate) struct Translated { pub msl: String, pub entry_points: Vec<EntryPoint>, pub sized_bindings: Vec<u32> }
pub(crate) struct EntryPoint { pub name: String, pub msl_name: String, pub stage: Stage, pub workgroup_size: [u32; 3], pub bindings: Vec<Binding> }
pub(crate) enum Stage { Vertex, Fragment, Compute }
pub(crate) struct Binding { pub slot: u32, pub kind: BindingKind }
pub(crate) enum BindingKind { Buffer { min_size: u64 }, Texture, StorageTexture { format: Format } }
pub(crate) fn translate(wgsl: &str) -> Result<Translated, Error>
```

`bindings` is sorted by `slot`. `sized_bindings` lists, in declaration order, the slot of every buffer that ends in a runtime array. The MSL reads their **byte** lengths as a `u32` array from buffer 30, in that order.

- [ ] **Step 1: Add the dependencies**

```toml
[dependencies]
naga = { version = "31.0.1", features = ["wgsl-in", "msl-out"] }
thiserror = "2"
```

- [ ] **Step 2: Add the shaders**

`shaders/rects.wgsl`:

```wgsl
// Instanced rounded rectangles with analytic anti-aliasing. Colors are straight RGBA; the
// output is premultiplied.
struct Globals {
    resolution: vec2<f32>,
    pad: vec2<f32>,
}

struct Rect {
    rect: vec4<f32>,   // x, y, width, height in pixels, top-left origin
    color: vec4<f32>,  // straight RGBA, 0..1
    params: vec4<f32>, // corner radius in pixels, unused
}

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> rects: array<Rect>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) instance: u32,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    // Two triangles over the rectangle, grown by 1px for the anti-aliased edge.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let r = rects[instance].rect;
    let pixel = r.xy - vec2<f32>(1.0) + corners[vertex] * (r.zw + vec2<f32>(2.0));
    let ndc = vec2<f32>(
        pixel.x / globals.resolution.x * 2.0 - 1.0,
        1.0 - pixel.y / globals.resolution.y * 2.0,
    );
    var out: VertexOutput;
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.instance = instance;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let item = rects[in.instance];
    let half_size = item.rect.zw * 0.5;
    if (any(half_size <= vec2<f32>(0.0))) {
        discard;
    }
    let radius = clamp(item.params.x, 0.0, min(half_size.x, half_size.y));
    let p = in.position.xy - (item.rect.xy + half_size);
    let q = abs(p) - half_size + vec2<f32>(radius);
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    let alpha = item.color.a * clamp(0.5 - dist, 0.0, 1.0);
    return vec4<f32>(item.color.rgb * alpha, alpha);
}
```

`shaders/blur.wgsl`:

```wgsl
// Separable Gaussian blur with clamped edges: run blur_x, then blur_y.
struct BlurParams {
    radius: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BlurParams;

fn blur(id: vec2<u32>, direction: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(src));
    let radius = i32(min(params.radius, 64u));
    let sigma = max(f32(radius) / 3.0, 0.5);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = -radius; i <= radius; i++) {
        let weight = exp(-f32(i * i) / (2.0 * sigma * sigma));
        let coord = clamp(vec2<i32>(id) + direction * i, vec2<i32>(0), size - 1);
        sum += textureLoad(src, coord, 0) * weight;
        total += weight;
    }
    return sum / total;
}

@compute @workgroup_size(8, 8)
fn blur_x(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= textureDimensions(dst))) {
        return;
    }
    textureStore(dst, id.xy, blur(id.xy, vec2<i32>(1, 0)));
}

@compute @workgroup_size(8, 8)
fn blur_y(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= textureDimensions(dst))) {
        return;
    }
    textureStore(dst, id.xy, blur(id.xy, vec2<i32>(0, 1)));
}
```

`tests/fixtures/rust_motion_wrapper.wgsl` is the module that Rust Motion's `wrap_wgsl_shader` (`crates/rasterizer/src/shader.rs` at `c1e0a40`) builds for the body `return vec4<f32>(uv, 0.5 + 0.5 * sin(time), 1.0);`:

```wgsl
struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    _pad: f32,
    params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let p = pos[vid];
    var out: VertexOutput;
    out.position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let time = u.time;
    let resolution = u.resolution;
    let params = u.params;
    return vec4<f32>(uv, 0.5 + 0.5 * sin(time), 1.0);
}
```

- [ ] **Step 3: Write the failing tests** (`#[cfg(test)] mod tests` in `src/shader.rs`)

```rust
const RECTS: &str = include_str!("../shaders/rects.wgsl");
const BLUR: &str = include_str!("../shaders/blur.wgsl");
const WRAPPER: &str = include_str!("../tests/fixtures/rust_motion_wrapper.wgsl");

fn entry<'a>(t: &'a Translated, name: &str) -> &'a EntryPoint {
    t.entry_points.iter().find(|e| e.name == name).unwrap()
}
fn buffer(slot: u32, min_size: u64) -> Binding {
    Binding { slot, kind: BindingKind::Buffer { min_size } }
}

#[test]
fn rects_shader_reflects_its_bindings() {
    let t = translate(RECTS).unwrap();
    let vs = entry(&t, "vs_main");
    assert_eq!(vs.stage, Stage::Vertex);
    assert_eq!(vs.bindings, [buffer(0, 16), buffer(1, 48)]);
    assert_eq!(entry(&t, "fs_main").bindings, [buffer(1, 48)]);
    assert_eq!(t.sized_bindings, [1]);
    assert!(t.msl.contains(&vs.msl_name));
}

#[test]
fn blur_shader_reflects_compute_entry_points() {
    let t = translate(BLUR).unwrap();
    for name in ["blur_x", "blur_y"] {
        let e = entry(&t, name);
        assert_eq!(e.stage, Stage::Compute);
        assert_eq!(e.workgroup_size, [8, 8, 1]);
        assert_eq!(e.bindings, [
            Binding { slot: 0, kind: BindingKind::Texture },
            Binding { slot: 1, kind: BindingKind::StorageTexture { format: Format::Rgba8Unorm } },
            buffer(2, 16),
        ]);
    }
}

#[test]
fn rust_motion_shader_wrapper_translates() {
    let t = translate(WRAPPER).unwrap();
    assert_eq!(entry(&t, "fs_main").bindings, [buffer(0, 32)]);
}

#[test]
fn invalid_wgsl_reports_the_compiler_message() {
    let source = "@fragment fn f() -> @location(0) vec4<f32> { return vec4<f32>(1.0) }";
    let Err(Error::Shader(message)) = translate(source) else { panic!("expected a shader error") };
    assert!(message.contains("expected"), "{message}");
}

#[test]
fn type_errors_are_shader_errors() {
    let source = "@fragment fn f() -> @location(0) vec4<f32> { return vec3<f32>(1.0); }";
    assert!(matches!(translate(source), Err(Error::Shader(_))));
}

#[test]
fn unsupported_resources_are_rejected() {
    let cases = [
        ("@group(1) @binding(0) var<uniform> u: vec4<f32>;
          @fragment fn f() -> @location(0) vec4<f32> { return u; }", "@group(0)"),
        ("@group(0) @binding(30) var<uniform> u: vec4<f32>;
          @fragment fn f() -> @location(0) vec4<f32> { return u; }", "@binding"),
        ("@group(0) @binding(0) var t: texture_2d<f32>;
          @group(0) @binding(1) var s: sampler;
          @fragment fn f() -> @location(0) vec4<f32> { return textureSample(t, s, vec2<f32>(0.0)); }", "sampler"),
    ];
    for (source, needle) in cases {
        let Err(Error::Shader(message)) = translate(source) else { panic!("accepted: {source}") };
        assert!(message.contains(needle), "{message}");
    }
}
```

- [ ] **Step 4: Run** `cargo test shader::`. Expected: compile error, `translate` not found.

- [ ] **Step 5: Implement `translate`**

1. `naga::front::wgsl::parse_str`, then `naga::valid::Validator::new(ValidationFlags::all(), Capabilities::default()).validate(&module)`. Both errors become `Error::Shader(error.emit_to_string(wgsl))`.
2. An entry point's resources are the globals with a non-empty use in `info.get_entry_point(i)`. `min_size` is `module.types[var.ty].inner.size(module.to_ctx())`, which counts a runtime array as one element.
3. Reject with `Error::Shader`, with a message containing the text in brackets: a group other than 0 (`@group(0)`), `@binding` above 29 (`@binding`), a sampler (`sampler`), a binding array (`binding_array`), `override` constants (`override`), and textures other than `texture_2d<f32>` and `texture_storage_2d<rgba8unorm | bgra8unorm>` (`texture`).
4. `sized_bindings`: globals whose type `needs_host_buffer_byte_size(&module.types)`, in `module.global_variables` order.
5. `naga::back::msl::write_string` with `lang_version: (2, 4)`, `fake_missing_bindings: false`, every `BoundsCheckPolicies` field `Restrict`, and per entry point `EntryPointResources { resources, sizes_buffer: Some(30) }`, where each resource maps to `BindTarget { buffer or texture: Some(slot), mutable: storage with STORE access }`. `msl_name` comes from `TranslationInfo::entry_point_names[i]`; an `Err` there is `Error::Shader`.

Put `#![allow(dead_code)] // used from Task 3` at the top of `shader.rs`.

- [ ] **Step 6: Run** `cargo test shader::`. Expected: 6 passed.

- [ ] **Step 7: Commit** `feat(shader): translate WGSL to MSL with reflection`

### Task 2: Metal device, textures and readback

**Files:**
- Modify: `Cargo.toml`, `src/lib.rs`, `src/types.rs`, `.github/workflows/ci.yml`, `AGENTS.md`
- Create: `src/metal/mod.rs`, `src/metal/device.rs`, `src/metal/resource.rs`, `src/metal/encoder.rs`, `tests/common/mod.rs`, `tests/resources.rs`

**Interfaces:**
- Consumes: `Error`, `Format`.
- Produces:

```rust
pub struct TextureUsage { pub render_target: bool, pub storage: bool } // Default; reads are always allowed
pub struct TextureDescriptor { pub width: u32, pub height: u32, pub format: Format, pub usage: TextureUsage }
pub enum LoadOp { Load, Clear([f32; 4]) }

impl Device {
    pub const MAX_TEXTURE_DIMENSION: u32 = 16_384;
    pub fn system_default() -> Result<Self, Error>;
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<Buffer, Error>;
    pub fn texture(&self, descriptor: &TextureDescriptor) -> Result<Texture, Error>;
    pub fn readback(&self, width: u32, height: u32, format: Format) -> Result<Readback, Error>;
    pub fn encoder(&self) -> Result<CommandEncoder, Error>;
}
impl Buffer { pub fn len(&self) -> u64; pub fn is_empty(&self) -> bool; } // immutable after creation
impl Texture { pub fn width(&self) -> u32; pub fn height(&self) -> u32; pub fn format(&self) -> Format; }
impl Readback { pub fn read(&self, out: &mut Vec<u8>) -> Result<(), Error>; } // tightly packed rows
impl CommandEncoder {
    pub fn render_pass<F>(&mut self, target: &Texture, load: LoadOp, encode: F) -> Result<(), Error>
    where F: FnOnce(&mut RenderPass<'_>) -> Result<(), Error>;
    pub fn copy_to_readback(&mut self, texture: &Texture, readback: &Readback) -> Result<(), Error>;
    pub fn submit(self) -> Submission;
}
impl Submission { pub fn wait(self) -> Result<(), Error>; }
```

- [ ] **Step 1: Add the macOS dependencies**

```toml
[target.'cfg(target_os = "macos")'.dependencies]
objc2 = "0.6.5"
objc2-foundation = "0.3.2"
objc2-metal = "0.3.2"
```

- [ ] **Step 2: Write `tests/common/mod.rs`**

```rust
#![allow(dead_code)]
use rust_motion_gpu::{Device, Error};

/// The system Metal device, or `None` when there is none and `RUST_MOTION_REQUIRE_GPU` is unset.
pub fn device() -> Option<Device> {
    let required = std::env::var_os("RUST_MOTION_REQUIRE_GPU").is_some_and(|v| !v.is_empty() && v != "0");
    match Device::system_default() {
        Ok(device) => Some(device),
        Err(Error::NoDevice) if !required => {
            eprintln!("skipped: no Metal device");
            None
        }
        Err(error) => panic!("{error}"),
    }
}
```

- [ ] **Step 3: Write the failing tests** (`tests/resources.rs`)

```rust
#![cfg(target_os = "macos")]
mod common;
use rust_motion_gpu::*;

const TARGET: TextureUsage = TextureUsage { render_target: true, storage: false };

fn texture(device: &Device, width: u32, height: u32, format: Format, usage: TextureUsage) -> Texture {
    device.texture(&TextureDescriptor { width, height, format, usage }).unwrap()
}

fn cleared(device: &Device, format: Format) -> Vec<u8> {
    let target = texture(device, 4, 2, format, TARGET);
    let readback = device.readback(4, 2, format).unwrap();
    let mut encoder = device.encoder().unwrap();
    encoder.render_pass(&target, LoadOp::Clear([0.2, 0.4, 0.6, 1.0]), |_| Ok(())).unwrap();
    encoder.copy_to_readback(&target, &readback).unwrap();
    encoder.submit().wait().unwrap();
    let mut bytes = Vec::new();
    readback.read(&mut bytes).unwrap();
    bytes
}

#[test]
fn clear_then_readback_returns_texel_bytes() {
    let Some(device) = common::device() else { return };
    assert_eq!(cleared(&device, Format::Rgba8Unorm), [51, 102, 153, 255].repeat(8));
}

#[test]
fn bgra_targets_store_blue_first() {
    let Some(device) = common::device() else { return };
    assert_eq!(cleared(&device, Format::Bgra8Unorm), [153, 102, 51, 255].repeat(8));
}

#[test]
fn reading_without_a_submitted_copy_is_an_error() {
    let Some(device) = common::device() else { return };
    let source = texture(&device, 4, 2, Format::Rgba8Unorm, TARGET);
    let readback = device.readback(4, 2, Format::Rgba8Unorm).unwrap();
    let mut bytes = Vec::new();
    assert!(matches!(readback.read(&mut bytes), Err(Error::Execution(_))));
    let mut encoder = device.encoder().unwrap();
    encoder.copy_to_readback(&source, &readback).unwrap();
    assert!(matches!(readback.read(&mut bytes), Err(Error::Execution(_))));
}

#[test]
fn invalid_sizes_are_errors_not_metal_assertions() {
    let Some(device) = common::device() else { return };
    for (width, height) in [(0, 1), (1, 0), (16_385, 1), (1, 16_385)] {
        let descriptor = TextureDescriptor { width, height, format: Format::Rgba8Unorm, usage: TARGET };
        assert!(matches!(device.texture(&descriptor), Err(Error::InvalidSize(_))), "{width}x{height}");
        assert!(matches!(device.readback(width, height, Format::Rgba8Unorm), Err(Error::InvalidSize(_))));
    }
    assert!(matches!(device.buffer_from_bytes(&[]), Err(Error::InvalidSize(_))));
}

#[test]
fn mismatched_resources_are_rejected() {
    let Some(device) = common::device() else { return };
    let source = texture(&device, 4, 4, Format::Rgba8Unorm, TARGET);
    let storage_only = texture(&device, 4, 4, Format::Rgba8Unorm, TextureUsage { render_target: false, storage: true });
    let small = device.readback(2, 2, Format::Rgba8Unorm).unwrap();
    let bgra = device.readback(4, 4, Format::Bgra8Unorm).unwrap();
    let mut encoder = device.encoder().unwrap();
    assert!(matches!(encoder.copy_to_readback(&source, &small), Err(Error::Binding(_))));
    assert!(matches!(encoder.copy_to_readback(&source, &bgra), Err(Error::Binding(_))));
    let pass = encoder.render_pass(&storage_only, LoadOp::Load, |_| Ok(()));
    assert!(matches!(pass, Err(Error::Binding(_))));
}
```

- [ ] **Step 4: Run** `MTL_DEBUG_LAYER=1 cargo test --test resources`. Expected: compile error, no `Device`.

- [ ] **Step 5: Implement**

- `MTLCreateSystemDefaultDevice` returns nothing unless CoreGraphics is linked: add `#[link(name = "CoreGraphics", kind = "framework")] unsafe extern "C" {}`. One command queue per `Device`.
- Textures use `MTLStorageMode::Private`, usage `ShaderRead` plus `RenderTarget` / `ShaderWrite` as requested. Buffers and readbacks use `StorageModeShared`; a readback holds `width * height * 4` bytes.
- End every Metal encoder from a drop guard, so an error or panic in `encode` cannot leave it open.
- `Readback::read` waits for the command buffers that copy into it. It returns `Error::Execution` when nothing was copied or a copy was not submitted.
- `Submission::wait` returns `Error::Execution` unless the command buffer status is `Completed`.

- [ ] **Step 6: Run** `MTL_DEBUG_LAYER=1 cargo test`. Expected: all pass.

- [ ] **Step 7: Require the GPU in CI.** In `ci.yml`, replace the `os` list of the matrix and add the job `env`:

```yaml
      matrix:
        include:
          - os: macos-latest
            require_gpu: "1"
          - os: ubuntu-latest
            require_gpu: ""
    env:
      RUST_MOTION_REQUIRE_GPU: ${{ matrix.require_gpu }}
      MTL_DEBUG_LAYER: "1"
```

In `AGENTS.md`, say that on macOS the tests run with `MTL_DEBUG_LAYER=1`.

- [ ] **Step 8: Commit** `feat(metal): add the device, textures and readback`

### Task 3: Render pipelines and instanced rectangles

**Files:**
- Create: `src/metal/pipeline.rs`, `tests/render.rs`
- Modify: `Cargo.toml`, `src/types.rs`, `src/shader.rs`, `src/metal/mod.rs`, `src/metal/device.rs`, `src/metal/encoder.rs`, `tests/common/mod.rs`

**Interfaces:**
- Consumes: `shader::translate`, `Device`, `CommandEncoder`.
- Produces:

```rust
pub enum Blend { Replace, PremultipliedSourceOver }
impl Device {
    pub fn shader_module(&self, wgsl: &str) -> Result<ShaderModule, Error>;
    pub fn render_pipeline(&self, module: &ShaderModule, vertex: &str, fragment: &str, target: Format, blend: Blend) -> Result<RenderPipeline, Error>;
}
impl RenderPass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline);
    pub fn set_buffer(&mut self, slot: u32, buffer: &Buffer); // vertex and fragment stages
    pub fn draw(&mut self, vertices: u32, instances: u32) -> Result<(), Error>;
}
// tests/common
pub const RECTS_WGSL: &str = include_str!("../../shaders/rects.wgsl");
#[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rect { pub rect: [f32; 4], pub color: [f32; 4], pub params: [f32; 4] }
pub fn rect(xywh: [f32; 4], color: [f32; 4], radius: f32) -> Rect;
pub fn encode_rects(device: &Device, encoder: &mut CommandEncoder, target: &Texture, clear: [f32; 4], rects: &[Rect], instances: u32);
pub fn draw_rects(device: &Device, size: (u32, u32), clear: [f32; 4], rects: &[Rect], instances: u32) -> Vec<u8>; // RGBA8
pub fn pixel(bytes: &[u8], width: u32, x: u32, y: u32) -> [u8; 4];
```

`encode_rects` uses `RECTS_WGSL`, `PremultipliedSourceOver`, the target's format, `draw(6, instances)` and a globals buffer `[width, height, 0.0, 0.0]` of `f32`.

- [ ] **Step 1: Add** `bytemuck = { version = "1", features = ["derive"] }` and `tiny-skia = "0.12"` to `[dev-dependencies]`.

- [ ] **Step 2: Write the failing tests** (`tests/render.rs`, gated on macOS, `mod common;`)

```rust
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const WHITE: [f32; 4] = [1.0; 4];

#[test]
fn an_opaque_rect_covers_exactly_its_pixels() {
    let Some(device) = common::device() else { return };
    let image = draw_rects(&device, (16, 16), BLACK, &[rect([4.0, 4.0, 8.0, 8.0], RED, 0.0)], 1);
    for (x, y) in [(4, 4), (11, 11), (4, 11), (11, 4)] {
        assert_eq!(pixel(&image, 16, x, y), [255, 0, 0, 255], "({x},{y})");
    }
    for (x, y) in [(3, 4), (12, 4), (4, 3), (4, 12)] {
        assert_eq!(pixel(&image, 16, x, y), [0, 0, 0, 255], "({x},{y})");
    }
}

#[test]
fn blending_is_premultiplied_source_over() {
    let Some(device) = common::device() else { return };
    let half_red = rect([0.0, 0.0, 8.0, 8.0], [1.0, 0.0, 0.0, 0.5], 0.0);
    let image = draw_rects(&device, (8, 8), [0.0, 0.0, 1.0, 1.0], &[half_red], 1);
    let [r, g, b, a] = pixel(&image, 8, 4, 4);
    assert!((127..=128).contains(&r) && g == 0 && (127..=128).contains(&b) && a == 255, "{r} {g} {b} {a}");
}

#[test]
fn a_radius_larger_than_the_shape_is_clamped() {
    let Some(device) = common::device() else { return };
    let draw = |radius| draw_rects(&device, (44, 24), BLACK, &[rect([2.0, 2.0, 40.0, 20.0], WHITE, radius)], 1);
    let large = draw(1000.0);
    assert_eq!(large, draw(10.0));
    assert_eq!(pixel(&large, 44, 2, 2), [0, 0, 0, 255]);
}

#[test]
fn empty_rects_draw_nothing() {
    let Some(device) = common::device() else { return };
    let empty = [rect([2.0, 2.0, 0.0, 4.0], WHITE, 0.0), rect([6.0, 6.0, 4.0, -4.0], WHITE, 0.0)];
    assert_eq!(draw_rects(&device, (8, 8), BLACK, &empty, 2), [0, 0, 0, 255].repeat(64));
}

#[test]
fn instances_past_the_buffer_repeat_the_last_element() {
    let Some(device) = common::device() else { return };
    let one = [rect([1.0, 1.0, 4.0, 4.0], RED, 0.0)];
    assert_eq!(draw_rects(&device, (8, 8), BLACK, &one, 10), draw_rects(&device, (8, 8), BLACK, &one, 1));
}

#[test]
fn draws_are_checked_against_the_shader() {
    let Some(device) = common::device() else { return };
    let module = device.shader_module(RECTS_WGSL).unwrap();
    let build = |vertex| device.render_pipeline(&module, vertex, "fs_main", Format::Rgba8Unorm, Blend::PremultipliedSourceOver);
    assert!(matches!(build("nope"), Err(Error::Pipeline(_))));
    assert!(matches!(build("fs_main"), Err(Error::Pipeline(_))));
    let pipeline = build("vs_main").unwrap();
    let globals = device.buffer_from_bytes(bytemuck::bytes_of(&[16.0_f32, 16.0, 0.0, 0.0])).unwrap();
    let too_small = device.buffer_from_bytes(&[0; 16]).unwrap();
    let rects = device.buffer_from_bytes(&[0; 48]).unwrap();
    let usage = TextureUsage { render_target: true, storage: false };
    let target = |format| device.texture(&TextureDescriptor { width: 16, height: 16, format, usage }).unwrap();
    let mut encoder = device.encoder().unwrap();
    encoder.render_pass(&target(Format::Rgba8Unorm), LoadOp::Load, |pass| {
        assert!(matches!(pass.draw(6, 1), Err(Error::Pipeline(_))));
        pass.set_pipeline(&pipeline);
        pass.set_buffer(0, &globals);
        assert!(matches!(pass.draw(6, 1), Err(Error::Binding(_))));
        pass.set_buffer(1, &too_small);
        assert!(matches!(pass.draw(6, 1), Err(Error::Binding(_))));
        pass.set_buffer(1, &rects);
        pass.draw(6, 0)?;
        pass.draw(6, 1)
    }).unwrap();
    encoder.render_pass(&target(Format::Bgra8Unorm), LoadOp::Load, |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_buffer(0, &globals);
        pass.set_buffer(1, &rects);
        assert!(matches!(pass.draw(6, 1), Err(Error::Pipeline(_))));
        Ok(())
    }).unwrap();
}

#[test]
fn rounded_rects_match_the_cpu_reference() {
    let Some(device) = common::device() else { return };
    let background = [0.2, 0.2, 0.2, 1.0];
    let shapes = [
        rect([8.0, 8.0, 64.0, 64.0], [1.0, 0.0, 0.0, 0.9], 0.0),
        rect([40.0, 30.0, 70.0, 50.0], [0.0, 1.0, 0.0, 0.5], 12.0),
        rect([20.0, 60.0, 96.0, 48.0], [0.0, 0.0, 1.0, 1.0], 64.0),
    ];
    let ours = draw_rects(&device, (128, 128), background, &shapes, 3);
    let oracle = tiny_skia_render(128, 128, background, &shapes);
    let mean = ours.iter().zip(&oracle).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / ours.len() as f64;
    assert!(mean <= 2.0, "mean absolute difference {mean:.3}");
}
```

`tiny_skia_render(width, height, background, shapes) -> Vec<u8>` lives in the test file: fill a `Pixmap` with the background, then fill each shape with anti-aliasing and source-over, using the same path as Rust Motion's `build_rounded_rect` (`crates/rasterizer/src/tiny_skia_backend/shapes.rs`): radius clamped to half the shorter side, cubic corners with kappa `0.552_284_8`.

- [ ] **Step 3: Run** `MTL_DEBUG_LAYER=1 cargo test --test render`. Expected: compile error.

- [ ] **Step 4: Implement**

- `shader_module`: `translate`, then `newLibraryWithSource_options_error` with MSL 2.4; a compile error is `Error::Shader`.
- `render_pipeline`: a missing entry point, a wrong stage or a Metal pipeline error is `Error::Pipeline`. `PremultipliedSourceOver` is source `One`, destination `OneMinusSourceAlpha`, for color and alpha.
- `draw`: without a pipeline, or with a target format other than the pipeline's, `Error::Pipeline`. Every binding of both entry points needs a buffer of at least `min_size` (`Error::Binding`, naming the slot). If `sized_bindings` is not empty, `setBytes` their byte lengths (0 for unused ones) at slot 30 on both stages. Zero vertices or instances draws nothing.
- Replace `#![allow(dead_code)]` in `shader.rs` with `#![cfg_attr(not(target_os = "macos"), allow(dead_code))] // until the Vulkan backend`.

- [ ] **Step 5: Run** `MTL_DEBUG_LAYER=1 cargo test`. Expected: all pass.

- [ ] **Step 6: Commit** `feat(metal): draw with checked bindings`

### Task 4: Compute pipelines and blur

**Files:**
- Create: `tests/compute.rs`
- Modify: `src/metal/device.rs`, `src/metal/pipeline.rs`, `src/metal/encoder.rs`

**Interfaces:**
- Consumes: Tasks 2 and 3, including `encode_rects`.
- Produces:

```rust
impl Device { pub fn compute_pipeline(&self, module: &ShaderModule, entry: &str) -> Result<ComputePipeline, Error>; }
impl CommandEncoder {
    pub fn compute_pass<F>(&mut self, encode: F) -> Result<(), Error>
    where F: FnOnce(&mut ComputePass<'_>) -> Result<(), Error>;
}
impl ComputePass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline);
    pub fn set_buffer(&mut self, slot: u32, buffer: &Buffer);
    pub fn set_texture(&mut self, slot: u32, texture: &Texture);
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), Error>; // workgroup counts
}
```

- [ ] **Step 1: Write the failing tests** (`tests/compute.rs`)

The file has one helper, `run_blur(device, source, radius) -> Vec<u8>`: it encodes `blur_x` from `source` into a scratch storage texture, then `blur_y` into an output storage texture, each with `dispatch(width.div_ceil(8), height.div_ceil(8), 1)` and a params buffer `[radius, 0, 0, 0]` of `u32`, and reads the output back.

```rust
#[test]
fn blur_leaves_a_uniform_image_unchanged() {
    // source: 9x9 Rgba8 render target cleared to [0.2, 0.4, 0.6, 1.0]
    assert_eq!(run_blur(&device, &source, 4), [51, 102, 153, 255].repeat(81));
}

#[test]
fn blur_spreads_an_impulse_symmetrically() {
    // source: 17x17, black, one white pixel drawn with rect([8.0, 8.0, 1.0, 1.0], white, 0.0)
    let out = run_blur(&device, &source, 3);
    let at = |x, y| pixel(&out, 17, x, y);
    for k in 1..=3 {
        assert_eq!(at(8 - k, 8), at(8 + k, 8));
        assert_eq!(at(8, 8 - k), at(8, 8 + k));
    }
    assert!(at(8, 8)[0] >= at(9, 8)[0] && at(9, 8)[0] > 0);
    assert_eq!(at(12, 8), [0, 0, 0, 255]);
}

const CLAMP_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = values[id.x + 1000u];
    textureStore(dst, vec2<u32>(0u), vec4<f32>(v, v, v, 1.0));
}
"#;

#[test]
fn out_of_bounds_indices_are_clamped_to_the_last_element() {
    // values = [0.2_f32, 0.4, 0.6, 0.8], dst = 1x1 storage texture, dispatch(1, 1, 1)
    assert_eq!(out, [204, 204, 204, 255]);
}

#[test]
fn dispatches_are_checked_against_the_shader() {
    // CLAMP_WGSL with a 2-byte buffer at slot 0: smaller than one f32
    assert!(matches!(pass.dispatch(1, 1, 1), Err(Error::Binding(_))));
    // a valid buffer, but a destination without storage usage
    assert!(matches!(pass.dispatch(1, 1, 1), Err(Error::Binding(_))));
}

#[test]
fn an_oversized_workgroup_is_an_error() {
    // Metal may reject it when it compiles the library or when it builds the pipeline.
    let result = device
        .shader_module("@compute @workgroup_size(2048) fn main() {}")
        .and_then(|module| device.compute_pipeline(&module, "main"));
    assert!(matches!(result, Err(Error::Shader(_) | Error::Pipeline(_))));
}
```

`main` is renamed in MSL, so these tests also cover the entry-point name mapping.

- [ ] **Step 2: Run** `MTL_DEBUG_LAYER=1 cargo test --test compute`. Expected: compile error.

- [ ] **Step 3: Implement**

- `compute_pipeline`: a missing or non-compute entry point is `Error::Pipeline`. `naga` declares `max_total_threads_per_threadgroup`, so Metal rejects an oversized workgroup when it builds the pipeline; map that to `Error::Pipeline`, and check each dimension against the device's `maxThreadsPerThreadgroup`.
- `dispatch`: the buffer checks of `draw`; every texture binding needs a texture; a storage texture needs `storage` usage and the declared format (`Error::Binding`). Set sizes at slot 30, then `dispatchThreadgroups` with the shader's workgroup size. A zero count does nothing.

- [ ] **Step 4: Run** `MTL_DEBUG_LAYER=1 cargo test`. Expected: all pass.

- [ ] **Step 5: Commit** `feat(metal): run compute passes`

### Task 5: Zero-copy output into a CVPixelBuffer

**Files:**
- Create: `src/metal/interop.rs`, `tests/pixel_buffer.rs`
- Modify: `Cargo.toml`, `src/metal/mod.rs`, `src/lib.rs`

**Interfaces:**
- Consumes: `Texture`, `encode_rects`.
- Produces:

```rust
pub use objc2_core_video::CVPixelBuffer;
impl Device {
    /// Wraps an `IOSurface`-backed 32BGRA pixel buffer as a render target, without copying.
    /// The GPU writes are visible after `Submission::wait`.
    pub fn texture_from_pixel_buffer(&self, pixel_buffer: &CVPixelBuffer) -> Result<Texture, Error>;
}
```

- [ ] **Step 1: Add the dependencies.** Under macOS: `objc2-metal = { version = "0.3.2", features = ["objc2-io-surface"] }` and `objc2-core-video = "0.3.2"`. Under `[target.'cfg(target_os = "macos")'.dev-dependencies]`: `objc2-core-foundation = "0.3.2"`.

- [ ] **Step 2: Write the failing tests** (`tests/pixel_buffer.rs`)

Helpers in the file: `pixel_buffer(width, height, format, io_surface: bool) -> CFRetained<CVPixelBuffer>` calls `CVPixelBufferCreate`, with `kCVPixelBufferIOSurfacePropertiesKey: {}` and `kCVPixelBufferMetalCompatibilityKey: true` when `io_surface`, and no attributes otherwise. `read_pixel(buffer, x, y) -> [u8; 4]` locks the base address read-only and honors the bytes per row.

```rust
#[test]
fn renders_into_a_pixel_buffer_without_a_copy() {
    let Some(device) = common::device() else { return };
    let buffer = pixel_buffer(64, 32, kCVPixelFormatType_32BGRA, true);
    let target = device.texture_from_pixel_buffer(&buffer).unwrap();
    let mut encoder = device.encoder().unwrap();
    let red = rect([8.0, 8.0, 16.0, 16.0], [1.0, 0.0, 0.0, 1.0], 0.0);
    encode_rects(&device, &mut encoder, &target, [0.0, 0.0, 0.0, 1.0], &[red], 1);
    encoder.submit().wait().unwrap();
    assert_eq!(read_pixel(&buffer, 16, 16), [0, 0, 255, 255]); // BGRA
    assert_eq!(read_pixel(&buffer, 0, 0), [0, 0, 0, 255]);
}

#[test]
fn unsupported_pixel_buffers_are_rejected() {
    let Some(device) = common::device() else { return };
    let without_surface = pixel_buffer(16, 16, kCVPixelFormatType_32BGRA, false);
    let yuv = pixel_buffer(16, 16, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, true);
    for buffer in [without_surface, yuv] {
        assert!(matches!(device.texture_from_pixel_buffer(&buffer), Err(Error::PixelBuffer(_))));
    }
}
```

- [ ] **Step 3: Run** `MTL_DEBUG_LAYER=1 cargo test --test pixel_buffer`. Expected: compile error.

- [ ] **Step 4: Implement.** The format must be `kCVPixelFormatType_32BGRA`, not planar, and `CVPixelBufferGetIOSurface` must return a surface (`Error::PixelBuffer`). Apply the texture size limit. Use a `BGRA8Unorm` descriptor with usage `RenderTarget | ShaderRead` and storage `Shared`, then `newTextureWithDescriptor_iosurface_plane(.., 0)`.

- [ ] **Step 5: Run** `MTL_DEBUG_LAYER=1 cargo test`. Expected: all pass.

- [ ] **Step 6: Commit** `feat(metal): render into IOSurface pixel buffers`

### Task 6: Gate harness against wgpu

**Files:**
- Create: `examples/gate/main.rs`, `examples/gate/scenes.rs`, `examples/gate/stats.rs`, `examples/gate/ours.rs`, `examples/gate/baseline.rs`
- Modify: `Cargo.toml`, `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: the whole public API, `shaders/*.wgsl`.
- Produces:

```rust
// scenes.rs
pub const RECT_COUNT: usize = 2_000;
pub const BLUR_RADIUS: u32 = 16;
pub const SEED: u64 = 0x5EED;
pub enum Scene { Rects, Blur, PixelBuffer }
pub struct Rect { /* same layout as shaders/rects.wgsl; Pod, PartialEq, Debug */ }
pub fn rects(count: usize, width: u32, height: u32, seed: u64) -> Vec<Rect>;
// stats.rs
pub enum Verdict { Faster, Slower, Inconclusive }
pub fn median(values: &[f64]) -> f64;
pub fn classify(ours_ms: &[f64], theirs_ms: &[f64]) -> Verdict;
// ours.rs (Ours) and baseline.rs (Baseline), each with:
pub fn new(scene: Scene, width: u32, height: u32) -> Result<Self, Box<dyn std::error::Error>>;
pub fn render(&mut self, rects: &[Rect]) -> Result<(), Box<dyn std::error::Error>>;
pub fn snapshot(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>>; // last frame as RGBA
```

A frame of each scene:
- `rects`: upload the instances, draw into `Rgba8Unorm`, copy the pixels to CPU memory.
- `blur`: the same draw, then `blur_x` and `blur_y` at radius 16, then copy the blurred pixels.
- `pixel-buffer`: draw into a `CVPixelBuffer` with no CPU copy. The baseline renders to `Bgra8Unorm`, reads back and copies the rows into the pixel buffer, as Rust Motion does today.

The baseline is `wgpu` 22 on `Backends::METAL`, `HighPerformance`, default limits, with the same WGSL files, instances through `Queue::write_buffer`, and readback with `map_async` and `Maintain::Wait` (rows padded to 256 bytes).

- [ ] **Step 1: Configure the example**

```toml
# add to [dev-dependencies]
pollster = "1"
wgpu = "22"

[[example]]
name = "gate"
path = "examples/gate/main.rs"
test = true
```

- [ ] **Step 2: Write the failing tests** (`stats.rs` and `scenes.rs`)

```rust
assert_eq!(classify(&[1.0, 1.1, 1.05], &[2.0, 2.1, 2.05]), Verdict::Faster);
assert_eq!(classify(&[2.0, 2.1, 2.05], &[1.0, 1.1, 1.05]), Verdict::Slower);
assert_eq!(classify(&[1.0; 3], &[1.04; 3]), Verdict::Inconclusive);
assert_eq!(classify(&[1.0; 3], &[1.06; 3]), Verdict::Faster);
assert_eq!(classify(&[1.0; 2], &[2.0; 2]), Verdict::Inconclusive);
assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
assert_eq!(rects(10, 1920, 1080, 1), rects(10, 1920, 1080, 1));
assert_ne!(rects(10, 1920, 1080, 1), rects(10, 1920, 1080, 2));
```

- [ ] **Step 3: Run** `cargo test --example gate`. Expected: compile error.

- [ ] **Step 4: Implement**

- `classify`: `Faster` needs at least 3 rounds on each side and `min(theirs) > max(ours) * 1.05`; `Slower` is the mirror; otherwise `Inconclusive` (the rule of Rust Motion's `gpu_profile`).
- `rects`: a seeded xorshift. Sides of 8 to 200 px at 1920 wide, scaled with the width; alpha 0.3 to 1.0; radius 0 to 32 px, scaled the same way.
- `main.rs`: flags `--resolutions` (`720p`, `1080p`, `4k`, `8k`; default `1080p,4k,8k`), `--scenes` (`rects,blur,pixel-buffer`), `--rounds` (5), `--frames` (60, halved at 8k). For each case, one frame from each backend must match within a mean absolute difference of 2.0, or the run fails. Then one warm-up round each, and `rounds` rounds that alternate which goes first; a round's value is milliseconds per frame over `frames` renders. Print Markdown: macOS version, chip, memory, commit and `wgpu` version, then `scene | resolution | ours ms, median (min-max) | wgpu ms, median (min-max) | wgpu/ours | verdict`.
- Off macOS, `main` says the gate runs on macOS and exits with an error. `scenes` and `stats` build everywhere.

- [ ] **Step 5: Run** `cargo test --example gate` (all pass), then `MTL_DEBUG_LAYER=1 cargo run --example gate -- --resolutions 720p --rounds 1 --frames 2`. Expected: the table, and no validation error.

- [ ] **Step 6: Add the smoke run to `ci.yml`**

```yaml
      - name: Gate smoke run
        if: runner.os == 'macOS'
        run: cargo run --locked --example gate -- --resolutions 720p --rounds 1 --frames 2
```

- [ ] **Step 7: Commit** `feat(gate): compare with wgpu 22`

### Task 7: Run and record the gate

**Files:**
- Create: `docs/performance/<run date>-metal-gate.md`
- Modify: `README.md`

- [ ] **Step 1:** On an Apple Silicon Mac on mains power, with no other GPU load and without `MTL_DEBUG_LAYER`, run `cargo run --release --locked --example gate` twice.
- [ ] **Step 2:** Write the report: the command, both tables, the environment and the verdict for each case. State that `wgpu` can import an `IOSurface` through `wgpu-hal`, but Rust Motion does not, which is why the pixel-buffer baseline copies.
- [ ] **Step 3:** State whether the gate of the design passed (faster by more than the run-to-run spread, or something the `wgpu` path cannot do). The maintainer decides whether stage 2 starts.
- [ ] **Step 4:** Point the README status at the report. Commit `docs(performance): record the Metal gate run`.
