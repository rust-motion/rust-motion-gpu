# Metal vertical slice gate report (2026-12-23)

Stage 1 gate measurement comparing `rust-motion-gpu` against `wgpu` 22 on Metal, as specified in
[docs/superpowers/specs/2026-12-23-rust-motion-gpu-design.md](../superpowers/specs/2026-12-23-rust-motion-gpu-design.md).

## Environment

- macOS: `27.2.1` (`26B131`)
- Chip: `Apple M4 Pro`
- Memory: `24.0 GiB`
- Power: `AC Power` (`100%; charged`)
- System load (1, 5, 15 minutes): `3.77 7.76 37.66` before run 1, `2.27 6.23 34.07` after run 2. The machine had 24 user sessions, and other GPU load was not ruled out.
- Commit: `a5f2deb`
- Rust: `1.100.0` (`0ef1bc386 2026-11-09`)
- Baseline: `wgpu` 22.1.0 (Metal, `HighPerformance`, default limits)
- Debug validation: `MTL_DEBUG_LAYER` unset
- Inputs: 2000 rounded rectangles per frame (`SEED = 0x5EED`), blur radius 16, 5 rounds, 60 frames per round (30 at 8K), one warm-up round per backend, alternating order each round
- Verdict rule: `faster` or `slower` only when the two min-max ranges are more than 5% apart

## Command

```sh
cargo build --release --locked --example gate
./target/release/examples/gate
./target/release/examples/gate
```

(The plan lists `cargo run --release --locked --example gate` twice; building once first and invoking the release binary twice runs the exact same executable without repeating the build check.)

## Results

### Run 1

| scene | resolution | ours ms, median (min-max) | wgpu ms, median (min-max) | wgpu/ours | verdict |
|---|---|---:|---:|---:|---|
| rects | 1080p | 1.01 (0.70-1.39) | 1.65 (1.65-1.66) | 1.63x | faster |
| rects | 4k | 3.22 (3.13-3.55) | 5.47 (4.64-5.79) | 1.70x | faster |
| rects | 8k | 12.26 (10.94-12.40) | 14.23 (12.94-14.33) | 1.16x | inconclusive |
| blur | 1080p | 3.06 (2.98-3.08) | 3.22 (3.19-3.36) | 1.05x | inconclusive |
| blur | 4k | 11.68 (10.83-14.17) | 11.80 (11.17-13.65) | 1.01x | inconclusive |
| blur | 8k | 45.01 (40.88-66.69) | 41.99 (39.65-42.71) | 0.93x | inconclusive |
| pixel-buffer | 1080p | 0.73 (0.66-0.80) | 1.86 (1.70-2.18) | 2.54x | faster |
| pixel-buffer | 4k | 2.52 (1.69-3.00) | 5.20 (3.57-5.42) | 2.07x | faster |
| pixel-buffer | 8k | 8.70 (8.16-11.93) | 13.97 (13.50-15.63) | 1.61x | faster |

### Run 2

| scene | resolution | ours ms, median (min-max) | wgpu ms, median (min-max) | wgpu/ours | verdict |
|---|---|---:|---:|---:|---|
| rects | 1080p | 0.92 (0.88-0.96) | 1.66 (1.65-1.66) | 1.79x | faster |
| rects | 4k | 3.11 (3.03-4.00) | 4.20 (3.96-5.45) | 1.35x | inconclusive |
| rects | 8k | 11.94 (10.75-27.46) | 15.12 (12.69-19.96) | 1.27x | inconclusive |
| blur | 1080p | 3.02 (2.88-3.19) | 3.22 (3.21-3.22) | 1.06x | inconclusive |
| blur | 4k | 11.05 (10.46-11.49) | 11.23 (10.42-11.71) | 1.02x | inconclusive |
| blur | 8k | 44.84 (43.25-58.35) | 42.56 (37.97-51.27) | 0.95x | inconclusive |
| pixel-buffer | 1080p | 0.77 (0.74-0.78) | 1.75 (1.70-2.34) | 2.26x | faster |
| pixel-buffer | 4k | 1.74 (1.66-3.05) | 3.57 (3.54-6.94) | 2.06x | faster |
| pixel-buffer | 8k | 9.07 (8.03-12.31) | 14.40 (12.91-15.82) | 1.59x | inconclusive |

Every case passed the pre-timing correctness check (mean absolute per-channel difference `<= 2.0`).

## Notes on methodology and caveats

- **Pixel-buffer baseline:** `wgpu` can import an `IOSurface` through `wgpu-hal`, but Rust Motion does not, which is why the `pixel-buffer` baseline renders to `Bgra8Unorm`, reads back, and copies rows into the `CVPixelBuffer`.
- **CPU copy:** In `rects` and `blur`, both backends now end each frame with tightly packed pixels in a reused `Vec<u8>`.
- **Instance buffer allocation (biases against this layer):** `Ours::render` allocates a new Metal buffer for the 96 KiB rectangle slice every frame; `Baseline::render` reuses a single buffer with `Queue::write_buffer`.
- **Spread:** Several cases have one slow round (for example `rects` 8K in run 2), so the min-max rule reports them as `inconclusive`.

## Gate verdict

**Passes for zero-copy output; no measured difference for `blur`.**

- **`pixel-buffer`:** `faster` at 1080p and 4K in both runs, and at 8K in run 1 only (`inconclusive` in run 2). Median ratios were 1.59x-2.54x. The layer also gives zero-copy `IOSurface`-backed `CVPixelBuffer` output, which Rust Motion's current `wgpu` path does not use.
- **`rects`:** `faster` at 1080p in both runs, and at 4K in run 1 only. `inconclusive` at 8K.
- **`blur`:** `inconclusive` at every resolution in both runs. Median ratios were 0.93x-1.06x.

The maintainer decides whether stage 2 (Vulkan) starts now.

## Superseded runs (commit `85f6ccf`)

Two earlier runs are kept for the record. Do not use them to compare the layers:

- the host was heavily loaded (`load averages: 53.42 74.44 69.11`), and
- in `rects` and `blur`, only this layer copied each frame to CPU memory; the baseline mapped its buffer without reading it.

They reported `blur` at 8K as `slower`, which the runs above did not reproduce.

### Run 1 (superseded)

| scene | resolution | ours ms, median (min-max) | wgpu ms, median (min-max) | wgpu/ours | verdict |
|---|---|---:|---:|---:|---|
| rects | 1080p | 1.93 (1.36-2.07) | 3.50 (2.01-3.59) | 1.81x | inconclusive |
| rects | 4k | 7.48 (6.50-8.89) | 7.25 (6.10-7.51) | 0.97x | inconclusive |
| rects | 8k | 24.66 (21.49-28.85) | 19.13 (14.27-22.60) | 0.78x | inconclusive |
| blur | 1080p | 4.42 (3.75-5.35) | 5.16 (3.82-5.89) | 1.17x | inconclusive |
| blur | 4k | 17.62 (16.31-21.53) | 17.29 (14.28-18.11) | 0.98x | inconclusive |
| blur | 8k | 106.01 (87.41-118.26) | 68.84 (60.33-73.51) | 0.65x | slower |
| pixel-buffer | 1080p | 1.74 (1.11-2.59) | 5.45 (3.61-10.37) | 3.14x | faster |
| pixel-buffer | 4k | 2.77 (2.34-4.45) | 9.97 (8.40-19.59) | 3.60x | faster |
| pixel-buffer | 8k | 10.73 (8.09-14.60) | 32.50 (25.12-41.67) | 3.03x | faster |

### Run 2 (superseded)

| scene | resolution | ours ms, median (min-max) | wgpu ms, median (min-max) | wgpu/ours | verdict |
|---|---|---:|---:|---:|---|
| rects | 1080p | 3.67 (1.66-4.74) | 4.96 (3.54-5.97) | 1.35x | inconclusive |
| rects | 4k | 7.08 (5.72-13.29) | 4.80 (4.06-5.51) | 0.68x | inconclusive |
| rects | 8k | 28.20 (19.13-35.15) | 18.28 (12.53-29.65) | 0.65x | inconclusive |
| blur | 1080p | 5.05 (4.22-6.23) | 5.47 (4.45-6.20) | 1.08x | inconclusive |
| blur | 4k | 16.87 (14.86-20.87) | 15.30 (14.63-17.32) | 0.91x | inconclusive |
| blur | 8k | 85.09 (74.70-115.24) | 66.51 (56.43-67.65) | 0.78x | slower |
| pixel-buffer | 1080p | 2.22 (1.26-3.51) | 5.02 (3.74-5.47) | 2.26x | faster |
| pixel-buffer | 4k | 2.35 (1.89-2.53) | 9.75 (5.53-10.43) | 4.15x | faster |
| pixel-buffer | 8k | 12.06 (9.90-13.66) | 26.80 (21.97-30.37) | 2.22x | faster |
