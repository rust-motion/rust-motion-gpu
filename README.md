# rust-motion-gpu

A narrow GPU layer for the [Rust Motion](https://github.com/rust-motion/rust-motion) renderer.

> **Status: early development.** Nothing is usable yet. Rust Motion still renders with `wgpu`
> and its CPU reference renderer.

## Scope

- Only what the Rust Motion renderer needs: offscreen render and compute passes, buffers,
  textures, readback, and zero-copy hand-off to the platform video encoder.
- Metal first, then Vulkan for Linux and Windows.
- WGSL shaders, translated with `naga`.

It is not a general-purpose graphics API and not a `wgpu`-compatible API.

The design, and the gates between its stages, are in
[docs/superpowers/specs/2026-12-23-rust-motion-gpu-design.md](docs/superpowers/specs/2026-12-23-rust-motion-gpu-design.md).

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE) or the
[MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
