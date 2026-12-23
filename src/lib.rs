//! A narrow GPU layer for the [Rust Motion] renderer.
//!
//! The crate is meant to replace `wgpu` in Rust Motion: Metal first, then Vulkan, with WGSL
//! shaders translated by `naga`. It is not a general-purpose graphics API.
//!
//! Nothing is implemented yet. The scope and the gates between stages are recorded in
//! `docs/superpowers/specs/`.
//!
//! [Rust Motion]: https://github.com/rust-motion/rust-motion
