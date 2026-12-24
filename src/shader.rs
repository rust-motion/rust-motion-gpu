//! WGSL parsing, validation, reflection, and translation to MSL.

#![cfg_attr(not(target_os = "macos"), allow(dead_code))] // until the Vulkan backend

use std::collections::BTreeMap;

use naga::back::msl::{
    self, BindTarget, BindingMap, EntryPointResourceMap, EntryPointResources, Options,
    PipelineOptions,
};
use naga::front::wgsl;
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, GlobalVariable, Handle, ImageClass, ImageDimension, ResourceBinding, ScalarKind,
    ShaderStage, StorageAccess, StorageFormat, TypeInner, VectorSize,
};

use crate::{Error, Format};

/// Metal buffer slot carrying the byte lengths of runtime-sized array buffers.
pub(crate) const SIZES_BUFFER_SLOT: u8 = 30;

/// Maximum allowed WGSL `@binding(n)` index (slots 0..=29 are user bindings; 30 is reserved).
const MAX_BINDING_SLOT: u32 = 29;

/// Largest accepted WGSL source, in bytes.
const MAX_SOURCE_LEN: usize = 64 * 1024;

/// Stack reserved per source byte for `naga`, which recurses once per level of the syntax tree.
///
/// The deepest tree per byte is a run of `!`, measured with `naga` 31.0.1 at about 26 KiB a byte
/// unoptimized and 600 bytes a byte optimized. Only the pages the recursion reaches are committed.
const STACK_PER_SOURCE_BYTE: usize = if cfg!(debug_assertions) {
    32 * 1024
} else {
    1024
};

/// Stack reserved for translation regardless of the source length.
const BASE_STACK: usize = 16 << 20;

/// Translated MSL source together with reflection data required for binding checks.
#[derive(Debug)]
pub(crate) struct Translated {
    pub msl: String,
    pub entry_points: Vec<EntryPoint>,
    /// Binding slots of all global buffers ending in a runtime array, in declaration order.
    ///
    /// Matches the `u32` field order of MSL's `_mslBufferSizes` struct at [`SIZES_BUFFER_SLOT`].
    pub sized_bindings: Vec<u32>,
}

/// Reflected entry point metadata.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct EntryPoint {
    pub name: String,
    pub msl_name: String,
    pub stage: Stage,
    pub workgroup_size: [u32; 3],
    /// Byte length of each `var<workgroup>` the entry point uses, rounded up to 16, in the order
    /// of the MSL `[[threadgroup(n)]]` indices.
    pub workgroup_memory: Vec<u64>,
    /// Resource bindings used by this entry point, sorted by `slot`.
    pub bindings: Vec<Binding>,
}

/// Supported shader stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    Vertex,
    Fragment,
    Compute,
}

/// Reflected resource binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Binding {
    pub slot: u32,
    pub kind: BindingKind,
}

/// Reflected kind of a resource binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindingKind {
    Buffer { min_size: u64 },
    Texture,
    StorageTexture { format: Format },
}

/// Parses, validates, reflects, and translates a WGSL module to MSL 2.4.
///
/// Scene shaders are untrusted, and a deep syntax tree overflows the stack, which aborts the
/// process. So the source length is capped and the work runs on a thread sized for that length.
pub(crate) fn translate(source: &str) -> Result<Translated, Error> {
    if source.len() > MAX_SOURCE_LEN {
        return Err(Error::Shader(format!(
            "source is {} bytes; the limit is {MAX_SOURCE_LEN}",
            source.len()
        )));
    }
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("wgsl-translate".into())
            .stack_size(BASE_STACK + source.len() * STACK_PER_SOURCE_BYTE)
            .spawn_scoped(scope, || translate_on_this_thread(source))
            .map_err(|error| {
                Error::Shader(format!("could not start the translation thread: {error}"))
            })?
            .join()
            .unwrap_or_else(|_| Err(Error::Shader("the shader compiler panicked".into())))
    })
}

fn translate_on_this_thread(source: &str) -> Result<Translated, Error> {
    let module =
        wgsl::parse_str(source).map_err(|error| Error::Shader(error.emit_to_string(source)))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&module)
        .map_err(|error| Error::Shader(error.emit_to_string(source)))?;

    if !module.overrides.is_empty() {
        return Err(Error::Shader(
            "pipeline-overridable `override` constants are not supported".into(),
        ));
    }

    let mut global_bindings: BTreeMap<Handle<GlobalVariable>, (ResourceBinding, Binding, bool)> =
        BTreeMap::new();
    let mut sized_bindings = Vec::new();

    for (handle, var) in module.global_variables.iter() {
        let Some((resource_binding, binding, mutable)) = classify_global(&module, var)? else {
            continue;
        };
        if module.types[var.ty]
            .inner
            .needs_host_buffer_byte_size(&module.types)
        {
            sized_bindings.push(binding.slot);
        }
        global_bindings.insert(handle, (resource_binding, binding, mutable));
    }

    let mut per_entry_point_map = EntryPointResourceMap::new();
    let mut reflected_entries = Vec::with_capacity(module.entry_points.len());

    for (index, entry_point) in module.entry_points.iter().enumerate() {
        let stage = match entry_point.stage {
            ShaderStage::Vertex => Stage::Vertex,
            ShaderStage::Fragment => Stage::Fragment,
            ShaderStage::Compute => Stage::Compute,
            other => {
                return Err(Error::Shader(format!(
                    "unsupported shader stage {other:?} for entry point `{}`",
                    entry_point.name
                )));
            }
        };

        let entry_info = info.get_entry_point(index);
        let mut resources = BindingMap::new();
        let mut bindings = Vec::new();

        for (&handle, &(resource_binding, binding, mutable)) in &global_bindings {
            if entry_info[handle].is_empty() {
                continue;
            }
            let slot = u8::try_from(binding.slot).map_err(|_| {
                Error::Shader(format!(
                    "@binding({}) exceeds supported range 0..={MAX_BINDING_SLOT}",
                    binding.slot
                ))
            })?;
            let target = match binding.kind {
                BindingKind::Buffer { .. } => BindTarget {
                    buffer: Some(slot),
                    mutable,
                    ..BindTarget::default()
                },
                BindingKind::Texture | BindingKind::StorageTexture { .. } => BindTarget {
                    texture: Some(slot),
                    mutable,
                    ..BindTarget::default()
                },
            };
            resources.insert(resource_binding, target);
            bindings.push(binding);
        }
        bindings.sort_by_key(|binding| binding.slot);

        // `naga` declares these as `threadgroup` arguments in global order, without indices.
        let workgroup_memory: Vec<u64> = module
            .global_variables
            .iter()
            .filter(|&(handle, var)| {
                var.space == AddressSpace::WorkGroup && !entry_info[handle].is_empty()
            })
            .map(|(_, var)| {
                let size = module.types[var.ty].inner.size(module.to_ctx());
                u64::from(size).next_multiple_of(16)
            })
            .collect();

        per_entry_point_map.insert(
            entry_point.name.clone(),
            EntryPointResources {
                resources,
                immediates_buffer: None,
                sizes_buffer: Some(SIZES_BUFFER_SLOT),
            },
        );

        reflected_entries.push((
            entry_point.name.clone(),
            stage,
            entry_point.workgroup_size,
            workgroup_memory,
            bindings,
        ));
    }

    let options = Options {
        lang_version: (2, 4),
        per_entry_point_map,
        fake_missing_bindings: false,
        bounds_check_policies: BoundsCheckPolicies {
            index: BoundsCheckPolicy::Restrict,
            buffer: BoundsCheckPolicy::Restrict,
            image_load: BoundsCheckPolicy::Restrict,
            binding_array: BoundsCheckPolicy::Restrict,
        },
        ..Options::default()
    };

    let (msl, translation_info) =
        msl::write_string(&module, &info, &options, &PipelineOptions::default())
            .map_err(|error| Error::Shader(error.to_string()))?;

    let mut entry_points = Vec::with_capacity(reflected_entries.len());
    for (name_result, (name, stage, workgroup_size, workgroup_memory, bindings)) in translation_info
        .entry_point_names
        .into_iter()
        .zip(reflected_entries)
    {
        let msl_name = name_result.map_err(|error| {
            Error::Shader(format!("entry point `{name}` failed translation: {error}"))
        })?;
        entry_points.push(EntryPoint {
            name,
            msl_name,
            stage,
            workgroup_size,
            workgroup_memory,
            bindings,
        });
    }

    Ok(Translated {
        msl,
        entry_points,
        sized_bindings,
    })
}

fn classify_global(
    module: &naga::Module,
    var: &GlobalVariable,
) -> Result<Option<(ResourceBinding, Binding, bool)>, Error> {
    let mutable = matches!(
        var.space,
        AddressSpace::Storage { access } if access.contains(StorageAccess::STORE)
    );
    let ty = &module.types[var.ty].inner;

    let is_resource = matches!(
        var.space,
        AddressSpace::Uniform | AddressSpace::Storage { .. } | AddressSpace::Handle
    );
    if !is_resource {
        return Ok(None);
    }

    let Some(resource_binding) = var.binding else {
        return Err(Error::Shader(format!(
            "resource global {:?} is missing @group/@binding",
            var.name
        )));
    };

    if resource_binding.group != 0 {
        return Err(Error::Shader(format!(
            "only @group(0) is supported, got @group({})",
            resource_binding.group
        )));
    }
    if resource_binding.binding > MAX_BINDING_SLOT {
        return Err(Error::Shader(format!(
            "@binding({}) is unsupported; maximum is {MAX_BINDING_SLOT}",
            resource_binding.binding
        )));
    }

    let kind = match var.space {
        AddressSpace::Uniform | AddressSpace::Storage { .. } => {
            if matches!(ty, TypeInner::BindingArray { .. }) {
                return Err(Error::Shader(
                    "binding_array resources are not supported".into(),
                ));
            }
            let min_size = match *ty {
                // WGSL gives a `vec3` 12 bytes, but the MSL type it becomes takes 16.
                TypeInner::Vector {
                    size: VectorSize::Tri,
                    scalar,
                } => 4 * u64::from(scalar.width),
                _ => u64::from(ty.size(module.to_ctx())),
            };
            BindingKind::Buffer { min_size }
        }
        AddressSpace::Handle => match *ty {
            TypeInner::Sampler { .. } => {
                return Err(Error::Shader("sampler bindings are not supported".into()));
            }
            TypeInner::BindingArray { .. } => {
                return Err(Error::Shader(
                    "binding_array resources are not supported".into(),
                ));
            }
            TypeInner::Image {
                dim: ImageDimension::D2,
                arrayed: false,
                class:
                    ImageClass::Sampled {
                        kind: ScalarKind::Float,
                        multi: false,
                    },
            } => BindingKind::Texture,
            TypeInner::Image {
                dim: ImageDimension::D2,
                arrayed: false,
                class: ImageClass::Storage { format, .. },
            } => {
                let format = match format {
                    StorageFormat::Rgba8Unorm => Format::Rgba8Unorm,
                    StorageFormat::Bgra8Unorm => Format::Bgra8Unorm,
                    other => {
                        return Err(Error::Shader(format!(
                            "unsupported storage texture format {other:?}"
                        )));
                    }
                };
                BindingKind::StorageTexture { format }
            }
            ref other => {
                return Err(Error::Shader(format!(
                    "unsupported texture or handle type {other:?}"
                )));
            }
        },
        _ => unreachable!("is_resource already filtered address spaces"),
    };

    Ok(Some((
        resource_binding,
        Binding {
            slot: resource_binding.binding,
            kind,
        },
        mutable,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECTS: &str = include_str!("../shaders/rects.wgsl");
    const BLUR: &str = include_str!("../shaders/blur.wgsl");
    const WRAPPER: &str = include_str!("../tests/fixtures/rust_motion_wrapper.wgsl");

    fn entry<'a>(t: &'a Translated, name: &str) -> &'a EntryPoint {
        t.entry_points.iter().find(|e| e.name == name).unwrap()
    }

    fn buffer(slot: u32, min_size: u64) -> Binding {
        Binding {
            slot,
            kind: BindingKind::Buffer { min_size },
        }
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
            assert_eq!(
                e.bindings,
                [
                    Binding {
                        slot: 0,
                        kind: BindingKind::Texture,
                    },
                    Binding {
                        slot: 1,
                        kind: BindingKind::StorageTexture {
                            format: Format::Rgba8Unorm,
                        },
                    },
                    buffer(2, 16),
                ]
            );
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
        let Err(Error::Shader(message)) = translate(source) else {
            panic!("expected a shader error");
        };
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
            (
                "@group(1) @binding(0) var<uniform> u: vec4<f32>;
                 @fragment fn f() -> @location(0) vec4<f32> { return u; }",
                "@group(0)",
            ),
            (
                "@group(0) @binding(30) var<uniform> u: vec4<f32>;
                 @fragment fn f() -> @location(0) vec4<f32> { return u; }",
                "@binding",
            ),
            (
                "@group(0) @binding(0) var t: texture_2d<f32>;
                 @group(0) @binding(1) var s: sampler;
                 @fragment fn f() -> @location(0) vec4<f32> { return textureSample(t, s, vec2<f32>(0.0)); }",
                "sampler",
            ),
        ];
        for (source, needle) in cases {
            let Err(Error::Shader(message)) = translate(source) else {
                panic!("accepted: {source}");
            };
            assert!(message.contains(needle), "{message}");
        }
    }

    /// Translates on a thread with the small default stack, as a renderer worker would.
    fn translate_on_small_stack(source: String) -> Result<(), Error> {
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || translate(&source).map(drop))
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn deeply_nested_sources_do_not_overflow_the_stack() {
        let shapes = [
            format!("let a = x{};", "+x".repeat(1_000)),
            format!("if x > 0.0 {{}}{}", " else if x > 0.0 {}".repeat(300)),
            format!("let b = {}(x > 0.0);", "!".repeat(2_000)),
        ];
        for body in shapes {
            let source = format!(
                "@fragment fn f(@location(0) x: f32) -> @location(0) vec4<f32> {{ {body} return vec4<f32>(x); }}"
            );
            translate_on_small_stack(source).unwrap();
        }
    }

    #[test]
    fn oversized_sources_are_shader_errors() {
        let source = format!("//{}\n{WRAPPER}", "x".repeat(64 * 1024));
        let Err(Error::Shader(message)) = translate(&source) else {
            panic!("expected a shader error");
        };
        assert!(message.contains("bytes"), "{message}");
    }

    #[test]
    fn a_vec3_uniform_needs_the_size_metal_gives_it() {
        let t = translate(
            "@group(0) @binding(0) var<uniform> u: vec3<f32>;
             @fragment fn f() -> @location(0) vec4<f32> { return vec4<f32>(u, 1.0); }",
        )
        .unwrap();
        assert_eq!(entry(&t, "f").bindings, [buffer(0, 16)]);
    }
}
