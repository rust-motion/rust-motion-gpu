//! Metal shader modules and render pipelines.

use std::collections::BTreeMap;
use std::rc::Rc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLCompileOptions, MTLComputePipelineState, MTLDevice,
    MTLFunction, MTLLanguageVersion, MTLLibrary, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState,
};

use crate::metal::device::pixel_format;
use crate::shader::{Binding, BindingKind, EntryPoint, Stage, Translated, translate};
use crate::{Blend, Error, Format};

/// Compiled Metal shader library paired with WGSL reflection metadata.
#[derive(Debug)]
pub struct ShaderModule {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    translated: Translated,
}

impl ShaderModule {
    pub(crate) fn from_wgsl(
        device: &ProtocolObject<dyn MTLDevice>,
        wgsl: &str,
    ) -> Result<Self, Error> {
        let translated = translate(wgsl)?;
        let source = NSString::from_str(&translated.msl);
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|error| Error::Shader(error.localizedDescription().to_string()))?;
        Ok(Self {
            library,
            translated,
        })
    }

    pub(crate) fn entry_point(&self, name: &str, expected: Stage) -> Result<&EntryPoint, Error> {
        let entry = self
            .translated
            .entry_points
            .iter()
            .find(|entry| entry.name == name)
            .ok_or_else(|| Error::Pipeline(format!("entry point `{name}` not found")))?;
        if entry.stage != expected {
            return Err(Error::Pipeline(format!(
                "entry point `{name}` has stage {:?}, expected {expected:?}",
                entry.stage
            )));
        }
        Ok(entry)
    }

    pub(crate) fn function(
        &self,
        entry: &EntryPoint,
    ) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, Error> {
        let msl_name = NSString::from_str(&entry.msl_name);
        self.library.newFunctionWithName(&msl_name).ok_or_else(|| {
            Error::Pipeline(format!(
                "compiled Metal function `{}` for entry point `{}` not found",
                entry.msl_name, entry.name
            ))
        })
    }

    pub(crate) fn sized_bindings(&self) -> &[u32] {
        &self.translated.sized_bindings
    }
}

#[derive(Debug)]
pub(crate) struct RenderPipelineMeta {
    pub target: Format,
    pub bindings: Vec<Binding>,
    pub sized_bindings: Vec<u32>,
}

/// Compiled Metal render pipeline state and its reflected binding requirements.
#[derive(Debug, Clone)]
pub struct RenderPipeline {
    raw: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    meta: Rc<RenderPipelineMeta>,
}

impl RenderPipeline {
    pub(crate) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        module: &ShaderModule,
        vertex: &str,
        fragment: &str,
        target: Format,
        blend: Blend,
    ) -> Result<Self, Error> {
        let vs = module.entry_point(vertex, Stage::Vertex)?;
        let fs = module.entry_point(fragment, Stage::Fragment)?;
        let vs_fn = module.function(vs)?;
        let fs_fn = module.function(fs)?;
        let bindings = merge_bindings(&vs.bindings, &fs.bindings)?;

        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vs_fn));
        descriptor.setFragmentFunction(Some(&fs_fn));
        // SAFETY: Color attachment 0 is always a valid index in `colorAttachments`.
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(pixel_format(target));
        match blend {
            Blend::Replace => attachment.setBlendingEnabled(false),
            Blend::PremultipliedSourceOver => {
                attachment.setBlendingEnabled(true);
                attachment.setRgbBlendOperation(MTLBlendOperation::Add);
                attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
                attachment.setSourceRGBBlendFactor(MTLBlendFactor::One);
                attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
                attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
                attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
            }
        }

        let raw = device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Error::Pipeline(error.localizedDescription().to_string()))?;

        let meta = Rc::new(RenderPipelineMeta {
            target,
            bindings,
            sized_bindings: module.sized_bindings().to_vec(),
        });
        Ok(Self { raw, meta })
    }

    pub(crate) fn raw(&self) -> &Retained<ProtocolObject<dyn MTLRenderPipelineState>> {
        &self.raw
    }

    pub(crate) fn meta(&self) -> &Rc<RenderPipelineMeta> {
        &self.meta
    }
}

#[derive(Debug)]
pub(crate) struct ComputePipelineMeta {
    pub workgroup_size: [u32; 3],
    pub workgroup_memory: Vec<u64>,
    pub bindings: Vec<Binding>,
    pub sized_bindings: Vec<u32>,
}

/// Compiled Metal compute pipeline state and its reflected binding requirements.
#[derive(Debug, Clone)]
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    meta: Rc<ComputePipelineMeta>,
}

impl ComputePipeline {
    pub(crate) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        module: &ShaderModule,
        entry: &str,
    ) -> Result<Self, Error> {
        let ep = module.entry_point(entry, Stage::Compute)?;
        let [wx, wy, wz] = ep.workgroup_size;
        let max = device.maxThreadsPerThreadgroup();
        if wx == 0
            || wy == 0
            || wz == 0
            || wx as usize > max.width
            || wy as usize > max.height
            || wz as usize > max.depth
        {
            return Err(Error::Pipeline(format!(
                "workgroup size ({wx}, {wy}, {wz}) exceeds device limit ({}, {}, {})",
                max.width, max.height, max.depth
            )));
        }

        let needed = ep
            .workgroup_memory
            .iter()
            .fold(0u64, |total, &length| total.saturating_add(length));
        let available = device.maxThreadgroupMemoryLength() as u64;
        if needed > available {
            return Err(Error::Pipeline(format!(
                "workgroup memory of {needed} bytes exceeds the device limit of {available}"
            )));
        }

        let function = module.function(ep)?;
        let raw = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| Error::Pipeline(error.localizedDescription().to_string()))?;

        let total = (wx as usize)
            .checked_mul(wy as usize)
            .and_then(|xy| xy.checked_mul(wz as usize))
            .ok_or_else(|| {
                Error::Pipeline(format!("workgroup size ({wx}, {wy}, {wz}) overflows"))
            })?;
        let max_total = raw.maxTotalThreadsPerThreadgroup();
        if total > max_total {
            return Err(Error::Pipeline(format!(
                "workgroup thread count {total} exceeds pipeline limit {max_total}"
            )));
        }

        let meta = Rc::new(ComputePipelineMeta {
            workgroup_size: ep.workgroup_size,
            workgroup_memory: ep.workgroup_memory.clone(),
            bindings: ep.bindings.clone(),
            sized_bindings: module.sized_bindings().to_vec(),
        });
        Ok(Self { raw, meta })
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }

    pub(crate) fn meta(&self) -> &Rc<ComputePipelineMeta> {
        &self.meta
    }
}

fn merge_bindings(vertex: &[Binding], fragment: &[Binding]) -> Result<Vec<Binding>, Error> {
    let mut merged: BTreeMap<u32, BindingKind> = BTreeMap::new();
    for binding in vertex.iter().chain(fragment.iter()) {
        match merged.get(&binding.slot).copied() {
            None => {
                merged.insert(binding.slot, binding.kind);
            }
            Some(existing) => match (existing, binding.kind) {
                (BindingKind::Buffer { min_size: a }, BindingKind::Buffer { min_size: b }) => {
                    merged.insert(binding.slot, BindingKind::Buffer { min_size: a.max(b) });
                }
                (a, b) if a == b => {}
                (a, b) => {
                    return Err(Error::Pipeline(format!(
                        "conflicting bindings at slot {}: {a:?} vs {b:?}",
                        binding.slot
                    )));
                }
            },
        }
    }
    Ok(merged
        .into_iter()
        .map(|(slot, kind)| Binding { slot, kind })
        .collect())
}
