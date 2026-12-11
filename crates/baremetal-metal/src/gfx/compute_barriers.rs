//! Scope selection and frame counts for barriers emitted by the pass encoder.

use super::Order;
use super::pass_heaps::{EncoderHeaps, SealedHeaps};
use crate::backend::{BarrierBefore, ComputeBackend, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use crate::resources::Pass;
use baremetal_core::switches;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBarrierScope, MTLComputeCommandEncoder};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DependencyMode {
    Off,
    Verify,
    Elide,
}

pub(super) fn dependency_mode() -> DependencyMode {
    static MODE: OnceLock<DependencyMode> = OnceLock::new();
    *MODE.get_or_init(|| match switches::COMPUTE_DEP_BARRIERS.var().as_deref() {
        Ok("0") | Ok("off") | Ok("") => DependencyMode::Off,
        Ok("verify") => DependencyMode::Verify,
        _ => DependencyMode::Elide,
    })
}

pub(super) fn exact_hazard_mode() -> DependencyMode {
    static MODE: OnceLock<DependencyMode> = OnceLock::new();
    *MODE.get_or_init(|| match switches::COMPUTE_EXACT_HAZARDS.var().as_deref() {
        Ok("0") | Ok("off") | Ok("") => DependencyMode::Off,
        Ok("verify") => DependencyMode::Verify,
        _ => DependencyMode::Elide,
    })
}

pub fn track_compute_hazards() -> bool {
    frame_time::enabled()
        || exact_hazard_mode() != DependencyMode::Off
        || dependency_mode() != DependencyMode::Off
}

/// Resolves all bounded buffer-view accesses (`ranges`, `root_heap_views`, and `indirect`/`count`
/// arguments) of `d` to canonical backing spans, returning `None` if any access cannot be proven.
pub(super) fn resolve_dispatch_buffer_spans<const SEALED: bool>(
    metal: &Metal,
    sealed: &[SealedHeaps],
    d: &Dispatch<'_, Metal>,
    command_index: usize,
    require_buffer_only: bool,
    mut record: impl FnMut(u64, u64, bool),
) -> Option<()> {
    let access = d.heap_access;
    if !access.ranges_complete
        || (require_buffer_only && !access.buffer_only)
        || !d.pipeline.2
        || access.ranges.iter().any(|r| r.start > r.end)
    {
        return None;
    }
    let roots = d.root_heap_views.as_deref()?;
    let slots = access
        .ranges
        .iter()
        .filter(|r| !r.pool_pairs)
        .flat_map(|r| (r.start..r.end).map(|index| (index, r.writes)));
    let heap = EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, command_index).0[0];
    for (index, writes) in slots.chain(roots.iter().copied()) {
        let heap = heap.filter(|h| index < h.count())?;
        let [gpu, texture, metadata] = heap.argument_words(index);
        let size = u64::from(metadata as u32);
        if gpu != 0 {
            if texture == 0 && metadata > u64::from(u32::MAX) {
                return None;
            }
            if size != 0 {
                let span = metal.compute_pool_ranges.resolve(gpu, size)?;
                record(span.start, span.end, writes);
            }
        } else if texture == 0 && metadata != 0 {
            return None;
        }
    }
    for (buffer, at, len) in d
        .indirect
        .map(|(b, at)| (b, at, 12))
        .into_iter()
        .chain(d.count.map(|(b, at, _)| (b, at, 4)))
    {
        let span = metal
            .compute_pool_ranges
            .resolve(metal.gpu_address(buffer, at), len)?;
        record(span.start, span.end, false);
    }
    Some(())
}

#[derive(Clone, Copy)]
pub(super) enum Mode {
    Off,
    Narrow,
    Verify,
}

pub(super) struct ComputeBarriers {
    enabled: bool,
    mode: Mode,
    narrow: Vec<bool>,
}

impl ComputeBarriers {
    pub(super) fn new(
        mode: Mode,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore, usize)],
        enabled: bool,
    ) -> Self {
        let mut narrow = Vec::new();
        if enabled && !matches!(mode, Mode::Off) && !active.is_empty() {
            narrow.resize(active.len(), false);
            let mut unflushed_tex_write = false;
            let mut unflushed_tex_read = false;
            let mut prev_wave_typed = false;
            let mut start = 0;
            while start < active.len() {
                let mut end = start + 1;
                while end < active.len() && !active[end].1.is_set() {
                    end += 1;
                }
                let wave_writes_tex = active[start..end]
                    .iter()
                    .any(|(d, _, _)| !d.heap_access.buffer_only && d.heap_access.writes_textures);
                let wave_typed_buf = active[start..end]
                    .iter()
                    .any(|(d, _, _)| !d.heap_access.buffer_only && d.heap_access.reads_typed_buffers);
                let wave_reads_tex = active[start..end]
                    .iter()
                    .any(|(d, _, _)| !d.heap_access.buffer_only || d.heap_access.writes_textures);
                let need_textures = prev_wave_typed
                    || wave_typed_buf
                    || (unflushed_tex_write && wave_reads_tex)
                    || (unflushed_tex_read && wave_writes_tex);
                if start > 0 && active[start].1.is_set() {
                    narrow[start] = !need_textures;
                    if need_textures {
                        unflushed_tex_write = false;
                        unflushed_tex_read = false;
                    }
                }
                unflushed_tex_write |= wave_writes_tex;
                unflushed_tex_read |= wave_reads_tex;
                prev_wave_typed = wave_typed_buf;
                start = end;
            }
        }
        Self {
            enabled,
            mode,
            narrow,
        }
    }

    pub(super) fn boundary(recorded: BarrierBefore, before: bool, enabled: bool) -> BarrierBefore {
        if !before {
            return BarrierBefore::None;
        }
        if enabled {
            let metric = match recorded {
                BarrierBefore::None => Metric::ComputeBarriersSynthetic,
                BarrierBefore::Title => Metric::ComputeBarriersTitle,
                BarrierBefore::Required => Metric::ComputeBarriersList,
            };
            frame_time::count(metric, 1);
        }
        if recorded.is_set() {
            recorded
        } else {
            BarrierBefore::Required
        }
    }

    fn for_boundary(mode: Mode, enabled: bool, buffer_only: bool) -> (MTLBarrierScope, bool) {
        // Gates use only buffers. Requiring both adjacent waves around a barrier to use only
        // buffers also covers reads before later writes and aliases through texture views.
        let scope = if enabled && buffer_only && matches!(mode, Mode::Narrow) {
            MTLBarrierScope::Buffers
        } else {
            MTLBarrierScope::Buffers | MTLBarrierScope::Textures
        };
        let verify_diff = enabled && buffer_only && matches!(mode, Mode::Verify);
        (scope, verify_diff)
    }

    pub(super) fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        index: usize,
        before: bool,
    ) {
        if self.enabled && before {
            let buffer_only = self.narrow.get(index).copied().unwrap_or(false);
            let (scope, _) = Self::for_boundary(self.mode, true, buffer_only);
            encoder.memoryBarrierWithScope(scope);
        }
    }

    pub(super) fn record_dispatch(&self, index: usize, before: bool) {
        if !frame_time::enabled() {
            return;
        }
        frame_time::count(Metric::Dispatches, 1);
        frame_time::count(Metric::ComputeDispatches, 1);
        if self.enabled && before {
            let buffer_only = self.narrow.get(index).copied().unwrap_or(false);
            let (scope, verify_diff) = Self::for_boundary(self.mode, true, buffer_only);
            let metric = if scope.contains(MTLBarrierScope::Textures) {
                Metric::ComputeBarriersFull
            } else {
                Metric::ComputeBarriersBuffers
            };
            frame_time::count(metric, 1);
            if verify_diff {
                frame_time::count(Metric::ComputeBarriersVerifyDiff, 1);
            }
        }
    }
}

pub(super) fn order_before_pass(
    order: Option<&Order<'_>>,
    pass: &Pass<'_, Metal>,
    wave_has_render: &mut bool,
) -> bool {
    let isolated = super::isolates_encoder_wave(pass);
    let (barrier, metric) = match pass {
        Pass::Compute(d) => (
            d.first().is_some_and(|x| x.barrier_before.is_set()),
            Some(Metric::ComputeBarrierPassBoundaries),
        ),
        // Consecutive render passes already order draws to the same target.
        Pass::Render(_) if *wave_has_render => (true, None),
        Pass::Render(rp) => (rp.barrier_before, Some(Metric::RenderBarrierPassBoundaries)),
        Pass::Blit(_) | Pass::ClearColorRects { .. } | Pass::Ambient(_) | Pass::Upscale(_) => (false, None),
    };
    if let Some(order) = order
        && (isolated || barrier)
    {
        let cuts_wave = order.barrier();
        *wave_has_render = false;
        if cuts_wave && let Some(metric) = metric {
            frame_time::count(metric, 1);
        }
    }
    isolated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{HeapAccess, HeapRange, Heaps, RootArgs};
    use crate::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
    use objc2_foundation::NSString;
    use objc2_metal::{MTLBuffer, MTLDevice, MTLLibrary};

    fn noop_pipeline(metal: &Metal) -> crate::metal::Pipeline {
        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>
                     using namespace metal;
                     kernel void noop() {}",
                ),
                None,
            )
            .unwrap();
        crate::metal::Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(
                    &library
                        .newFunctionWithName(&NSString::from_str("noop"))
                        .unwrap(),
                )
                .unwrap(),
            None,
            true,
        )
    }

    #[test]
    fn barrier_scope_requires_buffer_only_wave_pair_and_opt_in() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        let scope = |mode, buffer_only| ComputeBarriers::for_boundary(mode, true, buffer_only);
        assert_eq!(scope(Mode::Off, true), (full, false));
        assert_eq!(scope(Mode::Narrow, false), (full, false));
        assert_eq!(scope(Mode::Narrow, true), (MTLBarrierScope::Buffers, false));
        assert_eq!(scope(Mode::Verify, true), (full, true));
        assert_eq!(scope(Mode::Verify, false), (full, false));
    }

    #[test]
    fn per_wave_narrow_barriers_protect_adjacent_texture_waves() {
        let Ok(metal) = Metal::new() else { return };
        let pso = noop_pipeline(&metal);
        let mk = |buffer_only| Dispatch {
            pipeline: &pso,
            root: RootArgs::default(),
            resources: vec![],
            heaps: Heaps::default(),
            heap_access: HeapAccess {
                buffer_only,
                ..HeapAccess::default()
            },
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        // Wave 0: [buf, tex] (not buf-only)
        // Wave 1 (barrier at 2): [buf] -> boundary 2 needs full (wave 0 touched tex)
        // Wave 2 (barrier at 3): [buf] -> boundary 3 is narrow (wave 1 and wave 2 are buf-only)
        // Wave 3 (barrier at 4): [tex] -> boundary 4 needs full (wave 3 touches tex)
        let d_buf = mk(true);
        let d_tex = mk(false);
        let active = [
            (&d_buf, BarrierBefore::None, 0),
            (&d_tex, BarrierBefore::None, 1),
            (&d_buf, BarrierBefore::Required, 2),
            (&d_buf, BarrierBefore::Title, 3),
            (&d_tex, BarrierBefore::Required, 4),
        ];
        let barriers = ComputeBarriers::new(Mode::Narrow, &active, true);
        assert_eq!(barriers.narrow, vec![false, false, false, true, false]);
    }

    #[test]
    fn resolve_dispatch_buffer_spans_handles_typed_buffers_and_read_only_textures() {
        use crate::mem::{Region, page_size};
        let Ok(metal) = Metal::new() else { return };
        let region = Region::new(4 * page_size(), None).unwrap();
        let buf = metal.wrap_title_memory(region.ptr, region.len).unwrap();
        let gpu = buf.buf.gpuAddress();
        if gpu == 0 {
            return;
        }
        let end = gpu + region.len as u64;
        let base = region.ptr as u64;
        metal.compute_pool_ranges.insert_test(gpu, end, base);

        let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
        // SAFETY: title pointer lies within `region`.
        let ptr = unsafe { region.ptr.add(0x100c) };
        assert!(metal.write_typed_buffer(&heap, 0, &buf, ptr, 64, Format::R32Uint, true));
        let tex = metal.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4)).unwrap();
        metal.write_texture(&heap, 1, &tex, 0.5);

        let pso = noop_pipeline(&metal);
        let ranges = [
            HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false },
            HeapRange { start: 1, end: 2, writes: false, fragment: false, pool_pairs: false },
        ];
        let d = Dispatch {
            pipeline: &pso,
            root: RootArgs::default(),
            resources: vec![],
            heaps: Heaps { resource: Some(&heap), sampler: None },
            heap_access: HeapAccess {
                all_stages: 0,
                all_buffer_stages: 0,
                all_writes: false,
                ranges: &ranges,
                ranges_complete: true,
                buffer_only: false,
                writes_textures: true,
                reads_typed_buffers: true,
                root_title_buffers: false,
            },
            root_heap_views: Some(vec![]),
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        assert!(resolve_dispatch_buffer_spans::<false>(&metal, &[], &d, 0, true, |_, _, _| {}).is_none());
        let mut spans = Vec::new();
        assert!(resolve_dispatch_buffer_spans::<false>(&metal, &[], &d, 0, false, |s, e, w| spans.push((s, e, w))).is_some());
        let expect_start = base + 0x100c;
        assert_eq!(spans, vec![(expect_start, expect_start + 64, true)]);
    }

    #[test]
    fn dataflow_narrows_read_only_textures_and_flushes_writes_before_reads() {
        let Ok(metal) = Metal::new() else { return };
        let pso = noop_pipeline(&metal);
        let mk = |buffer_only, writes_textures, reads_typed_buffers| Dispatch {
            pipeline: &pso,
            root: RootArgs::default(),
            resources: vec![],
            heaps: Heaps::default(),
            heap_access: HeapAccess {
                buffer_only,
                writes_textures,
                reads_typed_buffers,
                ..HeapAccess::default()
            },
            root_heap_views: None,
            groups: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            indirect: None,
            count: None,
            barrier_before: BarrierBefore::None,
        };
        let d_buf = mk(true, false, false);
        let d_tex_ro = mk(false, false, false);
        let d_tex_rw = mk(false, true, false);
        let d_typed = mk(false, false, true);

        // Read-only texture waves and pure buffer waves never need a texture barrier.
        let ro_only = [
            (&d_tex_ro, BarrierBefore::None, 0),
            (&d_tex_ro, BarrierBefore::Title, 1),
            (&d_buf, BarrierBefore::Title, 2),
            (&d_tex_ro, BarrierBefore::Title, 3),
        ];
        assert_eq!(
            ComputeBarriers::new(Mode::Narrow, &ro_only, true).narrow,
            vec![false, true, true, true]
        );

        // Texture write flushes lazily before the next texture read/write, not at pure-buffer waves.
        let deferred_raw = [
            (&d_tex_rw, BarrierBefore::None, 0),
            (&d_buf, BarrierBefore::Title, 1),
            (&d_tex_ro, BarrierBefore::Title, 2),
            (&d_tex_ro, BarrierBefore::Title, 3),
        ];
        assert_eq!(
            ComputeBarriers::new(Mode::Narrow, &deferred_raw, true).narrow,
            vec![false, true, false, true]
        );

        // Texture read before later texture write preserves WAR synchronization.
        let war = [
            (&d_tex_ro, BarrierBefore::None, 0),
            (&d_buf, BarrierBefore::Title, 1),
            (&d_tex_rw, BarrierBefore::Title, 2),
        ];
        assert_eq!(
            ComputeBarriers::new(Mode::Narrow, &war, true).narrow,
            vec![false, true, false]
        );

        // Typed buffers (`kind == 10`) stay shielded against adjacent buffer writes.
        let typed = [
            (&d_buf, BarrierBefore::None, 0),
            (&d_typed, BarrierBefore::Title, 1),
            (&d_buf, BarrierBefore::Title, 2),
        ];
        assert_eq!(
            ComputeBarriers::new(Mode::Narrow, &typed, true).narrow,
            vec![false, false, false]
        );
    }
}
