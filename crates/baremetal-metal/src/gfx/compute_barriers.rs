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
    mut record: impl FnMut(u64, u64, bool),
) -> Option<()> {
    let access = d.heap_access;
    if !access.ranges_complete
        || !access.buffer_only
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
        let [gpu, texture, size] = heap.argument_words(index);
        if texture != 0 || size > u64::from(u32::MAX) {
            return None;
        }
        if size != 0 {
            let span = metal.compute_pool_ranges.resolve(gpu, size)?;
            record(span.start, span.end, writes);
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
    scope: MTLBarrierScope,
    verify_diff: bool,
}

impl ComputeBarriers {
    pub(super) fn new(
        mode: Mode,
        active: &[(&Dispatch<'_, Metal>, BarrierBefore, usize)],
        enabled: bool,
    ) -> Self {
        let buffer_only = enabled
            && !matches!(mode, Mode::Off)
            && active.iter().all(|(d, _, _)| d.heap_access.buffer_only);
        Self::for_pass(mode, enabled, buffer_only)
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

    fn for_pass(mode: Mode, enabled: bool, buffer_only: bool) -> Self {
        // Gates use only buffers. Requiring the entire encoder to use only buffers
        // also covers reads before later writes and aliases through texture views.
        Self {
            enabled,
            scope: if buffer_only && matches!(mode, Mode::Narrow) {
                MTLBarrierScope::Buffers
            } else {
                MTLBarrierScope::Buffers | MTLBarrierScope::Textures
            },
            verify_diff: buffer_only && matches!(mode, Mode::Verify),
        }
    }

    pub(super) fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        before: bool,
    ) {
        if self.enabled && before {
            encoder.memoryBarrierWithScope(self.scope);
        }
    }

    pub(super) fn record_dispatch(&self, before: bool) {
        if !frame_time::enabled() {
            return;
        }
        frame_time::count(Metric::Dispatches, 1);
        frame_time::count(Metric::ComputeDispatches, 1);
        if self.enabled && before {
            let metric = if self.scope.contains(MTLBarrierScope::Textures) {
                Metric::ComputeBarriersFull
            } else {
                Metric::ComputeBarriersBuffers
            };
            frame_time::count(metric, 1);
            if self.verify_diff {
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

    #[test]
    fn barrier_scope_requires_buffer_only_pass_and_opt_in() {
        let full = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        let scope = |mode, buffer_only| ComputeBarriers::for_pass(mode, true, buffer_only);
        assert_eq!(scope(Mode::Off, true).scope, full);
        assert_eq!(scope(Mode::Narrow, false).scope, full);
        assert_eq!(scope(Mode::Narrow, true).scope, MTLBarrierScope::Buffers);
        let verify = scope(Mode::Verify, true);
        assert_eq!(verify.scope, full);
        assert!(verify.verify_diff);
        assert!(!scope(Mode::Verify, false).verify_diff);
    }
}
