//! Synthetic compute boundaries from the buffer-hazard tracker (#681).

use super::compute_barriers::{ComputeBarriers, DependencyMode, exact_hazard_mode, resolve_dispatch_buffer_spans};
use super::pass_heaps::{EncoderHeaps, SealedHeaps};
use crate::backend::{BarrierBefore, Dispatch};
use crate::frame_time::{self, Metric};
use crate::metal::Metal;
use objc2_metal::MTLBuffer;
use std::collections::HashMap;

const RAW: u16 = 1 << 0;
const WAW: u16 = 1 << 1;
const WAR: u16 = 1 << 2;
const IDENTICAL: u16 = 1 << 3;
const PARTIAL: u16 = 1 << 4;
const WHOLE_BUFFER: u16 = 1 << 5;
const HEAP_UNKNOWN: u16 = 1 << 6;
const ALL_WRITES: u16 = 1 << 7;
const RAW_BINDLESS: u16 = 1 << 8;
const SAME_PIPELINE: u16 = 1 << 9;
const COVERED_SYNTHETIC: u16 = 1 << 10;
const COVERED_TITLE: u16 = 1 << 11;
const EXACT: u16 = 1 << 12;
const CONSERVATIVE: u16 = 1 << 13;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Access {
    start: u64,
    end: u64,
    writes: bool,
    pool_pairs: bool,
}

impl Access {
    #[inline]
    fn conflicts_with(self, next: Self, waw_free: bool) -> bool {
        let writes = if waw_free {
            self.writes != next.writes
        } else {
            self.writes || next.writes
        };
        writes && self.start < next.end && next.start < self.end
    }

    fn conflicts(self, next: Self) -> bool {
        self.conflicts_with(next, false)
    }

    fn classify(self, next: Self) -> u16 {
        if !self.conflicts(next) {
            return 0;
        }
        let hazard = match (self.writes, next.writes) {
            (true, true) => WAW,
            (true, false) => RAW,
            _ => WAR,
        };
        let shape = if self.start == next.start && self.end == next.end {
            IDENTICAL
        } else {
            PARTIAL
        };
        let broad = if self.pool_pairs || next.pool_pairs {
            WHOLE_BUFFER | CONSERVATIVE
        } else {
            0
        };
        hazard | shape | broad
    }
}

fn conflicts_with(prior: &[Access], next: &[Access], waw_free: bool) -> bool {
    next.iter()
        .any(|n| prior.iter().any(|p| p.conflicts_with(*n, waw_free)))
}

fn legacy_accesses<const SEALED: bool>(
    d: &Dispatch<'_, Metal>,
    sealed: &[SealedHeaps],
    command_index: usize,
    out: &mut Vec<Access>,
) {
    let Some(heap) = EncoderHeaps::for_command::<SEALED>(&d.heaps, sealed, command_index).0[0] else {
        return;
    };
    let entries = heap.buffer().contents().as_ptr().cast::<[u64; 3]>();
    for range in d.heap_access.ranges {
        for index in range.start..range.end.min(heap.count()) {
            // SAFETY: the slot is in the live heap and the title/lease excludes writes during encode.
            let [start, _, metadata] = unsafe { entries.add(index).read_volatile() };
            let size = u64::from(metadata as u32);
            if start != 0 && size != 0 {
                out.push(Access {
                    start,
                    end: start.saturating_add(size),
                    writes: range.writes,
                    pool_pairs: range.pool_pairs,
                });
            }
        }
    }
}

#[derive(Default)]
struct Wave {
    spans: Vec<Access>,
    unknown: u16,
}

impl Wave {
    fn add<const SEALED: bool>(
        &mut self,
        metal: &Metal,
        sealed: &[SealedHeaps],
        d: &Dispatch<'_, Metal>,
        command_index: usize,
    ) {
        let access = d.heap_access;
        if access.root_title_buffers && !d.resources.is_empty() {
            self.unknown |= WHOLE_BUFFER;
        }
        if access.all_writes {
            self.unknown |= ALL_WRITES;
        }
        if access.all_buffer_stages != 0 {
            self.unknown |= RAW_BINDLESS;
        }
        if resolve_dispatch_buffer_spans::<SEALED>(
            metal,
            sealed,
            d,
            command_index,
            false,
            |start, end, writes| {
                self.spans.push(Access {
                    start,
                    end,
                    writes,
                    pool_pairs: false,
                });
            },
        )
        .is_none()
        {
            self.unknown |= HEAP_UNKNOWN;
        }
    }

    fn can_join_with(&self, next: &Self, waw_free: bool) -> bool {
        self.unknown == 0
            && next.unknown == 0
            && !conflicts_with(&self.spans, &next.spans, waw_free)
    }
}

pub(super) fn plan<'d, 'r, const SEALED: bool>(
    metal: &Metal,
    dispatches: &'d [Dispatch<'r, Metal>],
    sealed: &[SealedHeaps],
    buffer_barriers: bool,
    enabled: bool,
) -> Vec<(&'d Dispatch<'r, Metal>, BarrierBefore, usize)> {
    static SAME_PIPE_FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static WAW_FREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mode = exact_hazard_mode();
    let trace = enabled && buffer_barriers && frame_time::enabled();
    let same_pipe_free = buffer_barriers
        && *SAME_PIPE_FREE
            .get_or_init(|| baremetal_core::switches::COMPUTE_HAZARD_SAME_PIPE_FREE.on());
    let waw_free = buffer_barriers
        && *WAW_FREE.get_or_init(|| baremetal_core::switches::COMPUTE_HAZARD_WAW_FREE.on());
    let mut active: Vec<(&Dispatch<'_, Metal>, BarrierBefore, usize)> =
        Vec::with_capacity(dispatches.len());
    let mut carry = BarrierBefore::None;
    let mut wave = Vec::new();
    let mut next = Vec::new();
    let mut synthetic = Vec::new();
    for (command_index, d) in dispatches.iter().enumerate() {
        carry = carry.max(d.barrier_before);
        if d.indirect.is_none() && d.groups.contains(&0) {
            continue;
        }
        let recorded = std::mem::take(&mut carry);
        let mut barrier = recorded.is_set();
        if buffer_barriers {
            next.clear();
            legacy_accesses::<SEALED>(d, sealed, command_index, &mut next);
            // Bisection aid for #329: skip only hazard barriers between back-to-back dispatches of one pipeline.
            let same_pipe = same_pipe_free
                && active
                    .last()
                    .is_some_and(|(p, _, _)| std::ptr::eq(&*p.pipeline.0, &*d.pipeline.0));
            if !barrier && !same_pipe && conflicts_with(&wave, &next, waw_free) {
                barrier = true;
                if trace || mode != DependencyMode::Off {
                    let mut flags = 0;
                    if trace {
                        for a in &wave {
                            for b in &next {
                                let c = a.classify(*b);
                                if !waw_free || (c & WAW) == 0 {
                                    flags |= c;
                                }
                            }
                        }
                        if active
                            .last()
                            .is_some_and(|(p, _, _)| std::ptr::eq(&*p.pipeline.0, &*d.pipeline.0))
                        {
                            flags |= SAME_PIPELINE;
                        }
                    }
                    synthetic.push((active.len(), flags));
                }
            }
            if barrier {
                wave.clear();
            }
            for &access in &next {
                if !wave.contains(&access) {
                    wave.push(access);
                }
            }
        }
        let before = ComputeBarriers::boundary(recorded, barrier && !active.is_empty(), enabled);
        active.push((d, before, command_index));
    }
    let dropped = plan_waves_with(
        mode,
        &mut active,
        &synthetic,
        trace,
        waw_free,
        |wave, (d, command_index)| {
            wave.add::<SEALED>(metal, sealed, d, command_index);
        },
    );
    if dropped != 0 {
        frame_time::count(Metric::ComputeHazardBarriersDropped, dropped);
    }
    active
}

#[derive(Default)]
struct History {
    covered: HashMap<Access, u16>,
    cover_kinds: u16,
    prior: Wave,
}

impl History {
    fn classify(&self, next: &[Access], unknown: u16, legacy: u16, waw_free: bool) -> u16 {
        let mut flags = legacy | unknown | self.prior.unknown;
        if conflicts_with(&self.prior.spans, next, waw_free) {
            flags |= EXACT;
        }
        if flags & (EXACT | WHOLE_BUFFER | HEAP_UNKNOWN | ALL_WRITES | RAW_BINDLESS) != EXACT {
            flags |= CONSERVATIVE;
        }
        for (span, cover) in &self.covered {
            if flags & self.cover_kinds == self.cover_kinds {
                break;
            }
            if flags & cover != *cover && next.iter().any(|n| span.conflicts_with(*n, waw_free)) {
                flags |= cover;
            }
        }
        flags
    }

    fn advance(&mut self, next: &Wave, before: BarrierBefore, synthetic: bool) {
        let cover = match before {
            BarrierBefore::Title => COVERED_TITLE,
            _ if synthetic => COVERED_SYNTHETIC,
            _ => 0,
        };
        if cover != 0 {
            self.cover_kinds |= cover;
            for span in self.prior.spans.drain(..) {
                *self.covered.entry(span).or_default() |= cover;
            }
        }
        self.prior.spans.clone_from(&next.spans);
        self.prior.unknown = next.unknown;
    }
}

#[cfg(test)]
fn plan_waves<T: Copy>(
    mode: DependencyMode,
    active: &mut [(T, BarrierBefore, usize)],
    synthetic: &[(usize, u16)],
    trace: bool,
    add: impl FnMut(&mut Wave, (T, usize)),
) -> u64 {
    plan_waves_with(mode, active, synthetic, trace, false, add)
}

fn plan_waves_with<T: Copy>(
    mode: DependencyMode,
    active: &mut [(T, BarrierBefore, usize)],
    synthetic: &[(usize, u16)],
    trace: bool,
    waw_free: bool,
    mut add: impl FnMut(&mut Wave, (T, usize)),
) -> u64 {
    if synthetic.is_empty() {
        return 0;
    }
    let mut prior = Wave::default();
    let mut next = Wave::default();
    let mut history = History::default();
    let mut candidates = synthetic.iter().peekable();
    let mut start = 0;
    let mut dropped = 0;
    while start < active.len() {
        let mut end = start + 1;
        while end < active.len() && !active[end].1.is_set() {
            end += 1;
        }
        let candidate = candidates.next_if(|&&(at, _)| at == start);
        add(&mut next, (active[start].0, active[start].2));
        if trace && let Some(&(_, legacy)) = candidate {
            record(history.classify(&next.spans, next.unknown, legacy, waw_free));
        }
        for &(d, _, command_index) in &active[start + 1..end] {
            add(&mut next, (d, command_index));
        }
        if trace {
            history.advance(&next, active[start].1, candidate.is_some());
        }
        if mode != DependencyMode::Off
            && candidate.is_some()
            && prior.can_join_with(&next, waw_free)
        {
            dropped += 1;
            if mode == DependencyMode::Elide {
                active[start].1 = BarrierBefore::None;
            }
            prior.spans.append(&mut next.spans);
        } else {
            std::mem::swap(&mut prior, &mut next);
        }
        next.spans.clear();
        next.unknown = 0;
        start = end;
    }
    dropped
}

fn record(flags: u16) {
    for (flag, metric) in [
        (RAW, Metric::ComputeHazardRaw),
        (WAW, Metric::ComputeHazardWaw),
        (WAR, Metric::ComputeHazardWar),
        (IDENTICAL, Metric::ComputeHazardIdentical),
        (PARTIAL, Metric::ComputeHazardPartial),
        (WHOLE_BUFFER, Metric::ComputeHazardWholeBuffer),
        (HEAP_UNKNOWN, Metric::ComputeHazardHeapUnknown),
        (ALL_WRITES, Metric::ComputeHazardAllWrites),
        (RAW_BINDLESS, Metric::ComputeHazardRawBindless),
        (SAME_PIPELINE, Metric::ComputeHazardSamePipeline),
        (COVERED_SYNTHETIC, Metric::ComputeHazardCoveredSynthetic),
        (COVERED_TITLE, Metric::ComputeHazardCoveredTitle),
        (EXACT, Metric::ComputeHazardExact),
        (CONSERVATIVE, Metric::ComputeHazardConservative),
    ] {
        if flags & flag != 0 {
            frame_time::count(metric, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BarrierBefore::{None, Required, Title};

    fn span(start: u64, end: u64, writes: bool) -> Access {
        Access {
            start,
            end,
            writes,
            pool_pairs: false,
        }
    }

    fn check(
        mode: DependencyMode,
        boundaries: &[BarrierBefore],
        synthetic: &[usize],
        accesses: &[(Access, u16)],
    ) -> (u64, Vec<BarrierBefore>) {
        let mut active: Vec<_> = boundaries
            .iter()
            .copied()
            .enumerate()
            .map(|(i, b)| (i, b, i))
            .collect();
        let synthetic: Vec<_> = synthetic.iter().map(|&index| (index, 0)).collect();
        let dropped = plan_waves(mode, &mut active, &synthetic, false, |wave, (index, _)| {
            let (access, unknown) = accesses[index];
            wave.spans.push(access);
            wave.unknown |= unknown;
        });
        (
            dropped,
            active.into_iter().map(|(_, before, _)| before).collect(),
        )
    }

    #[test]
    fn compute_hazards_keep_329_style_raw_overlap_and_other_write_conflicts() {
        let write = span(100, 160, true);
        let read = span(120, 160, false);
        let baseline = [None, Required];
        for pair in [[write, read], [read, write], [write, write]] {
            assert_eq!(
                check(
                    DependencyMode::Elide,
                    &baseline,
                    &[1],
                    &pair.map(|a| (a, 0))
                ),
                (0, baseline.to_vec())
            );
        }
        assert_eq!(write.classify(read), RAW | PARTIAL);
        assert_eq!(read.classify(write), WAR | PARTIAL);
        assert_eq!(write.classify(write), WAW | IDENTICAL);
        assert_eq!(read.classify(read), 0);
    }

    #[test]
    fn compute_hazards_off_verify_and_elide_use_the_same_baseline() {
        let baseline = [None, Required, Required, Title, Required];
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), 0),
            (span(132, 136, false), 0),
            (span(110, 114, false), 0),
            (span(110, 114, false), 0),
        ];
        assert_eq!(
            check(DependencyMode::Off, &baseline, &[1, 2, 4], &ranges),
            (0, baseline.to_vec())
        );
        assert_eq!(
            check(DependencyMode::Verify, &baseline, &[1, 2, 4], &ranges),
            (2, baseline.to_vec())
        );
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2, 4], &ranges),
            (2, vec![None, None, Required, Title, None])
        );
    }

    #[test]
    fn compute_hazards_check_later_dispatches_and_previously_joined_waves() {
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), 0),
            (span(140, 160, true), 0),
            // An indirect record read by the next wave's batched gate.
            (span(100, 112, false), 0),
        ];
        assert_eq!(
            check(
                DependencyMode::Elide,
                &[None, Required, Required, None],
                &[1, 2],
                &ranges
            ),
            (1, vec![None, None, Required, None])
        );
    }

    #[test]
    fn compute_hazards_keep_unknown_and_required_boundaries() {
        let baseline = [None, Required, Required, Required];
        let ranges = [
            (span(100, 120, true), 0),
            (span(120, 140, true), RAW_BINDLESS),
            (span(140, 160, true), 0),
            (span(160, 180, true), 0),
        ];
        assert_eq!(
            check(DependencyMode::Elide, &baseline, &[1, 2], &ranges),
            (0, baseline.to_vec())
        );
    }

    #[test]
    fn compute_hazards_distinguish_pending_and_covered_accesses() {
        let wave = |a| Wave {
            spans: vec![a],
            unknown: 0,
        };
        let mut history = History::default();
        let write = span(100, 120, true);
        let read = span(110, 120, false);
        history.advance(&wave(write), None, false);
        assert_eq!(history.classify(&[read], 0, RAW, false), RAW | EXACT);
        history.advance(&wave(span(120, 140, true)), Title, false);
        assert_eq!(
            history.classify(&[read], 0, RAW, false),
            RAW | COVERED_TITLE | CONSERVATIVE
        );
        history.advance(&wave(write), Required, true);
        assert_eq!(
            history.classify(&[span(120, 140, false)], 0, RAW, false),
            RAW | COVERED_SYNTHETIC | CONSERVATIVE
        );
    }

    #[test]
    fn compute_hazards_waw_free_skips_only_waw_while_preserving_raw_and_war() {
        let write = span(100, 160, true);
        let read = span(120, 160, false);
        assert!(!conflicts_with(&[write], &[write], true));
        assert!(conflicts_with(&[write], &[write], false));
        assert!(conflicts_with(&[write], &[read], true));
        assert!(conflicts_with(&[read], &[write], true));
        assert!(!conflicts_with(&[read], &[read], true));
    }
}
