//! Clean tables: a bound table's records cannot have changed when the host
//! knows they were not written. Within one submission the scan's own marks say
//! so, kept as sorted disjoint intervals so overlapping tables read only the rest.
//! Across submissions, `BAREMETAL_DESC_SITES` (#536) adds the record-time
//! write announces of the title's instrumented store sites
//! (`baremetal_core::desc_writes`): a table marked with the write generations
//! of its span stays clean while they hold, and a device-side write, a mapping
//! or resource change, or a released heap drops it again. Without the
//! announces, plain title stores give no notification, so the entries stay
//! within one submission and the next rescans as before.
use std::cell::{Cell, RefCell, RefMut};
use crate::native::FxMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dependencies {
    pub memory: u64,
    pub resources: u64,
    pub spans: u64,
}

pub(super) type Table = (u64, *const (), usize, usize); // title address, heap identity, first, end

#[derive(Default)]
pub(super) struct Written {
    pub records: Vec<[u8; 12]>,
    pub keys: Vec<usize>,
}

/// The entries of one heap found clean under one set of dependencies: sorted, disjoint, merged
/// `[start, end)` ranges. Using a flat `Vec` avoids `BTreeMap` node and scratch `Vec` allocations
/// across thousands of checks per frame. A mark under other dependencies replaces them.
#[derive(Default)]
struct Clean {
    dependencies: Option<Dependencies>,
    ranges: Vec<(usize, usize)>,
    written: Option<FxMap<(usize, usize), Written>>,
}

/// Compact resource version dependency list for across-submission clean marks: avoids heap
/// allocation when a table references `<= 4` distinct registered resources.
#[derive(Clone, Debug)]
pub(super) enum ResDeps {
    Inline { len: u8, items: [(usize, u64); 4] },
    Many(Box<[(usize, u64)]>),
}

impl ResDeps {
    pub fn from_slice(slice: &[(usize, u64)]) -> Self {
        if slice.len() <= 4 {
            let mut items = [(0usize, 0u64); 4];
            items[..slice.len()].copy_from_slice(slice);
            Self::Inline { len: slice.len() as u8, items }
        } else {
            Self::Many(slice.into())
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[(usize, u64)] {
        match self {
            Self::Inline { len, items } => &items[..usize::from(*len)],
            Self::Many(items) => items,
        }
    }
}

/// A clean mark that survives submissions: what it was scanned under (#536).
#[derive(Clone, Debug)]
struct Across {
    dependencies: Dependencies,
    /// Resource versions referenced by slots inside the span when `pending_mirror` had no
    /// entries in range and every stamped entry either needed no host resource (`fixed_null` /
    /// `no_resources`) or carried a single `(key, version)`. `None` falls back to requiring the
    /// global `dependencies.resources` epoch.
    res_deps: Option<ResDeps>,
    /// Minimum pool generation of `mem_followed` stamps in this table (`u64::MAX` when all slots
    /// have `fixed_null` or `no_memory`). `None` falls back to exact `dependencies.memory`.
    mem_floor: Option<u64>,
    marked: u64,
    writes: super::desc_sites::SpanGens,
}

type HeapKey = (*const (), usize, usize);

const MIN_BUCKET_LEVEL: u8 = 4; // 16 slots
const MAX_BUCKET_LEVEL: u8 = 30; // 2^30 slots; level 31 holds larger spans

#[inline]
fn level_of(first: usize, end: usize) -> u8 {
    let width = end - first;
    if width > (1usize << MAX_BUCKET_LEVEL) {
        31
    } else {
        (width.next_power_of_two().trailing_zeros() as u8).clamp(MIN_BUCKET_LEVEL, MAX_BUCKET_LEVEL)
    }
}

#[inline]
fn bucket_range(lvl: u8, first: usize, end: usize) -> (usize, usize) {
    if lvl == 31 {
        (0, 0)
    } else {
        (first >> lvl, (end - 1) >> lvl)
    }
}

#[derive(Default)]
struct AcrossHeap {
    tables: FxMap<HeapKey, Across>,
    active_levels: u32,
    level_counts: [u32; 32],
    buckets: FxMap<(u8, usize), Vec<HeapKey>>,
}

impl AcrossHeap {
    fn insert(&mut self, key: HeapKey, value: Across) {
        if self.tables.insert(key, value).is_some() {
            return;
        }
        let lvl = level_of(key.1, key.2);
        self.active_levels |= 1u32 << lvl;
        self.level_counts[lvl as usize] += 1;
        let (b0, b1) = bucket_range(lvl, key.1, key.2);
        self.buckets.entry((lvl, b0)).or_default().push(key);
        if b1 != b0 {
            self.buckets.entry((lvl, b1)).or_default().push(key);
        }
    }

    fn remove_bucket_key(&mut self, lvl: u8, bucket: usize, key: HeapKey) {
        let Some(entries) = self.buckets.get_mut(&(lvl, bucket)) else {
            return;
        };
        if let Some(pos) = entries.iter().position(|&k| k == key) {
            entries.swap_remove(pos);
        }
        if entries.is_empty() {
            self.buckets.remove(&(lvl, bucket));
        }
    }

    fn remove(&mut self, key: HeapKey) {
        if self.tables.remove(&key).is_none() {
            return;
        }
        let lvl = level_of(key.1, key.2);
        let (b0, b1) = bucket_range(lvl, key.1, key.2);
        self.remove_bucket_key(lvl, b0, key);
        if b1 != b0 {
            self.remove_bucket_key(lvl, b1, key);
        }
        self.level_counts[lvl as usize] -= 1;
        if self.level_counts[lvl as usize] == 0 {
            self.active_levels &= !(1u32 << lvl);
        }
    }

    fn invalidate(&mut self, first: usize, end: usize) {
        let mut mask = self.active_levels;
        let mut to_remove: Option<Vec<HeapKey>> = None;
        while mask != 0 {
            let lvl = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            let (b0, b1) = bucket_range(lvl, first, end);
            if b1 - b0 + 1 > self.tables.len() {
                if let Some(ref mut v) = to_remove {
                    v.clear();
                }
                for &k @ (_, a, b) in self.tables.keys() {
                    if !(end <= a || b <= first) {
                        to_remove.get_or_insert_with(Vec::new).push(k);
                    }
                }
                if let Some(keys) = to_remove {
                    for key in keys {
                        self.remove(key);
                    }
                }
                return;
            }
            for b in b0..=b1 {
                if let Some(keys) = self.buckets.get(&(lvl, b)) {
                    for &k @ (_, a, b_end) in keys {
                        if !(end <= a || b_end <= first) {
                            to_remove.get_or_insert_with(Vec::new).push(k);
                        }
                    }
                }
            }
        }
        if let Some(keys) = to_remove {
            for key in keys {
                self.remove(key);
            }
        }
    }
}

#[derive(Default)]
struct AcrossStore {
    heaps: FxMap<u64, AcrossHeap>,
}

impl AcrossStore {
    fn get(&self, (heap, id, first, end): Table) -> Option<&Across> {
        self.heaps.get(&heap)?.tables.get(&(id, first, end))
    }

    fn get_mut(&mut self, (heap, id, first, end): Table) -> Option<&mut Across> {
        self.heaps.get_mut(&heap)?.tables.get_mut(&(id, first, end))
    }

    fn insert(&mut self, (heap, id, first, end): Table, value: Across) {
        self.heaps.entry(heap).or_default().insert((id, first, end), value);
    }

    fn invalidate(&mut self, heap: u64, first: usize, end: usize) {
        if first >= end {
            return;
        }
        if first == 0 && end == usize::MAX {
            self.heaps.remove(&heap);
            return;
        }
        let Some(entry) = self.heaps.get_mut(&heap) else {
            return;
        };
        entry.invalidate(first, end);
        if entry.tables.is_empty() {
            self.heaps.remove(&heap);
        }
    }

    fn prune_expired(&mut self, submission: u64) {
        self.heaps.retain(|_, entry| {
            let expired: Vec<HeapKey> = entry
                .tables
                .iter()
                .filter(|(_, a)| submission.saturating_sub(a.marked) >= super::desc_sites::RESCAN_EVERY)
                .map(|(&k, _)| k)
                .collect();
            for key in expired {
                entry.remove(key);
            }
            !entry.tables.is_empty()
        });
    }
}

#[derive(Default)]
pub(super) struct CleanTables {
    active: Cell<bool>,
    entries: RefCell<FxMap<(u64, *const ()), Clean>>,
    scratch: RefCell<Vec<(usize, usize)>>,
    across: RefCell<AcrossStore>,
    submissions: Cell<u64>,
    skips: Cell<bool>,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.entries.borrow_mut().clear();
    }
}

impl CleanTables {
    #[inline]
    pub fn has_across_heap(&self, heap: u64) -> bool {
        self.across.borrow().heaps.contains_key(&heap)
    }

    #[inline]
    pub fn needs_invalidate(&self, heap: u64) -> bool {
        self.active.get() || self.has_across_heap(heap)
    }

    pub fn begin(&self, enabled: bool, skips_scans: bool) -> Preparation<'_> {
        self.entries.borrow_mut().clear();
        self.active.set(enabled);
        self.skips.set(skips_scans);
        let sub = self.submissions.get() + 1;
        self.submissions.set(sub);
        if sub % super::desc_sites::RESCAN_EVERY == 0 {
            self.across.borrow_mut().prune_expired(sub);
        }
        Preparation(self)
    }

    #[cfg(test)]
    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        self.gaps(table, dependencies).is_empty()
    }

    /// The parts of `table` not known clean under `dependencies`, in order. Give the vector back
    /// to [`Self::recycle`] when done.
    pub fn gaps(&self, table: Table, dependencies: Dependencies) -> Vec<(usize, usize)> {
        self.gaps_with(table, dependencies, None, |_| 0)
    }

    pub fn has_across(&self, table: Table) -> bool {
        self.skips.get() && self.across.borrow().get(table).is_some()
    }

    /// Like [`Self::gaps`], allowing across-submission marks to validate their exact resource
    /// versions even when unrelated resources bump `dependencies.resources`, and survive unrelated
    /// pool-table changes once `follow_title_pages` and `refresh_spans` have caught up (`followed_min`).
    pub fn gaps_with(
        &self,
        table: Table,
        dependencies: Dependencies,
        followed_min: Option<u64>,
        res_version: impl FnMut(usize) -> u64,
    ) -> Vec<(usize, usize)> {
        self.gaps_with_step(table, dependencies, followed_min, 0, res_version)
    }

    /// Like [`Self::gaps_with`], also returning only the dirty chunk sub-ranges when an
    /// across-submission mark (`Across`) still satisfies all non-write dependencies and `step > 0`.
    pub fn gaps_with_step(
        &self,
        table @ (heap, id, first, end): Table,
        dependencies: Dependencies,
        followed_min: Option<u64>,
        step: usize,
        mut res_version: impl FnMut(usize) -> u64,
    ) -> Vec<(usize, usize)> {
        let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
        gaps.clear();
        if first >= end {
            return gaps;
        }
        if !self.active.get() {
            gaps.push((first, end));
            return gaps;
        }
        let across_hit = if self.skips.get() {
            self.across.borrow().get(table).and_then(|a| {
                let valid = self.submissions.get().saturating_sub(a.marked)
                    < super::desc_sites::RESCAN_EVERY
                    && a.dependencies.spans == dependencies.spans
                    && (a.dependencies.memory == dependencies.memory
                        || (a.mem_floor.is_some()
                            && followed_min.is_some_and(|min| a.mem_floor.unwrap_or(0) >= min)))
                    && (a.dependencies.resources == dependencies.resources
                        || a.res_deps.as_ref().is_some_and(|deps| {
                            deps.as_slice()
                                .iter()
                                .all(|&(k, v)| v != 0 && res_version(k) == v)
                        }));
                if !valid {
                    return None;
                }
                if a.writes.current() {
                    Some(true)
                } else if step > 0 {
                    a.writes.dirty_slot_ranges(first, end, step, &mut gaps);
                    Some(gaps.is_empty())
                } else {
                    None
                }
            })
        } else {
            None
        };
        if across_hit == Some(true) {
            return gaps;
        }
        let entries = self.entries.borrow();
        let clean = entries.get(&(heap, id)).filter(|c| c.dependencies == Some(dependencies));
        if across_hit == Some(false) {
            if let Some(clean) = clean {
                subtract_clean_ranges(&mut gaps, &clean.ranges);
            }
            return gaps;
        }
        let Some(clean) = clean else {
            gaps.push((first, end));
            return gaps;
        };
        let mut from = first;
        let idx = clean.ranges.partition_point(|&(a, _)| a <= first).saturating_sub(1);
        for &(a, b) in &clean.ranges[idx..] {
            if from >= end || a >= end {
                break;
            }
            if b <= from {
                continue;
            }
            if a > from {
                gaps.push((from, a.min(end)));
            }
            from = from.max(b);
        }
        if from < end {
            gaps.push((from, end));
        }
        gaps
    }

    pub fn recycle(&self, gaps: Vec<(usize, usize)>) {
        *self.scratch.borrow_mut() = gaps;
    }

    pub fn mark(
        &self,
        table: Table,
        dependencies: Dependencies,
        writes: Option<super::desc_sites::SpanGens>,
    ) {
        self.mark_with_resources(table, dependencies, writes, None, None);
    }

    pub fn mark_with_resources(
        &self,
        table @ (heap, id, first, end): Table,
        dependencies: Dependencies,
        writes: Option<super::desc_sites::SpanGens>,
        res_deps: Option<ResDeps>,
        mem_floor: Option<u64>,
    ) {
        if !self.active.get() || first >= end {
            return;
        }
        let mut entries = self.entries.borrow_mut();
        let clean = entries.entry((heap, id)).or_default();
        if clean.dependencies != Some(dependencies) {
            clean.ranges.clear();
            clean.written = None;
            clean.dependencies = Some(dependencies);
        }
        let (mut a, mut b) = (first, end);
        let start = clean.ranges.partition_point(|&(_, e)| e < a);
        let mut stop = start;
        while stop < clean.ranges.len() && clean.ranges[stop].0 <= b {
            a = a.min(clean.ranges[stop].0);
            b = b.max(clean.ranges[stop].1);
            stop += 1;
        }
        if start < stop {
            clean.ranges.splice(start..stop, std::iter::once((a, b)));
        } else {
            clean.ranges.insert(start, (a, b));
        }
        if let Some(writes) = writes {
            self.across.borrow_mut().insert(
                table,
                Across {
                    dependencies,
                    res_deps,
                    mem_floor,
                    marked: self.submissions.get(),
                    writes,
                },
            );
        }
    }

    /// Incrementally repairs an existing [`Across`] entry whose chunk writes changed since last
    /// scan, preserving `marked` so `RESCAN_EVERY` continues to force periodic full audits.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_across(
        &self,
        table: Table,
        dependencies: Dependencies,
        followed_min: Option<u64>,
        writes: super::desc_sites::SpanGens,
        extra_res_deps: Option<ResDeps>,
        extra_mem_floor: Option<u64>,
        mut res_version: impl FnMut(usize) -> u64,
    ) {
        if !self.skips.get() {
            return;
        }
        let mut store = self.across.borrow_mut();
        let Some(a) = store.get_mut(table) else {
            return;
        };
        let valid = self.submissions.get().saturating_sub(a.marked) < super::desc_sites::RESCAN_EVERY
            && a.dependencies.spans == dependencies.spans
            && (a.dependencies.memory == dependencies.memory
                || (a.mem_floor.is_some()
                    && followed_min.is_some_and(|min| a.mem_floor.unwrap_or(0) >= min)))
            && (a.dependencies.resources == dependencies.resources
                || a.res_deps.as_ref().is_some_and(|deps| {
                    deps.as_slice()
                        .iter()
                        .all(|&(k, v)| v != 0 && res_version(k) == v)
                }));
        if !valid {
            return;
        }
        a.writes = writes;
        a.mem_floor = match (a.mem_floor, extra_mem_floor) {
            (Some(old), Some(new)) => Some(old.min(new)),
            _ => None,
        };
        a.res_deps = match (&a.res_deps, extra_res_deps) {
            (Some(old), Some(extra)) => Some(merge_res_deps(old.as_slice(), extra.as_slice())),
            _ => None,
        };
    }

    /// The table's surviving clean mark's write generations (`BAREMETAL_DESC_SITES=check`, #536).
    pub fn across_gens(&self, table: Table) -> Option<super::desc_sites::SpanGens> {
        self.across.borrow().get(table).map(|a| a.writes.clone())
    }

    pub(super) fn written(
        &self,
        (heap, id, first, end): Table,
        dependencies: Dependencies,
    ) -> Option<RefMut<'_, Written>> {
        if !self.active.get() || first >= end {
            return None;
        }
        RefMut::filter_map(self.entries.borrow_mut(), |entries| {
            let clean = entries.get_mut(&(heap, id))?;
            if clean.dependencies != Some(dependencies) {
                return None;
            }
            let idx = clean.ranges.partition_point(|&(a, _)| a <= first);
            let covered = idx > 0 && clean.ranges[idx - 1].1 >= end;
            if !covered {
                return None;
            }
            Some(
                clean
                    .written
                    .get_or_insert_with(FxMap::default)
                    .entry((first, end))
                    .or_default(),
            )
        })
        .ok()
    }

    pub fn invalidate(&self, heap: u64, first: usize, end: usize) {
        self.across.borrow_mut().invalidate(heap, first, end);
        if !self.active.get() {
            return;
        }
        let mut entries = self.entries.borrow_mut();
        for (&(h, _), clean) in entries.iter_mut() {
            if h != heap {
                continue;
            }
            if let Some(written) = &mut clean.written {
                written.retain(|&(a, b), _| end <= a || b <= first);
            }
            if clean.ranges.is_empty() {
                continue;
            }
            let start = clean.ranges.partition_point(|&(_, e)| e <= first);
            let mut stop = start;
            let mut left = None;
            let mut right = None;
            while stop < clean.ranges.len() && clean.ranges[stop].0 < end {
                let (s, e) = clean.ranges[stop];
                if s < first && left.is_none() {
                    left = Some((s, first));
                }
                if end < e {
                    right = Some((end, e));
                }
                stop += 1;
            }
            if start < stop {
                let pieces = left.into_iter().chain(right);
                clean.ranges.splice(start..stop, pieces);
            }
        }
    }
}

fn subtract_clean_ranges(gaps: &mut Vec<(usize, usize)>, clean: &[(usize, usize)]) {
    if gaps.is_empty() || clean.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(gaps.len());
    let mut ci = 0usize;
    for &(mut a, b) in gaps.iter() {
        while ci < clean.len() && clean[ci].1 <= a {
            ci += 1;
        }
        while ci < clean.len() && clean[ci].0 < b {
            let (ca, cb) = clean[ci];
            if ca > a {
                out.push((a, ca));
            }
            if cb >= b {
                a = b;
                break;
            }
            a = cb;
            ci += 1;
        }
        if a < b {
            out.push((a, b));
        }
    }
    *gaps = out;
}

fn merge_res_deps(old: &[(usize, u64)], extra: &[(usize, u64)]) -> ResDeps {
    if extra.is_empty() {
        return ResDeps::from_slice(old);
    }
    if old.is_empty() {
        return ResDeps::from_slice(extra);
    }
    let mut merged = Vec::with_capacity(old.len() + extra.len());
    merged.extend_from_slice(old);
    merged.extend_from_slice(extra);
    merged.sort_unstable_by_key(|&(k, _)| k);
    merged.dedup_by_key(|&mut (k, _)| k);
    ResDeps::from_slice(&merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_dependencies_and_overlapping_writes() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        clean.mark(table, deps, None);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true, false);
            clean.mark(table, deps, None);
            assert!(clean.contains(table, deps));
            assert!(!clean.contains((100, heap, 4, 17), deps));
            assert!(!clean.contains((101, heap, 4, 16), deps));
            assert!(!clean.contains((100, std::ptr::null(), 4, 16), deps));
            for changed in [Dependencies { memory: 2, ..deps }, Dependencies { resources: 3, ..deps }, Dependencies { spans: 4, ..deps }] {
                assert!(!clean.contains(table, changed));
            }
            for range in [(100, 0, 4), (100, 16, 20), (101, 4, 16)] {
                clean.invalidate(range.0, range.1, range.2);
                assert!(clean.contains(table, deps));
            }
            for range in [(3, 5), (15, 17), (5, 6), (0, 20)] {
                clean.mark(table, deps, None);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps, None);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true, false);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn overlapping_tables_leave_only_the_unread_part() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let _scope = clean.begin(true, false);
        assert_eq!(clean.gaps((7, heap, 10, 26), deps), [(10, 26)]);
        clean.mark((7, heap, 10, 26), deps, None);
        assert_eq!(clean.gaps((7, heap, 14, 30), deps), [(26, 30)]);
        assert_eq!(clean.gaps((7, heap, 4, 12), deps), [(4, 10)]);
        assert_eq!(clean.gaps((7, heap, 4, 40), deps), [(4, 10), (26, 40)]);
        assert!(clean.gaps((7, heap, 12, 20), deps).is_empty());
        assert_eq!(clean.gaps((8, heap, 12, 20), deps), [(12, 20)]);
        clean.mark((7, heap, 30, 40), deps, None);
        clean.mark((7, heap, 26, 30), deps, None);
        assert!(clean.gaps((7, heap, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert_eq!(clean.gaps((7, heap, 10, 40), deps), [(20, 22)]);
        assert!(clean.gaps((7, heap, 10, 20), deps).is_empty() && clean.gaps((7, heap, 22, 40), deps).is_empty());
        let other = Dependencies { spans: 4, ..deps };
        assert_eq!(clean.gaps((7, heap, 10, 12), other), [(10, 12)]);
        clean.mark((7, heap, 10, 12), other, None);
        assert_eq!(clean.gaps((7, heap, 10, 40), deps), [(10, 40)], "marks under other dependencies replace the old");
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false, false);
        let deps = Dependencies { memory: 1, resources: 1, spans: 1 };
        clean.mark((1, std::ptr::dangling::<()>(), 0, 16), deps, None);
        assert!(!clean.contains((1, std::ptr::dangling::<()>(), 0, 16), deps));
    }

    #[test]
    fn a_mark_survives_submissions_while_its_generations_hold() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (0x600_0000, heap, 0, 64);
        let range = baremetal_core::desc_writes::register(0x600_0000, 0x600_0000 + 8 * 4096)
            .expect("a free slot");
        let writes =
            super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
        {
            let _begin = clean.begin(true, true);
            clean.mark(table, deps, Some(writes));
        }
        // The next submission: still clean while nothing announced itself...
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps));
        }
        // ...a write into the span ends that, and a scan under it re-marks.
        baremetal_core::desc_writes::note_range((0x600_0000 + 32) as usize, 32);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
            // The re-read sees the announce against the mark it carries.
            let now =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            assert_eq!(
                clean
                    .across_gens(table)
                    .as_ref()
                    .map(|marked| now.announced_since(marked)),
                Some(1)
            );
            let re_read =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            clean.mark(table, deps, Some(re_read));
        }
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps));
        }
        // `check` scans even a table whose generations hold.
        {
            let _begin = clean.begin(true, false);
            assert!(!clean.contains(table, deps));
        }
        // A device-side write between submissions drops the mark.
        clean.invalidate(0x600_0000, 2, 3);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
        }
        // A mark holds at most RESCAN_EVERY submissions: rescan again.
        {
            let _begin = clean.begin(true, true);
            let fresh =
                super::super::desc_sites::SpanGens::new(Some(range), 0, 64, 32).expect("inside");
            clean.mark(table, deps, Some(fresh));
        }
        for _ in 1..super::super::desc_sites::RESCAN_EVERY {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(table, deps), "clean until the rescan bound");
        }
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps), "the rescan bound reached");
        }
        baremetal_core::desc_writes::unregister(range, 0x600_0000);
    }

    #[test]
    fn a_mark_without_generations_stays_within_one_submission() {
        let clean = CleanTables::default();
        let deps = Dependencies {
            memory: 1,
            resources: 2,
            spans: 3,
        };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        {
            let _begin = clean.begin(true, true);
            clean.mark(table, deps, None);
            assert!(clean.contains(table, deps));
        }
        // No generations to prove the span unchanged: the next submission rescans.
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(table, deps));
        }
    }

    #[test]
    fn across_buckets_handle_boundary_spans_wide_invalidates_and_expiry() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let range = baremetal_core::desc_writes::register(0x700_0000, 0x700_0000 + 256 * 4096)
            .expect("a free slot");
        let writes = |a, b| super::super::desc_sites::SpanGens::new(Some(range), a, b, 32).expect("inside");

        let boundary = (0x700_0000, heap, 12, 20);
        let wide = (0x700_0000, heap, 100, 200);
        let expired = (0x700_0000, heap, 300, 308);
        {
            let _begin = clean.begin(true, true);
            clean.mark(boundary, deps, Some(writes(12, 20)));
            clean.mark(wide, deps, Some(writes(100, 200)));
            clean.mark(expired, deps, Some(writes(300, 308)));
        }

        // Non-overlapping single-slot invalidation preserves every table cleanly.
        clean.invalidate(0x700_0000, 11, 12);
        clean.invalidate(0x700_0000, 20, 21);
        {
            let _begin = clean.begin(true, true);
            assert!(clean.contains(boundary, deps));
            assert!(clean.contains(wide, deps));
        }

        // Single-slot invalidation inside the second bucket of `boundary` drops only `boundary`.
        clean.invalidate(0x700_0000, 17, 18);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(boundary, deps));
            assert!(clean.contains(wide, deps));
        }

        // Wide partial invalidation overlapping `wide` drops `wide` and keeps `expired`.
        clean.invalidate(0x700_0000, 50, 150);
        {
            let _begin = clean.begin(true, true);
            assert!(!clean.contains(wide, deps));
            assert!(clean.contains(expired, deps));
        }

        // Advancing cleanly across a periodic RESCAN_EVERY sweep prunes expired marks.
        for _ in 0..(2 * super::super::desc_sites::RESCAN_EVERY) {
            let _begin = clean.begin(true, true);
        }
        assert!(clean.across.borrow().heaps.is_empty());
        baremetal_core::desc_writes::unregister(range, 0x700_0000);
    }

    #[test]
    fn across_mark_survives_unrelated_resource_changes_and_drops_when_referenced_resource_moves() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 10, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let range = baremetal_core::desc_writes::register(0x800_0000, 0x800_0000 + 8 * 4096)
            .expect("a free slot");
        let writes = || super::super::desc_sites::SpanGens::new(Some(range), 0, 16, 32).expect("inside");
        let buf_table = (0x800_0000, heap, 0, 16);
        let tex_table = (0x800_0000, heap, 16, 32);
        let fallback_table = (0x800_0000, heap, 32, 48);

        {
            let _begin = clean.begin(true, true);
            clean.mark_with_resources(buf_table, deps, Some(writes()), Some(ResDeps::from_slice(&[])), Some(1));
            clean.mark_with_resources(tex_table, deps, Some(writes()), Some(ResDeps::from_slice(&[(42, 7)])), Some(u64::MAX));
            clean.mark_with_resources(fallback_table, deps, Some(writes()), None, None);
        }

        // Unrelated texture registration bumps global `resources` epoch, while resource 42 stays at version 7.
        let bumped_res = Dependencies { resources: 99, ..deps };
        {
            let _begin = clean.begin(true, true);
            assert!(clean.gaps_with(buf_table, bumped_res, None, |_| 0).is_empty());
            assert!(clean.gaps_with(tex_table, bumped_res, None, |k| if k == 42 { 7 } else { 0 }).is_empty());
            assert_eq!(clean.gaps_with(fallback_table, bumped_res, None, |_| 0), [(32, 48)]);
        }

        // Unrelated pool-table generation bump preserves followed marks unless `followed_min` exceeds `mem_floor` or is absent.
        let bumped_mem = Dependencies { memory: 5, ..bumped_res };
        {
            let _begin = clean.begin(true, true);
            assert!(clean.gaps_with(buf_table, bumped_mem, Some(1), |_| 0).is_empty());
            assert_eq!(clean.gaps_with(buf_table, bumped_mem, Some(2), |_| 0), [(0, 16)]);
            assert_eq!(clean.gaps_with(buf_table, bumped_mem, None, |_| 0), [(0, 16)]);
            assert!(clean.gaps_with(tex_table, bumped_mem, Some(2), |k| if k == 42 { 7 } else { 0 }).is_empty());
            assert_eq!(clean.gaps_with(fallback_table, bumped_mem, Some(1), |_| 0), [(32, 48)]);
        }

        // Moving or releasing resource 42 drops only `tex_table`, while `buf_table` stays clean.
        {
            let _begin = clean.begin(true, true);
            assert!(clean.gaps_with(buf_table, bumped_res, None, |k| if k == 42 { 8 } else { 0 }).is_empty());
            assert_eq!(clean.gaps_with(tex_table, bumped_res, None, |k| if k == 42 { 8 } else { 0 }), [(16, 32)]);
            assert_eq!(clean.gaps_with(tex_table, bumped_res, None, |_| 0), [(16, 32)]);
        }

        baremetal_core::desc_writes::unregister(range, 0x800_0000);
    }

    #[test]
    fn dirty_chunk_returns_only_written_slots_and_refresh_across_preserves_age() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 10, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let range = baremetal_core::desc_writes::register(0x900_0000, 0x900_0000 + 8 * 4096)
            .expect("a free slot");
        // 512 slots * 32 bytes = 4 chunks of 128 slots each.
        let table = (0x900_0000, heap, 0, 512);
        let snap = || super::super::desc_sites::SpanGens::new(Some(range), 0, 512, 32).expect("inside");

        {
            let _begin = clean.begin(true, true);
            clean.mark_with_resources(
                table,
                deps,
                Some(snap()),
                Some(ResDeps::from_slice(&[(1, 10)])),
                Some(5),
            );
        }

        // Write into chunk 1 (slots 128..256): only that chunk is returned as a gap.
        baremetal_core::desc_writes::note_range(0x900_0000 + 4096 + 64, 32);
        {
            let _begin = clean.begin(true, true);
            let pre = snap();
            let gaps = clean.gaps_with_step(table, deps, None, 32, |_| 10);
            assert_eq!(gaps, vec![(128, 256)]);
            // Repairing Across with new resource (2, 10) and lower mem_floor (3) avoids a full rescan
            // while keeping the next draw in the same submission and subsequent submissions clean.
            clean.refresh_across(
                table,
                deps,
                None,
                pre,
                Some(ResDeps::from_slice(&[(2, 10)])),
                Some(3),
                |_| 10,
            );
            clean.mark_with_resources(table, deps, None, None, None);
            assert!(clean.gaps_with_step(table, deps, None, 32, |_| 10).is_empty());
        }

        // Across submission keeps repaired table clean and respects merged `mem_floor` (3) & `res_deps` (1, 2).
        let deps_mem = Dependencies { memory: 6, resources: 11, spans: 3 };
        {
            let _begin = clean.begin(true, true);
            assert!(clean.gaps_with_step(table, deps_mem, Some(3), 32, |_| 10).is_empty());
            assert_eq!(clean.gaps_with_step(table, deps_mem, Some(4), 32, |_| 10), vec![(0, 512)]);
            assert_eq!(
                clean.gaps_with_step(table, deps_mem, Some(3), 32, |k| if k == 2 { 11 } else { 10 }),
                vec![(0, 512)]
            );
        }

        // Advancing submissions still honors RESCAN_EVERY expiry from original `marked`.
        for _ in 0..super::super::desc_sites::RESCAN_EVERY {
            let _begin = clean.begin(true, true);
        }
        {
            let _begin = clean.begin(true, true);
            assert_eq!(clean.gaps_with_step(table, deps_mem, Some(3), 32, |_| 10), vec![(0, 512)]);
        }

        baremetal_core::desc_writes::unregister(range, 0x900_0000);
    }
}
