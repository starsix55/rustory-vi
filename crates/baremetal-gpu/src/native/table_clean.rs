//! Clean tables are valid only while preparing one submission. Plain title stores have no
//! notification; the next submission must read the records again, even with unchanged epochs.
//! Entries found clean are kept as ranges, so a table overlapping earlier ones reads only the rest.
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

#[derive(Default)]
pub(super) struct CleanTables {
    active: Cell<bool>,
    entries: RefCell<FxMap<(u64, *const ()), Clean>>,
    scratch: RefCell<Vec<(usize, usize)>>,
}

pub(super) struct Preparation<'a>(&'a CleanTables);

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.entries.borrow_mut().clear();
    }
}

impl CleanTables {
    pub fn begin(&self, enabled: bool) -> Preparation<'_> {
        self.entries.borrow_mut().clear();
        self.active.set(enabled);
        Preparation(self)
    }

    #[cfg(test)]
    pub fn contains(&self, table: Table, dependencies: Dependencies) -> bool {
        self.gaps(table, dependencies).is_empty()
    }

    /// The parts of `table` not known clean under `dependencies`, in order. Give the vector back
    /// to [`Self::recycle`] when done.
    pub fn gaps(&self, (heap, id, first, end): Table, dependencies: Dependencies) -> Vec<(usize, usize)> {
        let mut gaps = std::mem::take(&mut *self.scratch.borrow_mut());
        gaps.clear();
        if first >= end {
            return gaps;
        }
        let entries = self.entries.borrow();
        let clean = entries.get(&(heap, id)).filter(|c| self.active.get() && c.dependencies == Some(dependencies));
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

    pub fn mark(&self, (heap, id, first, end): Table, dependencies: Dependencies) {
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_dependencies_and_overlapping_writes() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let table = (100, heap, 4, 16);
        clean.mark(table, deps);
        assert!(!clean.contains(table, deps));
        {
            let _scope = clean.begin(true);
            clean.mark(table, deps);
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
                clean.mark(table, deps);
                clean.invalidate(100, range.0, range.1);
                assert!(!clean.contains(table, deps));
            }
            clean.mark(table, deps);
        }
        assert!(!clean.contains(table, deps));
        let _scope = clean.begin(true);
        assert!(!clean.contains(table, deps));
    }

    #[test]
    fn overlapping_tables_leave_only_the_unread_part() {
        let clean = CleanTables::default();
        let deps = Dependencies { memory: 1, resources: 2, spans: 3 };
        let heap = std::ptr::dangling::<()>();
        let _scope = clean.begin(true);
        assert_eq!(clean.gaps((7, heap, 10, 26), deps), [(10, 26)]);
        clean.mark((7, heap, 10, 26), deps);
        assert_eq!(clean.gaps((7, heap, 14, 30), deps), [(26, 30)]);
        assert_eq!(clean.gaps((7, heap, 4, 12), deps), [(4, 10)]);
        assert_eq!(clean.gaps((7, heap, 4, 40), deps), [(4, 10), (26, 40)]);
        assert!(clean.gaps((7, heap, 12, 20), deps).is_empty());
        assert_eq!(clean.gaps((8, heap, 12, 20), deps), [(12, 20)]);
        clean.mark((7, heap, 30, 40), deps);
        clean.mark((7, heap, 26, 30), deps);
        assert!(clean.gaps((7, heap, 10, 40), deps).is_empty());
        clean.invalidate(7, 20, 22);
        assert_eq!(clean.gaps((7, heap, 10, 40), deps), [(20, 22)]);
        assert!(clean.gaps((7, heap, 10, 20), deps).is_empty() && clean.gaps((7, heap, 22, 40), deps).is_empty());
        let other = Dependencies { spans: 4, ..deps };
        assert_eq!(clean.gaps((7, heap, 10, 12), other), [(10, 12)]);
        clean.mark((7, heap, 10, 12), other);
        assert_eq!(clean.gaps((7, heap, 10, 40), deps), [(10, 40)], "marks under other dependencies replace the old");
    }

    #[test]
    fn disabled_never_skips() {
        let clean = CleanTables::default();
        let _scope = clean.begin(false);
        let deps = Dependencies { memory: 1, resources: 1, spans: 1 };
        clean.mark((1, std::ptr::dangling::<()>(), 0, 16), deps);
        assert!(!clean.contains((1, std::ptr::dangling::<()>(), 0, 16), deps));
    }
}
