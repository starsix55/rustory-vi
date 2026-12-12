//! A view-indexed resource heap (#280): entry `i` holds view `i` of the view table
//! (`descriptor::record`), written when the view is made, freed or its resource changes, never per
//! copy of a record into a slot. It covers only views of a resource object (shader and unordered
//! views), which are freed with it; views without one (constant buffers, memory views, samplers)
//! sit at indices from `descriptor::PLAIN`, are never published here and stay on remirror. A translated shader will resolve slot to view on the GPU with the
//! record it reads and [`ViewHeap`]'s generations; until then nothing binds this heap, so
//! `BAREMETAL_HEAP_VIEW_INDEX` changes no GPU work. `check` also compares every bound table slot's
//! entry with its view's entry here, after remirror wrote the slot, and logs the counts.
use super::*;
use crate::descriptor::VIEW_TAG;
use std::sync::Mutex;
use std::sync::atomic::AtomicU8;

/// View indices the heap holds at first; it doubles when a view index reaches its length.
const FIRST_CAPACITY: usize = 1 << 16;
/// The most it grows to: within the `HEAP_VIEWS` entries every resource heap already has in Metal
/// (`NativeHost::resource_entries`). Past it the switch turns itself off for the run.
const MAX_CAPACITY: usize = 1 << 20;
/// Executes between two `check` reports.
const REPORT_EVERY: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off = 1,
    On = 2,
    Check = 3,
}

/// The mode for the run (0: not read yet): one global, because the view table is one.
static MODE: AtomicU8 = AtomicU8::new(0);
/// View indices the view table made, reused or freed since the last publish, with their
/// generation (0: freed).
static DIRTY: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());

pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        2 => Mode::On,
        3 => Mode::Check,
        1 => Mode::Off,
        _ => {
            let mode = match baremetal_core::switches::HEAP_VIEW_INDEX.var().as_deref() {
                Ok("on") => Mode::On,
                Ok("check") => Mode::Check,
                _ => Mode::Off,
            };
            set_mode(mode);
            mode
        }
    }
}

fn set_mode(mode: Mode) {
    MODE.store(mode as u8, Ordering::Relaxed);
}

/// The view table gave entry `i` generation `generation`, or freed it (0). Called under its lock.
pub(crate) fn dirtied(i: u32, generation: u32) {
    if mode() != Mode::Off {
        DIRTY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((i, generation));
    }
}

fn words(record: [u8; 12]) -> [u32; 3] {
    std::array::from_fn(|n| {
        u32::from_le_bytes(record[n * 4..][..4].try_into().expect("record word"))
    })
}

fn record_of(i: u32, generation: u32) -> [u8; 12] {
    let mut record = [0u8; 12];
    for (n, w) in [VIEW_TAG, i, generation].into_iter().enumerate() {
        record[n * 4..][..4].copy_from_slice(&w.to_le_bytes());
    }
    record
}

/// What `check` found, since the last report.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    /// Bound table slots holding a record of a covered view.
    compared: u64,
    /// Bound table slots holding a record of a view without a resource object (not covered).
    uncovered: u64,
    /// Their entry is the view's entry here.
    same: u64,
    /// Their entry is not (a twin, a texture view made again, a missed invalidation: #230's class).
    differs: u64,
    /// Their entry is not, and the view is a typed buffer: remirror promoted the slot's entry for
    /// a shader's typed loads (`materialize_typed_buffers`), which the view heap does not do.
    typed: u64,
    /// The record is current but its view is not here (not published, or put off).
    unpublished: u64,
    /// The record is stale (its view was freed): the slot keeps its old view, the view heap null.
    stale: u64,
    /// The slot was not mirrored from this record (remirror put it off).
    unmirrored: u64,
    /// Views published, and put off until the pool table or a resource changes.
    published: u64,
    put_off: u64,
}

/// The host's view heap, made at the first publish when the switch is on.
pub(crate) struct ViewHeap<B: DescriptorBackend> {
    state: RefCell<Option<State<B>>>,
    /// Resources changed since the last publish: their views are published again.
    keys: RefCell<Vec<usize>>,
    /// The length the heap is made with ([`FIRST_CAPACITY`]; tests make it short).
    first_capacity: Cell<usize>,
}

impl<B: DescriptorBackend> Default for ViewHeap<B> {
    fn default() -> Self {
        ViewHeap {
            state: RefCell::default(),
            keys: RefCell::default(),
            first_capacity: Cell::new(FIRST_CAPACITY),
        }
    }
}

struct State<B: DescriptorBackend> {
    /// A heap in `host.heaps` (so mapping changes follow its buffer views) over `records`.
    heap: Rc<NativeHeap<B>>,
    /// Entry `i`'s record `[VIEW_TAG, i, generation]`, or zeros: what `mirror_expected` reads.
    records: Box<[[u32; 8]]>,
    /// View indices the heap holds.
    capacity: usize,
    /// One u32 a view: the generation entry `i` holds, 0 for none. The shader's check (#280 PR 3).
    generations: (B::Buffer, *mut u32),
    /// The views of each resource key, to publish again when it changes.
    by_key: HashMap<usize, Vec<u32>>,
    /// Views whose mirror could not complete, and the pool and resource generations it was tried at.
    put_off: Vec<u32>,
    put_off_at: (u64, u64),
    counts: Cell<Counts>,
    executes: u32,
}

impl<B: DescriptorBackend> State<B> {
    fn generation(&self, i: usize) -> u32 {
        // SAFETY: `generations` is `capacity` u32s, and callers check `i`.
        unsafe { self.generations.1.add(i).read() }
    }

    /// The entry the shader will read for `record`: its view's, if the record names the
    /// generation entry `i` holds (#280's I2: a stale record reads null).
    fn resolves(&self, record: [u8; 12]) -> Option<usize> {
        let [tag, i, generation] = words(record);
        let i = i as usize;
        (tag == VIEW_TAG
            && generation != 0
            && i < self.capacity
            && self.generation(i) == generation)
            .then_some(i)
    }

    fn count(&self, f: impl FnOnce(&mut Counts)) {
        let mut counts = self.counts.get();
        f(&mut counts);
        self.counts.set(counts);
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// Resource `key` changed (registered, replaced, released): its views are published again.
    pub(super) fn views_changed(&self, key: usize) {
        if mode() != Mode::Off {
            self.view_heap.keys.borrow_mut().push(key);
        }
    }

    fn view_state(&self, capacity: usize) -> Result<State<B>, String> {
        let records = vec![[0u32; 8]; capacity].into_boxed_slice();
        let heap = self.heap(HeapKind::Resource, records.as_ptr() as u64, capacity)?;
        heap.records.set(super::super::list::Records::Owned);
        let (buffer, at) = self.backend.host_buffer(capacity * 4)?;
        // SAFETY: `host_buffer` gave `capacity * 4` writable bytes.
        unsafe { std::ptr::write_bytes(at, 0, capacity * 4) };
        Ok(State {
            heap,
            records,
            capacity,
            generations: (buffer, at.cast()),
            by_key: HashMap::new(),
            put_off: Vec::new(),
            put_off_at: (0, 0),
            counts: Cell::default(),
            executes: 0,
        })
    }

    /// Writes the entries of the views made, freed or changed since the last call: at the start
    /// of every `execute`, before any draw reads a table.
    pub(super) fn publish_views(&self) {
        if mode() == Mode::Off {
            return;
        }
        let mut dirty = std::mem::take(&mut *DIRTY.lock().unwrap_or_else(|e| e.into_inner()));
        let mut state = self.view_heap.state.borrow_mut();
        if state.is_none() {
            match self.view_state(self.view_heap.first_capacity.get()) {
                Ok(made) => *state = Some(made),
                Err(e) => {
                    tracing::warn!(
                        "no view heap (#280), BAREMETAL_HEAP_VIEW_INDEX is off for the run: {e}"
                    );
                    set_mode(Mode::Off);
                    return;
                }
            }
        }
        let s = state.as_mut().expect("made above");
        for key in self.view_heap.keys.take() {
            for i in s.by_key.remove(&key).unwrap_or_default() {
                dirty.push((i, s.generation(i as usize)));
            }
        }
        let now = (self.memory.generation(), self.resources_epoch.get());
        if now != s.put_off_at {
            let put_off = std::mem::take(&mut s.put_off);
            dirty.extend(put_off.into_iter().map(|i| (i, s.generation(i as usize))));
            s.put_off_at = now;
        }
        let step = Self::step(HeapKind::Resource);
        let mut next = 0;
        while let Some(&(i, generation)) = dirty.get(next) {
            next += 1;
            let index = i as usize;
            if index >= s.capacity {
                let capacity = (index + 1).next_power_of_two().max(s.capacity * 2);
                let grown = if capacity <= MAX_CAPACITY {
                    self.view_state(capacity)
                } else {
                    Err(format!("{capacity} views is past {MAX_CAPACITY}"))
                };
                let (views, no_resource, free) = crate::descriptor::view_counts();
                match grown {
                    Ok(mut grown) => {
                        tracing::info!(
                            capacity,
                            views,
                            no_resource,
                            free,
                            "the view heap (#280) grew"
                        );
                        // Published again, not copied: the host's state of each entry (stamps,
                        // spans, twins, typed views) goes with the mirror that writes it.
                        dirty.extend((0..s.capacity).filter_map(|i| {
                            let generation = s.generation(i);
                            (generation != 0).then_some((i as u32, generation))
                        }));
                        grown.counts.set(s.counts.get());
                        grown.executes = s.executes;
                        self.drop_heap(s.heap.start);
                        *s = grown;
                    }
                    Err(e) => {
                        tracing::warn!(
                            index,
                            views,
                            no_resource,
                            free,
                            "the view heap (#280) is full ({e}): BAREMETAL_HEAP_VIEW_INDEX is off for the run"
                        );
                        set_mode(Mode::Off);
                        self.drop_heap(s.heap.start);
                        *state = None;
                        return;
                    }
                }
            }
            let record = record_of(i, generation);
            let live = generation != 0 && crate::descriptor::view_records().get(record).is_ok();
            let handle = s.heap.start + index as u64 * step;
            if !live {
                s.records[index] = [0; 8];
                // SAFETY: `index < capacity`.
                unsafe { s.generations.1.add(index).write(0) };
                Self::forget_entry(&s.heap, index);
                self.backend.clear_entry(&s.heap.heap, index);
                continue;
            }
            s.records[index][..3].copy_from_slice(&[VIEW_TAG, i, generation]);
            // SAFETY: `index < capacity`.
            unsafe { s.generations.1.add(index).write(generation) };
            if self.mirror_expected(handle, Some(record)) == Ok(true) {
                s.count(|c| c.published += 1);
                let stamp = s
                    .heap
                    .mirrored
                    .borrow()
                    .get(&index)
                    .and_then(|stamp| stamp.resources.map(|(key, _)| key));
                let counter = match crate::descriptor::view_record(record) {
                    Some(crate::descriptor::View::Unordered(_, counter, _)) => {
                        Some(counter).filter(|&c| c != 0)
                    }
                    _ => None,
                };
                for key in stamp.into_iter().chain(counter) {
                    s.by_key.entry(key).or_default().push(i);
                }
            } else {
                s.count(|c| c.put_off += 1);
                s.put_off.push(i);
            }
        }
        s.executes += 1;
        if s.executes >= REPORT_EVERY {
            let c = s.counts.take();
            s.executes = 0;
            if mode() == Mode::Check {
                let (views, no_resource, free) = crate::descriptor::view_counts();
                tracing::info!(
                    resource_views = views - free,
                    views,
                    no_resource,
                    free,
                    capacity = s.capacity,
                    compared = c.compared,
                    uncovered = c.uncovered,
                    typed = c.typed,
                    same = c.same,
                    differs = c.differs,
                    unpublished = c.unpublished,
                    stale = c.stale,
                    unmirrored = c.unmirrored,
                    published = c.published,
                    put_off = c.put_off,
                    "view heap check (#280)"
                );
            }
        }
    }

    /// `check` (#280): compares each bound resource table slot's entry, as remirror just left it,
    /// with the entry of the view its record names here, and counts by cause.
    pub(super) fn check_views(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        if mode() != Mode::Check {
            return;
        }
        let state = self.view_heap.state.borrow();
        let Some(s) = state.as_ref() else { return };
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else {
                continue;
            };
            if h.kind != HeapKind::Resource || Rc::ptr_eq(h, &s.heap) {
                continue;
            }
            let span = Self::table_span(h, slot, *at, binding);
            let records = Self::table_records(h, span.clone());
            let states: Vec<(bool, bool)> = {
                let views = crate::descriptor::view_records();
                records
                    .iter()
                    .map(|r| {
                        let covered = views.is_resource_view_record(*r);
                        let ok = views.get(*r).is_ok();
                        (covered, ok)
                    })
                    .collect()
            };
            let mirrored = h.mirrored.borrow();
            for ((index, record), (covered, current)) in span.zip(records).zip(states) {
                let [tag, _, _] = words(record);
                if tag != VIEW_TAG {
                    continue;
                }
                if !covered {
                    s.count(|c| c.uncovered += 1);
                    continue;
                }
                s.count(|c| c.compared += 1);
                if !current {
                    s.count(|c| c.stale += 1);
                } else if mirrored
                    .get(&index)
                    .is_none_or(|stamp| stamp.record != record)
                {
                    s.count(|c| c.unmirrored += 1);
                } else if let Some(i) = s.resolves(record)
                    && s.heap
                        .mirrored
                        .borrow()
                        .get(&i)
                        .is_some_and(|stamp| stamp.record == record)
                {
                    let same = self.backend.same_descriptor(
                        &self.backend.capture_descriptor(&h.heap, index),
                        &self.backend.capture_descriptor(&s.heap.heap, i),
                    );
                    let typed = !same
                        && crate::descriptor::view_record(record)
                            .is_some_and(|v| typed_buffer(&v, &self.resources.borrow()).is_some());
                    s.count(|c| match (same, typed) {
                        (true, _) => c.same += 1,
                        (false, true) => c.typed += 1,
                        (false, false) => c.differs += 1,
                    });
                } else {
                    s.count(|c| c.unpublished += 1);
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::super::mirror_tests::Recording;
    use super::*;

    /// The switch at `check` for one test; the view table's queue starts empty.
    struct Checking;
    impl Checking {
        fn start() -> Self {
            set_mode(Mode::Check);
            DIRTY.lock().unwrap_or_else(|e| e.into_inner()).clear();
            Checking
        }
    }
    impl Drop for Checking {
        fn drop(&mut self) {
            set_mode(Mode::Off);
            DIRTY.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// A host with texture `11` registered and one table slot holding a shader view of it.
    fn one_view(
        slot: &mut [u32; 8],
    ) -> (NativeHost<Recording>, Rc<NativeHeap<Recording>>, usize, u64) {
        let h = NativeHost::new(Recording::default());
        let texture = Rc::new(11);
        let key = Rc::as_ptr(&texture) as usize;
        h.register_texture(key, &texture);
        let handle = slot.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
        (h, heap, key, handle)
    }

    fn entry(h: &NativeHost<Recording>, i: usize) -> Option<(usize, u32)> {
        let state = h.view_heap.state.borrow();
        state.as_ref().unwrap().heap.heap.borrow().get(&i).copied()
    }

    fn resolves(h: &NativeHost<Recording>, record: [u8; 12]) -> Option<usize> {
        h.view_heap
            .state
            .borrow()
            .as_ref()
            .unwrap()
            .resolves(record)
    }

    #[test]
    fn a_recreated_view_resolves_to_the_new_view_and_its_old_record_to_null() {
        let _check = Checking::start();
        let mut slot = [0u32; 8];
        let (h, _heap, key, handle) = one_view(&mut slot);
        let old = record_at(handle);
        let [_, i, generation] = words(old);
        h.publish_views();
        assert_eq!(resolves(&h, old), Some(i as usize));
        assert_eq!(entry(&h, i as usize), Some((11, u32::MAX)));

        // The title releases the texture, then makes another at the same address and a view of it.
        crate::descriptor::forget(key);
        h.forget_resource(key);
        h.publish_views();
        assert_eq!(resolves(&h, old), None, "a freed view's record reads null");
        assert_eq!(
            entry(&h, i as usize),
            Some((0, 0)),
            "and its entry no longer names the texture"
        );
        h.register_texture(key, &Rc::new(22));
        crate::descriptor::create_srv(std::ptr::null_mut(), key as _, std::ptr::null(), handle);
        let new = record_at(handle);
        assert_eq!(words(new)[1], i, "the view table reused the index");
        assert_ne!(words(new)[2], generation);
        h.publish_views();
        assert_eq!(
            resolves(&h, old),
            None,
            "the old record never reads the new view"
        );
        assert_eq!(resolves(&h, new), Some(i as usize));
        assert_eq!(entry(&h, i as usize), Some((22, u32::MAX)));
        crate::descriptor::forget(key);
    }

    #[test]
    fn a_texture_replaced_at_the_same_key_is_published_again() {
        // #230's class: the record is unchanged, the resource behind it is not.
        let _check = Checking::start();
        let mut slot = [0u32; 8];
        let (h, _heap, key, handle) = one_view(&mut slot);
        let i = words(record_at(handle))[1] as usize;
        h.publish_views();
        h.register_texture(key, &Rc::new(22));
        h.publish_views();
        assert_eq!(entry(&h, i), Some((22, u32::MAX)));
        assert_eq!(resolves(&h, record_at(handle)), Some(i));
        crate::descriptor::forget(key);
    }

    #[test]
    fn views_published_before_the_heap_grows_read_the_same_after() {
        let _check = Checking::start();
        let mut slot = [0u32; 8];
        let (h, _heap, key, handle) = one_view(&mut slot);
        let record = record_at(handle);
        let i = words(record)[1] as usize;
        h.view_heap.first_capacity.set(i + 1);
        h.publish_views();
        let before = entry(&h, i);
        assert_eq!(before, Some((11, u32::MAX)));
        let heaps = h.heaps.borrow().len();

        // A view index past the end (freed: generation 0) grows the heap.
        dirtied(i as u32 + 1, 0);
        h.publish_views();
        assert!(h.view_heap.state.borrow().as_ref().unwrap().capacity >= 2 * (i + 1));
        assert_eq!(mode(), Mode::Check, "grown, not turned off");
        assert_eq!(entry(&h, i), before);
        assert_eq!(resolves(&h, record), Some(i));
        assert_eq!(h.heaps.borrow().len(), heaps, "the old heap is let go");
        crate::descriptor::forget(key);
    }

    #[test]
    fn views_without_a_resource_are_not_published_and_their_slots_count_as_uncovered() {
        let _check = Checking::start();
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let h = NativeHost::new(Recording::default());
        let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
        crate::descriptor::record(handle, crate::descriptor::View::Constant(0, 256));
        let record = record_at(handle);
        assert!(
            !crate::descriptor::is_resource_view_record(record),
            "outside the covered range"
        );
        let roots = [Some(Root::Table(heap, 0))];
        h.publish_views();
        h.remirror_tables(&roots, None);
        h.check_views(&roots, None);
        let counts = h.view_heap.state.borrow().as_ref().unwrap().counts.get();
        assert_eq!(
            (counts.uncovered, counts.compared, counts.published),
            (1, 0, 0)
        );
        assert_eq!(resolves(&h, record), None);
    }

    #[test]
    fn a_slot_promoted_to_a_typed_buffer_counts_as_typed_not_as_a_mismatch() {
        use super::super::super::memory::{PoolInfo, PoolObserver};
        let _check = Checking::start();
        let h = NativeHost::new(Recording::default());
        h.backend.capture_details.set(true);
        let pool = PoolInfo {
            id: 1,
            base: 0x3000_0000,
            len: 65536,
            memory_entry: None,
        };
        h.memory.mapped(0x7000_0000, pool.len, &pool, 0);
        let buffer = Box::new(1u8);
        let key = &*buffer as *const u8 as usize;
        h.register_buffer(key, 0x7000_0000, 65536);
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let heap = h.heap(HeapKind::Resource, handle, 1).unwrap();
        // An R32 float buffer view: typed loads read it through a texture-buffer view.
        let view = crate::descriptor::View::Shader(key, Some([41, 1, 0, 0, 4, 0, 16, 0, 0, 0]));
        crate::descriptor::record(handle, view);
        let roots = [Some(Root::Table(heap.clone(), 0))];
        h.publish_views();
        h.remirror_tables(&roots, None);
        h.check_views(&roots, None);
        let counts = || h.view_heap.state.borrow().as_ref().unwrap().counts.get();
        assert_eq!(
            (counts().same, counts().typed),
            (1, 0),
            "untyped on both sides"
        );
        h.materialize_typed_buffers(&roots, None, Some(&heap));
        h.check_views(&roots, None);
        assert_eq!((counts().same, counts().typed, counts().differs), (1, 1, 0));
        crate::descriptor::forget(key);
    }

    #[test]
    fn check_compares_each_bound_slot_with_its_view() {
        let _check = Checking::start();
        let mut slot = [0u32; 8];
        let (h, heap, key, _) = one_view(&mut slot);
        let roots = [Some(Root::Table(heap, 0))];
        h.publish_views();
        h.remirror_tables(&roots, None);
        h.check_views(&roots, None);
        let counts = || h.view_heap.state.borrow().as_ref().unwrap().counts.get();
        assert_eq!(
            (counts().compared, counts().same, counts().differs),
            (1, 1, 0)
        );

        // The slot follows a replacement before the view heap publishes it: a mismatch.
        h.register_texture(key, &Rc::new(22));
        h.remirror_tables(&roots, None);
        h.check_views(&roots, None);
        assert_eq!(
            (counts().compared, counts().same, counts().differs),
            (2, 1, 1)
        );

        crate::descriptor::forget(key);
        h.remirror_tables(&roots, None);
        h.check_views(&roots, None);
        assert_eq!(counts().stale, 1, "a stale record is counted, not compared");
    }
}
