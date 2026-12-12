//! Parallel raw argument writes. Only disjoint slot stripes go to workers.
//! Allocation ownership, residency, and Metal objects stay on the submit thread.
use super::*;

impl Heap {
    pub fn argument_allocation(&self, index: usize) -> Option<usize> {
        self.entry_resource(index)
            .map(|resource| resource.as_ptr().cast::<()>() as usize)
    }

    pub fn argument_words(&self, index: usize) -> [u64; 3] {
        assert!(index < self.count);
        // SAFETY: the checked slot is live and the title excludes writes during use.
        unsafe {
            self.buf()
                .contents()
                .as_ptr()
                .cast::<[u64; 3]>()
                .add(index)
                .read_volatile()
        }
    }
}

impl Metal {
    pub fn buffer_allocation_identity(&self, buffer: &Buffer) -> usize {
        let allocation = ProtocolObject::<dyn MTLResource>::from_ref(&*buffer.buf);
        std::ptr::from_ref(allocation).cast::<()>() as usize
    }

    pub(super) fn bind_dense_buffer(
        &self,
        heap: &Heap,
        index: usize,
        allocation: &ProtocolObject<dyn MTLResource>,
        id: usize,
        mut dense: std::cell::RefMut<'_, crate::dense::Dense<Res, TextureObject>>,
    ) {
        // The dense table retains a pool once and counts each slot that names it.
        let mut made = false;
        let change = dense.set(
            index,
            Some(id),
            || {
                made = true;
                allocation.retain()
            },
            None,
        );
        heap.typed_views.set(dense.typed());
        let retired_views = dense.retired_views();
        let full = dense.retired() + retired_views > RETIRED_OBJECTS;
        drop(dense);
        heap.note_entry(index, false, change.added || change.retired);
        if heap.trace_mirrors && !made {
            frame_time::count(Metric::BufferRetained, 1);
        }
        if heap.set.is_some() {
            if change.added || change.retired {
                heap.dirty.set(true);
                heap.invalidate_sealed();
            }
            if retired_views > 0 {
                heap.views_dirty.set(true);
                heap.invalidate_sealed();
            }
            if (change.retired || retired_views > 0) && full {
                if heap.dirty.get() {
                    heap.commit_set(self);
                } else {
                    heap.flush_retired_views(self);
                }
            }
        } else {
            heap.invalidate_sealed();
        }
    }

    /// Stages one dense raw-buffer entry while holding `state` and `ro` across a batch; returns
    /// `(retained_reused, flush_retired_now)`.
    fn stage_dense_raw_entry(
        heap: &Heap,
        state: &mut crate::dense::Dense<Res, TextureObject>,
        ro: &mut std::collections::HashSet<usize, crate::metal::FxBuild>,
        index: usize,
        allocation: &ProtocolObject<dyn MTLResource>,
        id: usize,
    ) -> (bool, bool) {
        let mut made = false;
        let change = state.set(
            index,
            Some(id),
            || {
                made = true;
                allocation.retain()
            },
            None,
        );
        if (!ro.is_empty() && ro.remove(&index)) || change.added || change.retired {
            heap.slices_dirty.set(true);
            heap.invalidate_sealed();
        } else if heap.set.is_none() {
            heap.invalidate_sealed();
        }
        let retired_views = state.retired_views();
        let mut flush = false;
        if heap.set.is_some() {
            if change.added || change.retired {
                heap.dirty.set(true);
                heap.invalidate_sealed();
            }
            if retired_views > 0 {
                heap.views_dirty.set(true);
                heap.invalidate_sealed();
            }
            flush = (change.retired || retired_views > 0)
                && state.retired() + retired_views > RETIRED_OBJECTS;
        }
        (!made, flush)
    }

    pub(super) fn write_raw_batch(&self, heap: &Heap, entries: &[BufferEntry<Rc<Buffer>>]) {
        const MIN_PARALLEL: usize = 4096;
        if entries.is_empty() {
            return;
        }
        if entries.len() == 1 || !heap.fast_buffers || heap.dense.is_none() {
            for e in entries {
                self.write_buffer(heap, e.index, &e.buffer, e.address, e.size);
            }
            return;
        }

        assert_eq!(heap.kind, HeapKind::Resource);
        assert!(entries.windows(2).all(|w| w[0].index < w[1].index));
        assert!(entries.last().is_some_and(|e| e.index < heap.count));
        let dense = heap.dense.as_ref().expect("dense heap");
        static WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let workers = *WORKERS.get_or_init(|| {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(6))
        });
        let base = heap.buf().contents().as_ptr().cast::<[u64; 3]>();

        if entries.len() < MIN_PARALLEL || workers == 1 {
            let mut state = dense.borrow_mut();
            let mut ro = heap.read_only.borrow_mut();
            let (mut written, mut fast, mut retained, mut same_count, mut null) = (0u64, 0u64, 0u64, 0u64, 0u64);
            let mut last_buf: Option<(*const Buffer, usize)> = None;
            for e in entries {
                let buf_ptr = std::ptr::from_ref(&*e.buffer);
                let id = match last_buf {
                    Some((p, id)) if p == buf_ptr => id,
                    _ => {
                        let id = self.buffer_allocation_identity(&e.buffer);
                        last_buf = Some((buf_ptr, id));
                        id
                    }
                };
                let same = state.is_raw(e.index, id);
                if !same {
                    let allocation = ProtocolObject::from_ref(&*e.buffer.buf);
                    let (reused, flush) =
                        Self::stage_dense_raw_entry(heap, &mut state, &mut ro, e.index, allocation, id);
                    if reused {
                        retained += 1;
                    }
                    if flush {
                        heap.typed_views.set(state.typed());
                        drop(ro);
                        drop(state);
                        if heap.dirty.get() {
                            heap.commit_set(self);
                        } else if heap.views_dirty.get() {
                            heap.flush_retired_views(self);
                        }
                        state = dense.borrow_mut();
                        ro = heap.read_only.borrow_mut();
                    }
                } else {
                    fast += 1;
                }
                let gpu = self.gpu_address(&e.buffer, e.address);
                let words = [gpu, 0, u64::from(e.size)];
                // SAFETY: checked in bounds (`entries.last().index < heap.count`); exclusive live slot.
                let slot = unsafe { base.add(e.index) };
                if !same || unsafe { slot.read_volatile() } != words {
                    unsafe { slot.write_volatile(words) };
                    written += 1;
                    if e.size == 0 {
                        null += 1;
                    }
                } else {
                    same_count += 1;
                }
            }
            heap.typed_views.set(state.typed());
            drop(ro);
            drop(state);
            self.counts.add_entry_writes(written);
            if heap.trace_mirrors {
                frame_time::count(Metric::EntrySame, same_count);
                frame_time::count(Metric::BufferFast, fast);
                frame_time::count(Metric::BufferRetained, retained);
                frame_time::count(Metric::MirrorNull, null);
                frame_time::count(Metric::MirrorBuffer, written - null);
            }
            return;
        }

        let mut writes = Vec::with_capacity(entries.len());
        let mut last_buf: Option<(*const Buffer, usize)> = None;
        let mut state = dense.borrow_mut();
        let mut ro = heap.read_only.borrow_mut();
        for e in entries {
            let buf_ptr = std::ptr::from_ref(&*e.buffer);
            let id = match last_buf {
                Some((p, id)) if p == buf_ptr => id,
                _ => {
                    let id = self.buffer_allocation_identity(&e.buffer);
                    last_buf = Some((buf_ptr, id));
                    id
                }
            };
            let same = state.is_raw(e.index, id);
            if !same {
                let allocation = ProtocolObject::from_ref(&*e.buffer.buf);
                let (reused, flush) =
                    Self::stage_dense_raw_entry(heap, &mut state, &mut ro, e.index, allocation, id);
                if heap.trace_mirrors && reused {
                    frame_time::count(Metric::BufferRetained, 1);
                }
                if flush {
                    heap.typed_views.set(state.typed());
                    drop(ro);
                    drop(state);
                    if heap.dirty.get() {
                        heap.commit_set(self);
                    } else if heap.views_dirty.get() {
                        heap.flush_retired_views(self);
                    }
                    state = dense.borrow_mut();
                    ro = heap.read_only.borrow_mut();
                }
            }
            let gpu = self.gpu_address(&e.buffer, e.address);
            writes.push((e.index, [gpu, 0, u64::from(e.size)], same));
        }
        heap.typed_views.set(state.typed());
        drop(ro);
        drop(state);
        let (written, same, null) = std::thread::scope(|scope| {
            let len = writes.len().div_ceil(workers);
            let mut stripes = writes.chunks(len);
            let mut tasks = Vec::new();
            for stripe in stripes.by_ref().take(workers - 1) {
                let slots = Slots(base);
                tasks.push(scope.spawn(move || slots.write(stripe)));
            }
            let sum = stripes
                .next()
                .map_or((0, 0, 0), |stripe| Slots(base).write(stripe));
            tasks.into_iter().fold(sum, |(w, s, n), task| {
                let (written, same, null) = task.join().expect("raw descriptor worker");
                (w + written, s + same, n + null)
            })
        });
        self.counts.add_entry_writes(written);
        if heap.trace_mirrors {
            frame_time::count(Metric::EntrySame, entries.len() as u64 - written);
            frame_time::count(Metric::BufferFast, same);
            frame_time::count(Metric::MirrorNull, null);
            frame_time::count(Metric::MirrorBuffer, written - null);
        }
    }

    /// Writes distinct pre-built descriptors in increasing index order while holding dense/residency
    /// state across the batch instead of borrowing and querying `MTLBuffer::contents()` per slot.
    pub fn write_descriptor_batch(&self, heap: &Heap, entries: &[(usize, Descriptor)]) {
        if entries.is_empty() {
            return;
        }
        let Some(dense) = &heap.dense else {
            for (index, entry) in entries {
                self.write_descriptor(heap, *index, entry);
            }
            return;
        };
        if entries.len() == 1 {
            self.write_descriptor(heap, entries[0].0, &entries[0].1);
            return;
        }
        assert!(entries.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(entries.last().is_some_and(|(index, _)| *index < heap.count));

        let base = heap.buf().contents().as_ptr().cast::<[u64; 3]>();
        let mut state = dense.borrow_mut();
        let mut ro = heap.read_only.borrow_mut();
        let (mut written, mut same_count) = (0u64, 0u64);
        let (mut invalidate_sealed, mut slices_dirty) = (false, false);

        for (index, entry) in entries {
            let index = *index;
            let keep = entry.keep.as_ref();
            let new_id = keep.map(|r| (&*r.0 as *const ProtocolObject<dyn MTLResource>).cast::<()>() as usize);
            let (old_id, old_view) = match state.get(index) {
                Some((id, _, view)) => (Some(id), view),
                None => (None, None),
            };
            let same_view = match (old_view, keep.and_then(|r| r.1.as_ref())) {
                (None, None) => true,
                (Some(a), Some(b)) => std::ptr::eq(&**a, &**b),
                _ => false,
            };
            // SAFETY: checked in bounds (`entries.last().0 < heap.count`); exclusive live slot.
            let slot = unsafe { base.add(index) };
            // SAFETY: all three words belong to the checked slot.
            if old_id == new_id && same_view && unsafe { slot.read_volatile() } == entry.words {
                same_count += 1;
                continue;
            }
            // SAFETY: same live slot, with descriptor-write exclusion.
            unsafe { slot.write_volatile(entry.words) };
            written += 1;
            if heap.trace_mirrors {
                frame_time::count(entry.kind, 1);
            }
            let read_only = keep.is_some() && !entry.can_write;
            let ro_changed = if read_only {
                ro.insert(index)
            } else {
                !ro.is_empty() && ro.remove(&index)
            };
            if old_id == new_id && same_view {
                if ro_changed {
                    slices_dirty = true;
                    invalidate_sealed = true;
                }
                continue;
            }
            let change = match keep {
                Some(r) => state.set(index, new_id, || r.0.clone(), r.1.clone()),
                None => state.set(index, None, || unreachable!("nothing is named"), None),
            };
            if ro_changed || change.added || change.retired {
                slices_dirty = true;
                invalidate_sealed = true;
            }
            let retired_views = state.retired_views();
            let full = state.retired() + retired_views > RETIRED_OBJECTS;
            if heap.set.is_none() || change.added || change.retired || !same_view {
                invalidate_sealed = true;
            }
            if heap.set.is_some() {
                if change.added || change.retired {
                    heap.dirty.set(true);
                }
                if retired_views > 0 {
                    heap.views_dirty.set(true);
                }
                if (change.retired || retired_views > 0) && full {
                    heap.typed_views.set(state.typed());
                    if slices_dirty {
                        heap.slices_dirty.set(true);
                        slices_dirty = false;
                    }
                    if invalidate_sealed {
                        heap.invalidate_sealed();
                        invalidate_sealed = false;
                    }
                    drop(ro);
                    drop(state);
                    if heap.dirty.get() {
                        heap.commit_set(self);
                    } else {
                        heap.flush_retired_views(self);
                    }
                    state = dense.borrow_mut();
                    ro = heap.read_only.borrow_mut();
                }
            }
        }
        heap.typed_views.set(state.typed());
        if slices_dirty {
            heap.slices_dirty.set(true);
        }
        if invalidate_sealed {
            heap.invalidate_sealed();
        }
        drop(ro);
        drop(state);
        self.counts.add_entry_writes(written);
        if heap.trace_mirrors && same_count != 0 {
            frame_time::count(Metric::EntrySame, same_count);
        }
    }
}

struct Slots(*mut [u64; 3]);

// SAFETY: write_raw_batch holds the backing allocation through the scoped join, checks bounds
// and assigns each slot to only one worker. The submit thread and title exclude external writes.
unsafe impl Send for Slots {}

impl Slots {
    fn write(self, stripe: &[(usize, [u64; 3], bool)]) -> (u64, u64, u64) {
        let (mut written, mut same, mut null) = (0, 0, 0);
        for &(index, words, same_allocation) in stripe {
            // SAFETY: every index in this stripe is live and exclusive to this worker.
            let slot = unsafe { self.0.add(index) };
            same += u64::from(same_allocation);
            // SAFETY: the slot is aligned and valid for both reads and writes.
            if !same_allocation || unsafe { slot.read_volatile() } != words {
                // SAFETY: this worker owns the checked slot for the duration of the write.
                unsafe { slot.write_volatile(words) };
                written += 1;
                null += u64::from(words[2] == 0);
            }
        }
        (written, same, null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_raw_buffer_entries_match_single_writes_and_keep_their_allocations() {
        let metal = Metal::new().unwrap().with_heap_sets();
        let count = 4096;
        let batch = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let scalar = metal
            .create_heap_as(HeapKind::Resource, count, true)
            .unwrap();
        let (first, first_at) = metal.host_buffer(4096).unwrap();
        let (second, second_at) = metal.host_buffer(4096).unwrap();
        let (first, second) = (Rc::new(first), Rc::new(second));

        for offset in [0, 16] {
            let entries: Vec<_> = (0..count)
                .map(|index| {
                    let (buffer, address) = if index % 2 == 0 {
                        (&first, first_at)
                    } else {
                        (&second, second_at)
                    };
                    BufferEntry {
                        index,
                        buffer: buffer.clone(),
                        address: address.wrapping_add(offset),
                        size: if index % 3 == 0 { 0 } else { 32 },
                    }
                })
                .collect();
            metal.write_buffer_batch(&batch, &entries);
            for e in entries {
                metal.write_buffer(&scalar, e.index, &e.buffer, e.address, e.size);
                assert_eq!(
                    batch.argument_words(e.index),
                    scalar.argument_words(e.index)
                );
            }
            assert_eq!(batch.allocation_counts(), scalar.allocation_counts());
            batch.commit_set(&metal);
            scalar.commit_set(&metal);
            assert_eq!(batch.committed(), scalar.committed());
        }
    }

    #[test]
    fn descriptor_batch_matches_single_writes_and_tracks_residency() {
        let metal = Metal::new().unwrap().with_heap_sets();
        let src = metal.create_heap_as(HeapKind::Resource, 8, true).unwrap();
        let (a, pa) = metal.host_buffer(65536).unwrap();
        let (b, pb) = metal.host_buffer(65536).unwrap();
        let tex = metal
            .create_texture(&TextureDesc {
                mips: 2,
                ..TextureDesc::d2(Format::Rgba8Unorm, 16, 16)
            })
            .unwrap();
        let rw_tex = metal
            .create_texture(&TextureDesc {
                unordered_access: true,
                ..TextureDesc::d2(Format::Rgba8Unorm, 8, 8)
            })
            .unwrap();
        metal.write_buffer(&src, 0, &a, pa, 64);
        metal.write_buffer(&src, 1, &b, pb, 128);
        metal.write_typed_buffer(&src, 2, &a, pa, 256, Format::R32Uint, true);
        metal.write_texture(&src, 3, &tex, 0.0);
        metal.write_texture(&src, 4, &rw_tex, 0.0);
        metal.clear_entry(&src, 5);
        let template: Vec<_> = (0..6).map(|i| src.capture_descriptor(i)).collect();

        let count = 640;
        let batch = metal.create_heap_as(HeapKind::Resource, count, true).unwrap();
        let scalar = metal.create_heap_as(HeapKind::Resource, count, true).unwrap();

        for pass in 0..3usize {
            let entries: Vec<_> = (0..count)
                .filter(|i| pass == 0 || i % 3 != 0)
                .map(|i| {
                    let kind = (i + pass * 5) % template.len();
                    (i, template[kind].clone())
                })
                .collect();
            metal.write_descriptor_batch(&batch, &entries);
            for (index, entry) in &entries {
                metal.write_descriptor(&scalar, *index, entry);
                assert_eq!(batch.argument_words(*index), scalar.argument_words(*index));
            }
            assert_eq!(batch.allocation_counts(), scalar.allocation_counts());
            assert_eq!(batch.typed_views.get(), scalar.typed_views.get());
            assert_eq!(*batch.read_only.borrow(), *scalar.read_only.borrow());
            batch.commit_set(&metal);
            scalar.commit_set(&metal);
            assert_eq!(batch.committed(), scalar.committed());
        }
    }
}
