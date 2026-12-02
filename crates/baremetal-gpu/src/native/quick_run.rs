//! Ordered table mirrors with heap state borrowed across consecutive quick entries.
use super::descriptor_batch::RawWrites;
use super::mirror_cache::PrepMode;
use super::*;

type Classified = (usize, [u8; 12], Quick);
pub(super) type Views = Vec<(usize, crate::descriptor::View)>;
type TableWords = ([u32; 8], u32);

pub(super) struct Switch {
    mode: PrepMode,
    differences: Cell<u64>,
}

impl Switch {
    pub(super) fn new(mode: PrepMode) -> Self {
        Self {
            mode,
            differences: Cell::new(0),
        }
    }

    pub(super) fn mode(&self, descriptor_trace: bool) -> PrepMode {
        // These traces inspect the old slot through the ordered mirror callback.
        if self.mode != PrepMode::Off && (descriptor_trace || super::super::silent::on()) {
            PrepMode::Off
        } else {
            self.mode
        }
    }

    #[cfg(test)]
    pub(super) fn differences(&self) -> u64 {
        self.differences.get()
    }
}

struct Buffer<Buf> {
    buf: Rc<Buf>,
    ptr: *const u8,
    sig: Option<u64>,
    pool_way: usize,
}

impl<B: DescriptorBackend> NativeHost<B> {
    pub(super) fn run_quick<'a>(
        &self,
        heap: &NativeHeap<B>,
        mut entries: &[Classified],
        views: &Views,
        raw: &mut RawWrites<'a, B>,
        deps: (u64, u64),
        mode: PrepMode,
        mut ordered: impl FnMut(Classified, &mut RawWrites<'a, B>),
    ) -> Option<usize> {
        while let Some(&(_, _, kind)) = entries.first() {
            if mode == PrepMode::On && !matches!(kind, Quick::General) {
                let n = self.quick_run_prefix(heap, entries, views, raw, deps);
                if n != 0 && self.resources_epoch.get() != deps.1 {
                    return Some(entries[n - 1].0 + 1);
                }
                entries = &entries[n..];
            }
            let Some(&entry) = entries.first() else { break };
            let expected = (mode == PrepMode::Verify)
                .then(|| self.predict_quick(heap, entry, views, deps))
                .flatten();
            ordered(entry, raw);
            if let Some((generation, expected)) = expected
                && generation == self.memory.generation()
            {
                raw.flush(self, heap);
                self.compare_quick(heap, entry.0, expected);
            }
            if self.resources_epoch.get() != deps.1 {
                return Some(entry.0 + 1);
            }
            entries = &entries[1..];
        }
        None
    }

    fn quick_run_prefix(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        views: &Views,
        raw: &mut RawWrites<'_, B>,
        (memory, epoch): (u64, u64),
    ) -> usize {
        let (mut mirrored, mut pending) =
            (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut());
        let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
        let mut title = heap.title_views.borrow_mut();
        let (mut typed, mut images) = (heap.typed_pending.borrow_mut(), heap.images.borrow_mut());
        let (mut spanned, mut unmapped) = (heap.spanned.borrow_mut(), heap.unmapped.borrow_mut());
        let mut own = heap.own_buffers.borrow_mut();
        let (mut uavs, mut srvs, mut depth) = (
            heap.twin_uavs.borrow_mut(),
            heap.twin_srvs.borrow_mut(),
            heap.depth_srvs.borrow_mut(),
        );
        let has_views = !(spanned.is_empty()
            && unmapped.is_empty()
            && own.of.is_empty()
            && uavs.is_empty()
            && srvs.is_empty()
            && depth.is_empty());
        let mut forget_views = |index| {
            if has_views {
                spanned.remove(&index);
                unmapped.remove(&index);
                own.of.remove(&index);
                uavs.remove(&index);
                srvs.remove(&index);
                depth.remove(&index);
            }
        };
        let tables = |index, kind| {
            if addresses.is_some() || strides.is_some() {
                let (address, stride) = self.quick_table_words(index, kind, views);
                if let Some(pages) = &*addresses {
                    pages.write_at(8 * index, &address);
                }
                if let Some(pages) = &*strides {
                    Self::write_stride_words(pages, index, stride, 0);
                }
            }
        };
        let mut pool = self.last_pool.borrow_mut();
        let snapshots = self.cache_mirrors.then(|| self.mirror_cache.borrow());
        let skip_clean = self.quick_buffer_cleanup == PrepMode::On;
        let mut processed = 0;
        for &(index, record, kind) in entries {
            match kind {
                Quick::Buffer {
                    addr,
                    size,
                    key,
                    constant,
                    ..
                } => {
                    let Some(buffer) = self.quick_buffer(addr, size, &pool) else {
                        // Let the ordered path drain releases or resolve a new pool or span
                        // once these borrows have been dropped.
                        break;
                    };
                    if buffer.pool_way != 0 {
                        pool.hits.swap(0, buffer.pool_way);
                    }
                    #[cfg(target_os = "macos")]
                    if self.trace_mirrors {
                        frame_time::count(Metric::PoolLast, 1);
                    }
                    let clean = !skip_clean || !mirrored.get(&index).is_some_and(|s| s.quick_buffer);
                    if clean {
                        forget_views(index);
                    }
                    tables(index, kind);
                    if let Some(sig) = buffer.sig {
                        title.insert(index, (addr, u64::from(size), Some(sig)));
                    } else if !title.is_empty() {
                        title.remove(&index);
                    }
                    raw.write_quick(
                        self,
                        heap,
                        BufferEntry {
                            index,
                            buffer: buffer.buf,
                            address: buffer.ptr,
                            size,
                        },
                    );
                    if clean {
                        if typed.has_slot_metadata(index) {
                            typed.set(index, false, false);
                        }
                        images.of.remove(&index);
                    }
                    pending.remove(&index);
                    mirrored.insert(index, self.quick_stamp(record, memory, epoch, key));
                    self.count_quick(record, None, constant);
                }
                Quick::Nothing { kind: reason, .. }
                    if !snapshots.as_ref().is_some_and(|c| c.contains_key(&record)) =>
                {
                    let previous = mirrored.remove(&index);
                    if has_views && (!skip_clean || !previous.is_some_and(|s| s.quick_buffer)) {
                        forget_views(index);
                    }
                    tables(index, kind);
                    pending.insert(index, (record, memory, epoch));
                    self.count_quick(record, Some(reason), false);
                }
                _ => break,
            }
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                frame_time::count(Metric::Mirrors, 1);
            }
            processed += 1;
            if self.resources_epoch.get() != epoch {
                break;
            }
        }
        processed
    }

    #[inline]
    fn quick_buffer(
        &self,
        addr: u64,
        size: u32,
        pool: &PoolHits<B::Buffer>,
    ) -> Option<Buffer<B::Buffer>> {
        if self.quick_buffer_cleanup == PrepMode::Verify {
            return None;
        }
        let generation = self.memory.generation();
        if generation != self.release_generation.get() {
            return None;
        }
        if pool.generation != generation {
            return None;
        }
        let end = addr.checked_add(u64::from(size.max(1)))?;
        let ways = if self.dense_entries { POOL_WAYS } else { 1 };
        for (way, hit) in pool.hits[..ways].iter().enumerate() {
            let Some((mapping, buf, sig)) = hit else {
                continue;
            };
            if !(mapping.at <= addr && end <= mapping.at.saturating_add(mapping.len)) {
                continue;
            }
            let sig = if !self.follow_pool_views || size == 0 {
                None
            } else {
                let (base, end) = Self::alias_range(addr, u64::from(size))?;
                if base < mapping.at || end > mapping.at.saturating_add(mapping.len) {
                    return None;
                }
                Some((*sig)?)
            };
            let ptr = (mapping.base as u64 + mapping.offset + addr - mapping.at) as *const u8;
            return Some(Buffer {
                buf: buf.clone(),
                ptr,
                sig,
                pool_way: way,
            });
        }
        None
    }

    #[inline]
    fn quick_table_words(&self, index: usize, kind: Quick, views: &Views) -> TableWords {
        match kind {
            Quick::Buffer { words: Some(words), .. } | Quick::Nothing { words: Some(words), .. } => {
                words
            }
            _ => {
                // Only undecoded views need the saved description. Read object metadata after
                // releasing the view-record lock, as in mirror_quick_with.
                let view = views
                    .binary_search_by_key(&index, |(i, _)| *i)
                    .ok()
                    .map(|i| &views[i].1);
                (self.address_words(view), self.stride_word(view))
            }
        }
    }

    pub(super) fn quick_stamp(
        &self,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        key: Option<usize>,
    ) -> MirrorStamp {
        MirrorStamp {
            record,
            memory,
            fixed_null: false,
            quick_buffer: true,
            resources: key.map(|key| (key, self.resource_version(key))),
            epoch: Cell::new(epoch),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Slot {
    backend: Option<[u64; 3]>,
    address: Option<[u32; 8]>,
    stride: Option<[u32; 2]>,
    stamp: Option<MirrorStamp>,
}

impl<B: DescriptorBackend> NativeHost<B> {
    fn predict_quick(
        &self,
        heap: &NativeHeap<B>,
        (index, record, kind): Classified,
        views: &Views,
        (memory, epoch): (u64, u64),
    ) -> Option<(u64, Slot)> {
        let generation = self.memory.generation();
        let (backend, stamp) = match kind {
            Quick::Buffer { addr, size, key, .. } => {
                let b = self.quick_buffer(addr, size, &self.last_pool.borrow())?;
                let words = self
                    .backend
                    .argument_words(&heap.heap, index)
                    .map(|_| [self.backend.gpu_address(&b.buf, b.ptr), 0, u64::from(size)]);
                (words, Some(self.quick_stamp(record, memory, epoch, key)))
            }
            Quick::Nothing { .. }
                if !self.cache_mirrors || !self.mirror_cache.borrow().contains_key(&record) =>
            {
                (self.backend.argument_words(&heap.heap, index), None)
            }
            _ => return None,
        };
        let address = heap.addresses.borrow().is_some();
        let stride =
            heap.strides.borrow().is_some() && index < baremetal_shader::emit::HEAP_VIEWS as usize;
        let words = (address || stride).then(|| self.quick_table_words(index, kind, views));
        Some((
            generation,
            Slot {
                backend,
                address: words.filter(|_| address).map(|w| w.0),
                stride: words.filter(|_| stride).map(|w| [w.1, 0]),
                stamp,
            },
        ))
    }

    fn compare_quick(&self, heap: &NativeHeap<B>, index: usize, expected: Slot) {
        let views = baremetal_shader::emit::HEAP_VIEWS as usize;
        let read = |pages: &Pages<B>, at: usize| {
            // SAFETY: the table allocates these slots, and the CPU stores them as aligned dwords.
            unsafe { pages.ptr().cast::<u32>().add(at).read_volatile() }
        };
        let actual = Slot {
            backend: expected
                .backend
                .and_then(|_| self.backend.argument_words(&heap.heap, index)),
            address: heap
                .addresses
                .borrow()
                .as_ref()
                .map(|p| std::array::from_fn(|i| read(p, 8 * index + i))),
            stride: heap
                .strides
                .borrow()
                .as_ref()
                .filter(|_| index < views)
                .map(|p| [read(p, index), read(p, views + index)]),
            stamp: heap.mirrored.borrow().get(&index).cloned(),
        };
        if expected != actual {
            let differences = self.quick_run.differences.get() + 1;
            self.quick_run.differences.set(differences);
            if differences <= 64 {
                tracing::warn!(
                    differences,
                    heap = heap.start,
                    index,
                    ?expected,
                    ?actual,
                    "BAREMETAL_QUICK_RUN: descriptor mirror differs"
                );
            }
        }
    }
}
