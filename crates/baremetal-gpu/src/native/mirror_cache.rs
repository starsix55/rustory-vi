//! Content-addressed mirrors. Only successful decoding publishes an entry; replay retains the
//! backend allocation and reproduces the host's auxiliary tables and lifetime tracking too.
use super::*;

pub(super) use super::super::command_verify::PrepMode;

/// Native descriptor snapshots, kept here so the platform-neutral backend API need not change.
/// A snapshot owns everything needed to replay the entry after its original slot is overwritten.
pub trait DescriptorBackend: GraphicsBackend {
    type Descriptor: Clone;
    /// Raw argument words, where the backend exposes the descriptor layout used by batch check.
    fn argument_words(&self, _heap: &Self::Heap, _index: usize) -> Option<[u64; 3]> {
        None
    }
    /// Optional allocation identity used by the descriptor batch comparison.
    fn descriptor_allocation(&self, _heap: &Self::Heap, _index: usize) -> Option<usize> {
        None
    }
    fn buffer_allocation(&self, _buffer: &Self::Buffer) -> Option<usize> {
        None
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor;
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor);
    fn write_descriptor_batch(&self, heap: &Self::Heap, entries: &[(usize, Self::Descriptor)]) {
        for (index, entry) in entries {
            self.write_descriptor(heap, *index, entry);
        }
    }
    /// Whether two snapshots hold the same entry (#280's check); a backend that cannot tell says no.
    fn same_descriptor(&self, _: &Self::Descriptor, _: &Self::Descriptor) -> bool { false }
}

#[cfg(target_os = "macos")]
impl DescriptorBackend for baremetal_metal::metal::Metal {
    type Descriptor = baremetal_metal::gfx::Descriptor;
    fn argument_words(&self, heap: &Self::Heap, index: usize) -> Option<[u64; 3]> {
        Some(heap.argument_words(index))
    }
    fn descriptor_allocation(&self, heap: &Self::Heap, index: usize) -> Option<usize> {
        heap.argument_allocation(index)
    }
    fn buffer_allocation(&self, buffer: &Self::Buffer) -> Option<usize> {
        Some(self.buffer_allocation_identity(buffer))
    }
    fn capture_descriptor(&self, heap: &Self::Heap, index: usize) -> Self::Descriptor {
        heap.capture_descriptor(index)
    }
    fn write_descriptor(&self, heap: &Self::Heap, index: usize, entry: &Self::Descriptor) {
        self.write_descriptor(heap, index, entry);
    }
    fn write_descriptor_batch(&self, heap: &Self::Heap, entries: &[(usize, Self::Descriptor)]) {
        self.write_descriptor_batch(heap, entries);
    }
    fn same_descriptor(&self, a: &Self::Descriptor, b: &Self::Descriptor) -> bool { a == b }
}

pub(super) const CACHE_LIMIT: usize = 32768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) enum Miss { Cold, Evicted, Stale, Uncacheable, Disabled }

#[cfg(target_os = "macos")]
impl Miss {
    pub(super) fn metric(self) -> Metric {
        match self {
            Miss::Cold => Metric::MissCold, Miss::Evicted => Metric::MissEvicted,
            Miss::Stale => Metric::MissStale, Miss::Uncacheable => Metric::MissUncacheable,
            Miss::Disabled => Metric::MissDisabled,
        }
    }
}

/// Count on every exit, including failed resolution; a successful direct buffer can select
/// bypass after resolution reveals that it needed neither a span nor an alias validation.
pub(super) struct MissCounter {
    pub reason: Cell<Miss>,
    #[cfg(target_os = "macos")]
    kind: Option<Metric>,
}
impl Drop for MissCounter {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(kind) = self.kind {
            frame_time::count(self.reason.get().metric(), 1);
            frame_time::count(kind, 1);
        }
    }
}

pub(super) struct CachedMirror<E> {
    pub(super) stamp: Rc<MirrorStamp>,
    pub(super) meta: u16,
    pub(super) kind: HeapKind,
    pub(super) entry: E,
    pub(super) typed: Option<(E, bool)>,
    pub(super) pending: (bool, bool),
    pub(super) span: Option<SpanRef>,
    pub(super) title: Option<super::super::list::TitleView>,
    pub(super) image: Option<usize>,
    pub(super) twin_uav: Option<usize>,
    pub(super) twin_srv: Option<usize>,
    pub(super) depth_srv: Option<usize>,
    pub(super) stride: u32,
    /// The image metadata word (`descriptors::image_word`).
    pub(super) image_word: u32,
    pub(super) address: [u32; 8],
    /// Kept across a pool-table change ([`Self::restamp`]) with a followed range: the signature
    /// of the mappings under it is taken again before the next replay, since a mapping cut
    /// beside the view changes it though the view's own pages did not move.
    pub(super) resign: bool,
    /// Pool-table generation through which this snapshot has been verified untouched.
    pub(super) checked_memory: u64,
}

#[derive(Default)]
pub(super) struct CacheIndex {
    pub volatile: Vec<[u8; 12]>,
    pub titles: Vec<(usize, usize, [u8; 12])>,
    pub res_records: super::super::FxMap<usize, Vec<[u8; 12]>>,
    pub multi_resources: Vec<[u8; 12]>,
    pub floor_gen: u64,
    pub kept_gen: u64,
}

impl CacheIndex {
    #[inline]
    fn title_bounds(addr: u64, len: u64) -> (usize, usize) {
        const PAGE: u64 = 1 << 16;
        let start = (addr & !(PAGE - 1)) as usize;
        let end = (addr.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1)) as usize;
        (start, end)
    }

    pub(super) fn clear(&mut self) {
        self.volatile.clear();
        self.titles.clear();
        self.res_records.clear();
        self.multi_resources.clear();
    }

    pub(super) fn insert_entry<E>(&mut self, record: [u8; 12], c: &CachedMirror<E>) {
        if c.stamp.fixed_null {
            return;
        }
        if let Some((key, _)) = c.stamp.resources {
            let list = self.res_records.entry(key).or_default();
            if !list.contains(&record) {
                list.push(record);
            }
        } else {
            self.multi_resources.push(record);
        }
        let immune_texture =
            c.span.is_none() && c.title.is_none() && c.image.is_some() && c.stamp.resources.is_some();
        if immune_texture {
            return;
        }
        if c.span.is_none()
            && let Some((addr, len, Some(_))) = c.title
        {
            let (start, end) = Self::title_bounds(addr, len);
            self.titles.push((start, end, record));
        } else {
            self.volatile.push(record);
        }
    }

    pub(super) fn rebuild<E>(&mut self, cache: &super::super::FxMap<[u8; 12], CachedMirror<E>>) {
        self.clear();
        for (&record, c) in cache {
            self.insert_entry(record, c);
        }
    }
}

/// `BAREMETAL_MIRROR_CACHE_KEEP` (#537, an experiment): whether a change of the pool table keeps
/// the snapshots it cannot have touched ([`NativeHost::drop_moved_snapshots`]).
pub(super) fn keep_untouched() -> bool {
    let on = baremetal_core::switches::MIRROR_CACHE_KEEP.on();
    if on {
        tracing::info!("the mirror cache keeps the snapshots a pool-table change cannot have touched (BAREMETAL_MIRROR_CACHE_KEEP)");
    }
    on
}

impl<E> CachedMirror<E> {
    pub(super) fn current_memory(&self, memory: u64) -> bool {
        self.stamp.fixed_null || self.stamp.memory == memory
    }
}

impl<B: DescriptorBackend> NativeHost<B> {
    /// A successful quick write clears this state and publishes its stamp last. General mirrors
    /// remove or replace the stamp before installing any of it. Promotion needs a pending bit,
    /// which a quick buffer never sets. The stamp stays valid for cleanup across record changes.
    #[inline]
    pub(super) fn skip_quick_buffer_cleanup(&self, heap: &NativeHeap<B>, index: usize) -> bool {
        if self.quick_buffer_cleanup == PrepMode::Off
            || !heap.mirrored.borrow().get(&index).is_some_and(|s| s.quick_buffer)
        {
            return false;
        }
        if self.quick_buffer_cleanup == PrepMode::On {
            return true;
        }
        #[cfg(target_os = "macos")]
        {
            frame_time::count(Metric::QuickBufferCleanupCompared, 1);
            if !Self::quick_buffer_metadata_empty(heap, index) {
                frame_time::count(Metric::QuickBufferCleanupMismatch, 1);
            }
        }
        false
    }

    #[cfg(any(target_os = "macos", test))]
    pub(super) fn quick_buffer_metadata_empty(heap: &NativeHeap<B>, index: usize) -> bool {
        !heap.spanned.borrow().contains_key(&index)
            && !heap.unmapped.borrow().contains_key(&index)
            && !heap.shows_own_at(index)
            && !heap.twin_uavs.borrow().contains_key(&index)
            && !heap.twin_srvs.borrow().contains_key(&index)
            && !heap.depth_srvs.borrow().contains_key(&index)
            && !heap.typed_pending.borrow().has_slot_metadata(index)
            && heap.shown(index).is_none()
    }

    #[inline]
    pub(super) fn pool_mapping_signature(&self, mapping: &Mapping, generation: u64) -> Option<u64> {
        if !self.follow_pool_views {
            return None;
        }
        if self.pool_map_signature == PrepMode::On {
            return Some(PoolTable::single_mapping_signature(mapping));
        }
        let old = self.memory.signature(mapping.at, mapping.len);
        if self.pool_map_signature == PrepMode::Verify && generation == self.memory.generation() {
            #[cfg(target_os = "macos")]
            {
                frame_time::count(Metric::PoolMapSignatureCompared, 1);
                if old != Some(PoolTable::single_mapping_signature(mapping)) {
                    frame_time::count(Metric::PoolMapSignatureMismatch, 1);
                }
            }
        }
        old
    }

    /// The pool table moved from generation `since` to `generation`: drops the snapshots made
    /// under an earlier generation, since a snapshot holds what its record decoded to under the
    /// pool table of its own. The steady world changes the table about twice a frame with no
    /// pool released, and dropping them all had the frame's working set (about 3,000 views)
    /// decoded again each time (#537). With `BAREMETAL_MIRROR_CACHE_KEEP` the ones the change
    /// cannot have touched stay, stamped with this generation ([`CachedMirror::untouched`]); the
    /// ranges that changed come from the pool table's log. All go as before when the log does
    /// not reach back to `since`, or while a released pool is still to be forgotten
    /// ([`Self::forget_released`] then drops what names its buffers).
    pub(super) fn drop_moved_snapshots(
        &self,
        since: u64,
        generation: u64,
        pre_changed: Option<&[(usize, usize)]>,
    ) {
        let owned_changed;
        let changed = if self.cache_keep && since < generation && !self.memory.released_pending() {
            if let Some(c) = pre_changed {
                Some(c)
            } else {
                owned_changed = self.memory.changed_since(since);
                owned_changed.as_deref()
            }
        } else {
            None
        };
        let spans = self.spans.borrow();
        let mut dirty_res = self.dirty_cache_resources.borrow_mut();
        if let Some(changed) = changed {
            let mut cache = self.mirror_cache.borrow_mut();
            let mut index = self.mirror_cache_index.borrow_mut();
            if !dirty_res.is_empty() {
                let res_versions = self.resource_versions.borrow();
                for key in dirty_res.drain(..) {
                    if let Some(mut recs) = index.res_records.remove(&key) {
                        let cur_ver = res_versions.get(&key).copied().unwrap_or(0);
                        recs.retain(|record| {
                            let Some(c) = cache.get(record) else { return false };
                            let stale = c
                                .stamp
                                .resources
                                .is_some_and(|(k, v)| k == key && v != cur_ver);
                            if stale {
                                cache.remove(record);
                                self.note_cache_removal(*record, false);
                                false
                            } else {
                                true
                            }
                        });
                        if !recs.is_empty() {
                            index.res_records.insert(key, recs);
                        }
                    }
                }
            }
            if !index.volatile.is_empty() {
                let mut i = 0;
                while i < index.volatile.len() {
                    let record = index.volatile[i];
                    let remove = match cache.get(&record) {
                        Some(c) => {
                            let span_live = !c.span.is_some_and(|(key, version)| {
                                spans.get(&key).is_none_or(|s| s.version != version)
                            });
                            !(span_live && c.current_memory(generation))
                        }
                        None => {
                            index.volatile.swap_remove(i);
                            continue;
                        }
                    };
                    if remove {
                        cache.remove(&record);
                        self.note_cache_removal(record, false);
                        index.volatile.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
            if !changed.is_empty() && !index.titles.is_empty() {
                let cmin = changed[0].0;
                let cmax = changed.last().expect("non-empty").1;
                let mut i = 0;
                while i < index.titles.len() {
                    let (start, end, record) = index.titles[i];
                    let touched = end > cmin && start < cmax && {
                        let p = changed.partition_point(|&(_, ce)| ce <= start);
                        changed.get(p).is_some_and(|&(cs, _)| cs < end)
                    };
                    if !touched {
                        i += 1;
                        continue;
                    }
                    let remove = match cache.get(&record) {
                        Some(c) => {
                            let span_live = !c.span.is_some_and(|(key, version)| {
                                spans.get(&key).is_none_or(|s| s.version != version)
                            });
                            !(span_live && c.current_memory(generation))
                        }
                        None => {
                            index.titles.swap_remove(i);
                            continue;
                        }
                    };
                    if remove {
                        cache.remove(&record);
                        self.note_cache_removal(record, false);
                        index.titles.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
            if index.titles.len() > self.mirror_cache_limit.saturating_mul(2) {
                index.titles.retain(|(_, _, r)| cache.contains_key(r));
            }
            index.kept_gen = generation;
            return;
        }
        dirty_res.clear();
        let res_versions = self.resource_versions.borrow();
        let mut cache = self.mirror_cache.borrow_mut();
        cache.retain(|record, c| {
            let span_live = !c.span.is_some_and(|(key, version)| {
                spans.get(&key).is_none_or(|s| s.version != version)
            });
            let keep = span_live && c.current_memory(generation) && c.stamp.resources.is_none_or(|(key, version)| {
                res_versions.get(&key).copied().unwrap_or(0) == version
            });
            self.note_cache_removal(*record, keep);
            keep
        });
        let mut index = self.mirror_cache_index.borrow_mut();
        index.floor_gen = generation;
        index.kept_gen = generation;
        index.rebuild(&cache);
    }

    pub(super) fn forget_stale_spans(&self) {
        let spans = self.spans.borrow();
        self.mirror_cache.borrow_mut().retain(|record, c| {
            let keep = !c.span.is_some_and(|(key, version)| {
                spans.get(&key).is_none_or(|s| s.version != version)
            });
            self.note_cache_removal(*record, keep);
            keep
        });
    }

    /// Eviction/release must let cached allocations go too, even if the record is never read
    /// again. Multi-resource stamps use the global epoch and cannot outlive any release.
    pub(super) fn forget_cached_resource(&self, key: usize) {
        let mut cache = self.mirror_cache.borrow_mut();
        let mut index = self.mirror_cache_index.borrow_mut();
        if let Some(recs) = index.res_records.remove(&key) {
            for record in recs {
                if cache
                    .get(&record)
                    .is_some_and(|c| !c.stamp.fixed_null && c.stamp.resources.is_some_and(|(r, _)| r == key))
                {
                    cache.remove(&record);
                    self.note_cache_removal(record, false);
                }
            }
        }
        for record in index.multi_resources.drain(..) {
            if cache
                .get(&record)
                .is_some_and(|c| !c.stamp.fixed_null && c.stamp.resources.is_none())
            {
                cache.remove(&record);
                self.note_cache_removal(record, false);
            }
        }
    }

    pub(super) fn cached_mirror(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> Result<(), Miss> {
        self.cached_mirror_with(heap, index, record, memory, epoch, |entry| {
            self.backend.write_descriptor(&heap.heap, index, entry);
        })
    }

    fn validate_cached_entry(
        &self,
        c: &mut CachedMirror<B::Descriptor>,
        memory: u64,
        epoch: u64,
        floor_gen: u64,
        kept_gen: u64,
    ) -> bool {
        if self.stamp_current_cached(&c.stamp, memory, epoch, |k| self.resource_version(k)) {
            if c.stamp.memory != memory && !c.stamp.fixed_null {
                Rc::make_mut(&mut c.stamp).memory = memory;
            }
            c.checked_memory = memory;
            return true;
        }
        if self.cache_keep
            && !c.stamp.fixed_null
            && c.checked_memory >= floor_gen
            && kept_gen == memory
            && self.stamp_current_with(&c.stamp, c.stamp.memory, epoch, None, |k| {
                self.resource_version(k)
            })
        {
            if c.stamp.memory != memory {
                Rc::make_mut(&mut c.stamp).memory = memory;
                c.resign |= c.title.is_some();
            }
            c.checked_memory = memory;
            return true;
        }
        false
    }

    pub(super) fn cached_mirror_with(
        &self,
        heap: &NativeHeap<B>,
        index: usize,
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        write_desc: impl FnOnce(&B::Descriptor),
    ) -> Result<(), Miss> {
        if !self.cache_mirrors { return Err(Miss::Disabled); }
        let mut cache = self.mirror_cache.borrow_mut();
        let Some(c) = cache.get_mut(&record) else {
            return Err(self.mirror_misses.borrow().get(&record).copied().unwrap_or(Miss::Cold));
        };
        let (floor_gen, kept_gen) = {
            let idx = self.mirror_cache_index.borrow();
            (idx.floor_gen, idx.kept_gen)
        };
        if c.kind != heap.kind
            || !self.validate_cached_entry(c, memory, epoch, floor_gen, kept_gen)
            || c.span.is_some_and(|(key, version)| self.spans.borrow().get(&key).is_none_or(|s| s.version != version))
        {
            self.note_cache_removal(record, false);
            cache.remove(&record);
            return Err(Miss::Stale);
        }
        if c.resign {
            // What a decode would note of the view now; no mapping under it: decode after all.
            if let Some((addr, len, _)) = c.title {
                let Some(signature) = self.alias_signature(addr, len) else {
                    self.note_cache_removal(record, false);
                    cache.remove(&record);
                    return Err(Miss::Stale);
                };
                c.title = Some((addr, len, Some(signature)));
            }
            c.resign = false;
        }
        self.observe_cache_record(record);
        write_desc(&c.entry);
        if let Some(pages) = &*heap.addresses.borrow() {
            pages.write_at(8 * index, &c.address);
        }
        if let Some(pages) = &*heap.strides.borrow() {
            Self::write_stride_words(pages, index, c.stride, c.image_word);
        }
        let old_meta = heap.swap_mirrored(index, (*c.stamp).clone());
        let clear = old_meta & !c.meta;
        if clear & META_AUX != 0 {
            Self::forget_views_meta(heap, index, clear);
        }
        if let Some(span) = c.span {
            heap.spanned.borrow_mut().insert(index, span);
            heap.note_aux(META_SPANNED);
        }
        if let Some(title) = c.title {
            heap.title_views.borrow_mut().insert(index, title);
        } else if clear & META_TITLE != 0 {
            let mut title = heap.title_views.borrow_mut();
            if !title.is_empty() { title.remove(&index); }
        }
        if let Some(key) = c.twin_uav {
            heap.twin_uavs.borrow_mut().insert(index, key);
            heap.note_aux(META_TWIN_UAV);
        }
        if let Some(key) = c.twin_srv {
            heap.twin_srvs.borrow_mut().insert(index, key);
            heap.note_aux(META_TWIN_SRV);
        }
        if let Some(key) = c.depth_srv {
            heap.depth_srvs.borrow_mut().insert(index, key);
            heap.note_aux(META_DEPTH_SRV);
        }
        if c.image.is_some() || clear & META_IMAGE != 0 {
            heap.shows(index, c.image);
        }
        if c.pending.0 || c.pending.1 || clear & META_TYPED != 0 {
            heap.typed_pending.borrow_mut().set(index, c.pending.0, c.pending.1);
        }
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        Ok(())
    }

    pub(super) fn cache_mirror(&self, heap: &NativeHeap<B>, index: usize, stamp: &Rc<MirrorStamp>, view: &crate::descriptor::View) {
        if !self.cache_mirrors { return; }
        self.observe_cache_record(stamp.record);
        let pending = heap.typed_pending.borrow();
        let c = CachedMirror {
            stamp: stamp.clone(),
            meta: stamp.meta,
            kind: heap.kind,
            entry: self.backend.capture_descriptor(&heap.heap, index),
            typed: None,
            pending: (pending.contains(index), pending.is_explicit(index)),
            span: heap.spanned.borrow().get(&index).copied(),
            title: heap.title_views.borrow().get(&index).copied(),
            image: heap.shown(index),
            twin_uav: heap.twin_uavs.borrow().get(&index).copied(),
            twin_srv: heap.twin_srvs.borrow().get(&index).copied(),
            depth_srv: heap.depth_srvs.borrow().get(&index).copied(),
            stride: self.stride_word(Some(view)),
            image_word: self.image_word(view),
            address: self.address_words(Some(view)),
            resign: false,
            checked_memory: stamp.memory,
        };
        let mut cache = self.mirror_cache.borrow_mut();
        let mut idx = self.mirror_cache_index.borrow_mut();
        // A fixed bound on retained allocations as well as CPU metadata. Resetting on overflow
        // avoids a second hash lookup / LRU mutation on every hit.
        if cache.len() >= self.mirror_cache_limit {
            #[cfg(target_os = "macos")]
            if self.trace_mirrors {
                frame_time::count(Metric::CacheEvictions, cache.len() as u64);
                self.mirror_misses.borrow_mut().extend(cache.keys().map(|r| (*r, Miss::Evicted)));
            }
            cache.clear();
            idx.clear();
        }
        self.mirror_misses.borrow_mut().remove(&stamp.record);
        idx.insert_entry(stamp.record, &c);
        cache.insert(stamp.record, c);
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::maximum(Metric::CacheEntriesMax, cache.len() as u64); }
    }

    pub(super) fn observe_cache_record(&self, record: [u8; 12]) {
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            let frame = crate::frame::current();
            let mut working = self.cache_working.borrow_mut();
            if working.0 != frame { working.0 = frame; working.1.clear(); }
            if working.1.insert(record) { frame_time::count(Metric::CacheWorking, 1); }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = record;
    }

    pub(super) fn note_cache_removal(&self, record: [u8; 12], keep: bool) {
        #[cfg(target_os = "macos")]
        if !keep && self.trace_mirrors { self.mirror_misses.borrow_mut().insert(record, Miss::Stale); }
        #[cfg(not(target_os = "macos"))]
        let _ = (record, keep);
    }

    pub(super) fn miss_counter(&self, reason: Miss, decoded: Option<&Decoded>, view: Option<&crate::descriptor::View>, nothing: Nothing) -> MissCounter {
        #[cfg(target_os = "macos")]
        let kind = self.trace_mirrors.then(|| match decoded {
            Some(Decoded::Buffer { addr: 0, .. }) => Metric::MissNull,
            Some(Decoded::Buffer { .. }) if matches!(view, Some(crate::descriptor::View::Constant(..))) => Metric::MissConstant,
            Some(Decoded::Buffer { .. }) if view.is_some_and(|v| typed_buffer(v, &self.resources.borrow()).is_some()) => Metric::MissTyped,
            Some(Decoded::Buffer { .. }) => Metric::MissBuffer,
            Some(Decoded::Image { .. }) => Metric::MissImage,
            Some(Decoded::Sampler { .. }) => Metric::MissSampler,
            None => nothing.metric(),
        });
        #[cfg(not(target_os = "macos"))]
        let _ = (view, nothing);
        MissCounter {
            reason: Cell::new(if reason == Miss::Cold && decoded.is_none() { Miss::Uncacheable } else { reason }),
            #[cfg(target_os = "macos")]
            kind,
        }
    }

    pub(super) fn cached_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], memory: u64, epoch: u64) -> bool {
        if !self.cache_mirrors { return false; }
        let mut cache = self.mirror_cache.borrow_mut();
        let Some(c) = cache.get_mut(&record) else { return false };
        let (floor_gen, kept_gen) = {
            let idx = self.mirror_cache_index.borrow();
            (idx.floor_gen, idx.kept_gen)
        };
        if !self.validate_cached_entry(c, memory, epoch, floor_gen, kept_gen) { return false; }
        let Some((entry, typed)) = &c.typed else { return false };
        self.backend.write_descriptor(&heap.heap, index, entry);
        self.typed_views.set(self.typed_views.get() + u64::from(*typed));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors { frame_time::count(Metric::MirrorCached, 1); }
        true
    }

    pub(super) fn cache_typed(&self, heap: &NativeHeap<B>, index: usize, record: [u8; 12], typed: bool) {
        if self.cache_mirrors && let Some(c) = self.mirror_cache.borrow_mut().get_mut(&record) {
            c.typed = Some((self.backend.capture_descriptor(&heap.heap, index), typed));
        }
    }
}
