//! Ordered table mirrors with heap state borrowed across consecutive quick entries.
use super::descriptor_batch::RawWrites;
use super::mirror_cache::PrepMode;
use super::*;

type Classified = (usize, [u8; 12], Quick);
pub(super) type Views = Vec<(usize, crate::descriptor::View)>;
type TableWords = ([u32; 8], u32);

#[derive(Clone, Copy, Default)]
pub(super) struct QuickHint<'a> {
    pub pool: Option<&'a super::addr::Mapping>,
    pub view: Option<&'a crate::descriptor::View>,
}

/// Compact `'static` reference into a submission's prepared off-lock table so `NativeHost`
/// can reuse its `quick_hints` scratch buffer across tables with zero per-table allocations.
#[derive(Clone, Copy, Debug)]
pub(in crate::native) struct HintRef {
    pub unique_idx: u32,
    pub pool_ok: bool,
}

impl HintRef {
    pub(in crate::native) const NONE: Self = Self {
        unique_idx: u32::MAX,
        pool_ok: false,
    };

    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn resolve<'a>(
        self,
        offlock: Option<&'a crate::native::packet_prep_remirror::Prepared>,
    ) -> QuickHint<'a> {
        let Some(prep) = offlock else {
            return QuickHint::default();
        };
        if self.unique_idx >= crate::native::packet_prep_remirror::UNIQUE_FOREIGN {
            return QuickHint::default();
        }
        let u = &prep.unique[self.unique_idx as usize];
        QuickHint {
            pool: self.pool_ok.then_some(u.pool.as_ref()).flatten(),
            view: u.view.as_ref(),
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    pub(super) fn resolve(self, _offlock: Option<&()>) -> QuickHint<'static> {
        QuickHint::default()
    }
}

impl Default for HintRef {
    fn default() -> Self {
        Self::NONE
    }
}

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

struct LazyAux<'a, B: GraphicsBackend> {
    heap: &'a NativeHeap<B>,
    spanned: Option<std::cell::RefMut<'a, crate::native::entries::Entries<crate::native::host::SpanRef>>>,
    unmapped: Option<std::cell::RefMut<'a, std::collections::BTreeMap<usize, (u64, u64)>>>,
    own: Option<std::cell::RefMut<'a, crate::native::list::OwnShown>>,
    uavs: Option<std::cell::RefMut<'a, crate::native::entries::Entries<usize>>>,
    srvs: Option<std::cell::RefMut<'a, crate::native::entries::Entries<usize>>>,
    depth: Option<std::cell::RefMut<'a, crate::native::entries::Entries<usize>>>,
    checked: bool,
    active_mask: u16,
}

impl<'a, B: GraphicsBackend> LazyAux<'a, B> {
    fn new(heap: &'a NativeHeap<B>) -> Self {
        Self {
            heap,
            spanned: None,
            unmapped: None,
            own: None,
            uavs: None,
            srvs: None,
            depth: None,
            checked: false,
            active_mask: 0,
        }
    }

    #[inline]
    fn ensure_mask(&mut self) -> u16 {
        if !self.checked {
            let bits = self.heap.aux_bits.get();
            let mut mask = 0u16;
            if bits != 0 {
                if bits & META_SPANNED != 0 && !self.spanned_mut().is_empty() {
                    mask |= META_SPANNED;
                }
                if bits & META_UNMAPPED != 0 && !self.unmapped_mut().is_empty() {
                    mask |= META_UNMAPPED;
                }
                if bits & META_OWN != 0 && !self.own_mut().of.is_empty() {
                    mask |= META_OWN;
                }
                if bits & META_TWIN_UAV != 0 && !self.uavs_mut().is_empty() {
                    mask |= META_TWIN_UAV;
                }
                if bits & META_TWIN_SRV != 0 && !self.srvs_mut().is_empty() {
                    mask |= META_TWIN_SRV;
                }
                if bits & META_DEPTH_SRV != 0 && !self.depth_mut().is_empty() {
                    mask |= META_DEPTH_SRV;
                }
                if mask != bits {
                    self.heap.aux_bits.set(mask);
                }
            }
            self.active_mask = mask;
            self.checked = true;
        }
        self.active_mask
    }

    #[inline]
    fn forget_slot_meta(&mut self, index: usize, mask: u16) {
        let mut clear = mask & META_AUX;
        if clear == 0 {
            return;
        }
        clear &= self.ensure_mask();
        if clear == 0 {
            return;
        }
        if clear & META_SPANNED != 0 {
            self.spanned_mut().remove(&index);
        }
        if clear & META_UNMAPPED != 0 {
            let unmapped = self.unmapped_mut();
            if unmapped.remove(&index).is_some() && unmapped.is_empty() {
                self.heap.clear_unmapped_bounds();
            }
        }
        if clear & META_OWN != 0 {
            self.own_mut().of.remove(&index);
        }
        if clear & META_TWIN_UAV != 0 {
            self.uavs_mut().remove(&index);
        }
        if clear & META_TWIN_SRV != 0 {
            self.srvs_mut().remove(&index);
        }
        if clear & META_DEPTH_SRV != 0 {
            self.depth_mut().remove(&index);
        }
    }

    #[inline]
    fn spanned_mut(&mut self) -> &mut crate::native::entries::Entries<crate::native::host::SpanRef> {
        self.spanned.get_or_insert_with(|| self.heap.spanned.borrow_mut())
    }

    #[inline]
    fn unmapped_mut(&mut self) -> &mut std::collections::BTreeMap<usize, (u64, u64)> {
        self.unmapped.get_or_insert_with(|| self.heap.unmapped.borrow_mut())
    }

    #[inline]
    fn own_mut(&mut self) -> &mut crate::native::list::OwnShown {
        self.own.get_or_insert_with(|| self.heap.own_buffers.borrow_mut())
    }

    #[inline]
    fn uavs_mut(&mut self) -> &mut crate::native::entries::Entries<usize> {
        self.uavs.get_or_insert_with(|| self.heap.twin_uavs.borrow_mut())
    }

    #[inline]
    fn srvs_mut(&mut self) -> &mut crate::native::entries::Entries<usize> {
        self.srvs.get_or_insert_with(|| self.heap.twin_srvs.borrow_mut())
    }

    #[inline]
    fn depth_mut(&mut self) -> &mut crate::native::entries::Entries<usize> {
        self.depth.get_or_insert_with(|| self.heap.depth_srvs.borrow_mut())
    }
}

#[cfg(target_os = "macos")]
type OfflockRef<'a> = Option<&'a crate::native::packet_prep_remirror::Prepared>;
#[cfg(not(target_os = "macos"))]
type OfflockRef<'a> = Option<&'a ()>;

impl<B: DescriptorBackend> NativeHost<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_quick<'a>(
        &self,
        heap: &NativeHeap<B>,
        mut entries: &[Classified],
        views: &Views,
        offlock: OfflockRef<'_>,
        mut hints: &[HintRef],
        pre_mem_epoch: u64,
        raw: &mut RawWrites<'a, B>,
        deps: (u64, u64),
        mode: PrepMode,
        mut ordered: impl FnMut(Classified, QuickHint<'_>, &mut RawWrites<'a, B>),
    ) -> Option<usize> {
        while !entries.is_empty() {
            if mode == PrepMode::On {
                let n = self.quick_run_prefix(heap, entries, views, offlock, hints, pre_mem_epoch, raw, deps);
                if n != 0 && self.resources_epoch.get() != deps.1 {
                    return Some(entries[n - 1].0 + 1);
                }
                entries = &entries[n..];
                hints = &hints[n.min(hints.len())..];
            }
            let Some(&entry) = entries.first() else { break };
            let hint = hints.first().copied().unwrap_or_default().resolve(offlock);
            let expected = (mode == PrepMode::Verify)
                .then(|| self.predict_quick(heap, entry, views, deps))
                .flatten();
            ordered(entry, hint, raw);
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
            if !hints.is_empty() {
                hints = &hints[1..];
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn quick_run_prefix(
        &self,
        heap: &NativeHeap<B>,
        entries: &[Classified],
        views: &Views,
        offlock: OfflockRef<'_>,
        hints: &[HintRef],
        pre_mem_epoch: u64,
        raw: &mut RawWrites<'_, B>,
        (memory, epoch): (u64, u64),
    ) -> usize {
        let (mut mirrored, mut pending) =
            (heap.mirrored.borrow_mut(), heap.pending_mirror.borrow_mut());
        let (addresses, strides) = (heap.addresses.borrow(), heap.strides.borrow());
        let mut title = heap.title_views.borrow_mut();
        let (mut typed, mut images) = (heap.typed_pending.borrow_mut(), heap.images.borrow_mut());
        let mut aux = LazyAux::new(heap);
        let tables = |pos: usize, index, kind| {
            if addresses.is_some() || strides.is_some() {
                let (address, stride) = self.quick_table_words(
                    index,
                    kind,
                    views,
                    hints.get(pos).copied().unwrap_or_default().resolve(offlock).view,
                );
                if let Some(pages) = &*addresses {
                    pages.write_at(8 * index, &address);
                }
                if let Some(pages) = &*strides {
                    Self::write_stride_words(pages, index, stride, 0);
                }
            }
        };
        let mut pool = self.last_pool.borrow_mut();
        let mut snapshots = self.cache_mirrors.then(|| self.mirror_cache.borrow_mut());
        let resource_versions = self.resource_versions.borrow();
        let mut spans_guard = None;
        let skip_clean = self.quick_buffer_cleanup == PrepMode::On;
        let mut processed = 0;
        for (pos, &(index, record, kind)) in entries.iter().enumerate() {
            match kind {
                Quick::Buffer {
                    addr,
                    size,
                    key,
                    constant,
                    ..
                } => {
                    let buffer = match self.quick_buffer(addr, size, &pool) {
                        Some(b) => b,
                        None => match hints
                            .get(pos)
                            .copied()
                            .unwrap_or_default()
                            .resolve(offlock)
                            .pool
                            .filter(|_| memory == pre_mem_epoch)
                            .and_then(|m| self.quick_buffer_seed(addr, size, m, &mut pool))
                        {
                            Some(b) => b,
                            None => {
                                // Let the ordered path drain releases or resolve a new pool or span
                                // once these borrows have been dropped.
                                break;
                            }
                        },
                    };
                    if buffer.pool_way != 0 {
                        pool.hits.swap(0, buffer.pool_way);
                    }
                    #[cfg(target_os = "macos")]
                    if self.trace_mirrors {
                        frame_time::count(Metric::PoolLast, 1);
                    }
                    let mut stamp = Self::quick_stamp_with_res(
                        record,
                        memory,
                        epoch,
                        key.map(|k| (k, resource_versions.get(&k).copied().unwrap_or(0))),
                    );
                    let new_meta = if buffer.sig.is_some() { META_TITLE } else { 0 };
                    stamp.meta = new_meta;
                    stamp.mem_followed = self.follow_pool_views && buffer.sig.is_some();
                    let old_meta = mirrored
                        .insert(index, stamp)
                        .map_or(META_ALL, |s| s.meta());
                    let clear = if skip_clean { old_meta } else { META_ALL } & !new_meta;
                    if clear & META_AUX != 0 {
                        aux.forget_slot_meta(index, clear);
                    }
                    tables(pos, index, kind);
                    if let Some(sig) = buffer.sig {
                        title.insert(index, (addr, u64::from(size), Some(sig)));
                    } else if clear & META_TITLE != 0 && !title.is_empty() {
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
                    if clear & META_TYPED != 0 && typed.has_slot_metadata(index) {
                        typed.set(index, false, false);
                    }
                    if clear & META_IMAGE != 0 {
                        images.of.remove(&index);
                    }
                    if !pending.is_empty() {
                        pending.remove(&index);
                    }
                    self.count_quick(record, None, constant);
                }
                Quick::Nothing { kind: reason, .. }
                    if matches!(
                        reason,
                        crate::native::host::Nothing::Empty | crate::native::host::Nothing::Foreign
                    ) || !snapshots.as_ref().is_some_and(|c| c.contains_key(&record)) =>
                {
                    let old_meta = mirrored
                        .remove(&index)
                        .map_or(META_ALL, |s| s.meta());
                    let clear = if skip_clean { old_meta } else { META_ALL };
                    if clear & META_AUX != 0 {
                        aux.forget_slot_meta(index, clear);
                    }
                    tables(pos, index, kind);
                    pending.insert(index, (record, memory, epoch));
                    self.count_quick(record, Some(reason), false);
                }
                Quick::General => {
                    let Some(c) = snapshots.as_mut().and_then(|cache| cache.get_mut(&record)) else {
                        break;
                    };
                    if c.kind != heap.kind
                        || !self.stamp_current_cached(&c.stamp, memory, epoch, |k| {
                            resource_versions.get(&k).copied().unwrap_or(0)
                        })
                    {
                        break;
                    }
                    if c.resign {
                        if let Some((addr, len, _)) = c.title {
                            let Some(signature) = self.alias_signature(addr, len) else {
                                break;
                            };
                            c.title = Some((addr, len, Some(signature)));
                        }
                        c.resign = false;
                    }
                    if let Some((key, version)) = c.span {
                        let spans = spans_guard.get_or_insert_with(|| self.spans.borrow());
                        if !spans.get(&key).is_some_and(|s| s.version == version) {
                            break;
                        }
                    }
                    if self.trace_mirrors {
                        self.observe_cache_record(record);
                    }
                    raw.write_descriptor(self, heap, index, &c.entry);
                    if let Some(pages) = &*addresses {
                        pages.write_at(8 * index, &c.address);
                    }
                    if let Some(pages) = &*strides {
                        Self::write_stride_words(pages, index, c.stride, c.image_word);
                    }
                    let old_meta = mirrored
                        .insert(index, (*c.stamp).clone())
                        .map_or(META_ALL, |s| s.meta());
                    let clear = old_meta & !c.meta;
                    if clear & META_AUX != 0 {
                        aux.forget_slot_meta(index, clear);
                    }
                    if let Some(span) = c.span {
                        aux.spanned_mut().insert(index, span);
                        aux.active_mask |= META_SPANNED;
                        heap.note_aux(META_SPANNED);
                    }
                    if let Some(tv) = c.title {
                        title.insert(index, tv);
                    } else if clear & META_TITLE != 0 && !title.is_empty() {
                        title.remove(&index);
                    }
                    if let Some(k) = c.twin_uav {
                        aux.uavs_mut().insert(index, k);
                        aux.active_mask |= META_TWIN_UAV;
                        heap.note_aux(META_TWIN_UAV);
                    }
                    if let Some(k) = c.twin_srv {
                        aux.srvs_mut().insert(index, k);
                        aux.active_mask |= META_TWIN_SRV;
                        heap.note_aux(META_TWIN_SRV);
                    }
                    if let Some(k) = c.depth_srv {
                        aux.depth_mut().insert(index, k);
                        aux.active_mask |= META_DEPTH_SRV;
                        heap.note_aux(META_DEPTH_SRV);
                    }
                    if c.image.is_some() || clear & META_IMAGE != 0 {
                        images.shows_mut(index, c.image);
                    }
                    if c.pending.0 || c.pending.1 || (clear & META_TYPED != 0 && typed.has_slot_metadata(index)) {
                        typed.set(index, c.pending.0, c.pending.1);
                    }
                    if !pending.is_empty() {
                        pending.remove(&index);
                    }
                    #[cfg(target_os = "macos")]
                    if self.trace_mirrors {
                        frame_time::count(Metric::MirrorCached, 1);
                    }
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
        if processed != 0 {
            heap.bump_mirror_epoch();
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

    fn quick_buffer_seed(
        &self,
        addr: u64,
        size: u32,
        m: &super::addr::Mapping,
        pool: &mut PoolHits<B::Buffer>,
    ) -> Option<Buffer<B::Buffer>> {
        if !self.fast_buffers || self.quick_buffer_cleanup == PrepMode::Verify {
            return None;
        }
        let generation = self.memory.generation();
        if generation != self.release_generation.get() {
            return None;
        }
        let end = addr.checked_add(u64::from(size.max(1)))?;
        if !(m.at <= addr && end <= m.at.saturating_add(m.len)) {
            return None;
        }
        let buf = self.pool_buffer(m.pool, m.base, m.pool_len as usize).ok()?;
        let sig_of_mapping = if self.follow_pool_views {
            if size != 0 {
                let (base, aend) = Self::alias_range(addr, u64::from(size))?;
                if base < m.at || aend > m.at.saturating_add(m.len) {
                    return None;
                }
            }
            self.pool_mapping_signature(m, generation)
        } else {
            None
        };
        let ways = if self.dense_entries { POOL_WAYS } else { 1 };
        if pool.generation != generation {
            *pool = PoolHits {
                generation,
                hits: Default::default(),
            };
        }
        pool.hits[..ways].rotate_right(1);
        pool.hits[0] = Some((*m, buf.clone(), sig_of_mapping));
        #[cfg(target_os = "macos")]
        if self.trace_mirrors {
            frame_time::count(Metric::PoolSearch, 1);
        }
        let ptr = (m.base as u64 + m.offset + addr - m.at) as *const u8;
        let sig = if !self.follow_pool_views || size == 0 {
            None
        } else {
            Some(sig_of_mapping?)
        };
        Some(Buffer {
            buf,
            ptr,
            sig,
            pool_way: 0,
        })
    }

    #[inline]
    fn quick_table_words(
        &self,
        index: usize,
        kind: Quick,
        views: &Views,
        hint_view: Option<&crate::descriptor::View>,
    ) -> TableWords {
        match kind {
            Quick::Buffer { words: Some(words), .. } | Quick::Nothing { words: Some(words), .. } => {
                words
            }
            _ => {
                // Only undecoded views need the saved description. Read object metadata after
                // releasing the view-record lock, as in mirror_quick_with.
                let view = hint_view.or_else(|| {
                    views
                        .binary_search_by_key(&index, |(i, _)| *i)
                        .ok()
                        .map(|i| &views[i].1)
                });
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
        Self::quick_stamp_with_res(
            record,
            memory,
            epoch,
            key.map(|k| (k, self.resource_version(k))),
        )
    }

    #[inline]
    pub(super) fn quick_stamp_with_res(
        record: [u8; 12],
        memory: u64,
        epoch: u64,
        resources: Option<(usize, u64)>,
    ) -> MirrorStamp {
        MirrorStamp {
            record,
            memory,
            fixed_null: false,
            quick_buffer: true,
            no_resources: resources.is_none(),
            no_memory: false,
            mem_followed: false,
            meta: 0,
            resources,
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
                let mut stamp = self.quick_stamp(record, memory, epoch, key);
                if b.sig.is_some() {
                    stamp.meta = META_TITLE;
                    stamp.mem_followed = self.follow_pool_views;
                }
                (words, Some(stamp))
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
        let words = (address || stride).then(|| self.quick_table_words(index, kind, views, None));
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
