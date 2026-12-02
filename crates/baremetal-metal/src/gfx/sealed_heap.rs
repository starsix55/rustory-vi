//! A descriptor generation owned by the packet and each command buffer that uses it (#745).

use super::{Heap, RESIDENCY, RawRes, Res, TextureObject};
use crate::metal::{FxBuild, Metal};
use crate::resources::HeapKind;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLResidencySet, MTLResource,
    MTLSamplerState,
};
use std::collections::HashSet;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

type SamplerObject = Retained<ProtocolObject<dyn MTLSamplerState>>;
type DescriptorWords = [u64; 3];

/// Shared `MTLResidencySet` handle whose mutations and command-buffer attachments serialize under
/// `lock`, and whose GPU residency teardown runs only after every heap and sealed lease drops.
pub(crate) struct ResidencySet {
    pub(super) raw: Retained<ProtocolObject<dyn MTLResidencySet>>,
    requested: bool,
    pub(crate) lock: Mutex<()>,
}

// SAFETY: `MTLResidencySet` objective-c calls are serialized by `lock` between live commits and
// worker `useResidencySet` calls; `Drop` only runs when the final `Arc` owner vanishes.
unsafe impl Send for ResidencySet {}
unsafe impl Sync for ResidencySet {}

impl ResidencySet {
    pub(crate) fn new(raw: Retained<ProtocolObject<dyn MTLResidencySet>>, requested: bool) -> Self {
        Self {
            raw,
            requested,
            lock: Mutex::new(()),
        }
    }
}

impl Deref for ResidencySet {
    type Target = ProtocolObject<dyn MTLResidencySet>;

    fn deref(&self) -> &Self::Target {
        &self.raw
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        super::retire_residency_set(&self.raw, self.requested);
    }
}

/// Published descriptor bytes and the Metal objects they name. Clone this lease when handing a
/// ready packet to another thread. Each committed command buffer takes its own lease.
/// Queue dependencies still order writes to the resources named by the descriptors.
#[derive(Clone)]
pub struct SealedHeap(Arc<Generation>);

struct Slot {
    index: usize,
    allocation: RawRes,
    read_only: bool,
}

// SAFETY: `raw_res` points into objects held alive in `_allocations` for the entire lifetime of
// `Generation`.
struct Generation {
    // Must drop before `buffer`, `_alloc_chunks`, `_allocations`, `_view_pages`, `_views`, and
    // `_samplers` so allocations remain valid until `ResidencySet` detaches them.
    set: Option<Arc<ResidencySet>>,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    gpu_address: u64,
    kind: HeapKind,
    count: usize,
    alloc_count: usize,
    slots: Box<[Slot]>,
    read_only_resources: Box<[RawRes]>,
    writable_resources: Box<[RawRes]>,
    _alloc_chunks: Box<[Arc<[Res]>]>,
    _allocations: Option<Arc<[Res]>>,
    _view_pages: Box<[Arc<[TextureObject]>]>,
    _views: Option<Arc<[TextureObject]>>,
    _samplers: Arc<[SamplerObject]>,
}

// SAFETY: The generation contains no Rust state shared with its writable heap. Metal handles
// are retained here and their descriptor metadata is immutable. Only the last lease can tear
// down the residency set, synchronized by `RESIDENCY` and `ResidencySet::lock`.
unsafe impl Send for Generation {}
unsafe impl Sync for Generation {}

fn build_generation(
    metal: &Metal,
    heap: &Heap,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    set: Option<Arc<ResidencySet>>,
    always_build_slots: bool,
) -> Generation {
    let need_slices = set.is_none();
    let (read_only_resources, writable_resources) = if need_slices {
        heap.with_slices(|ro, rw| (Box::from(ro), Box::from(rw)))
    } else {
        (Box::default(), Box::default())
    };

    let need_slots = always_build_slots || need_slices;
    let need_views = need_slots || heap.typed_views.get() > 0;

    let (alloc_chunks, allocations, alloc_count) = match &heap.dense {
        Some(dense) => {
            let mut cache = heap.cached_alloc_chunks.borrow_mut();
            let (chunks, total) = dense.borrow_mut().sync_alloc_chunks(&mut cache);
            (chunks, None, total)
        }
        None => {
            if always_build_slots
                || heap.alloc_cache_dirty.replace(false)
                || heap.cached_allocations.borrow().is_none()
            {
                let mut list = Vec::with_capacity(heap.named_allocations());
                heap.each_allocation(|_, allocation| list.push(allocation.clone()));
                *heap.cached_allocations.borrow_mut() = Some(Arc::from(list));
            }
            let cached = heap.cached_allocations.borrow().as_ref().expect("cached").clone();
            let count = cached.len();
            (Box::default(), Some(cached), count)
        }
    };

    let mut slots = Vec::new();
    let (view_pages, views) = if need_slots {
        let mut collected_views = Vec::new();
        let mut seen_views = HashSet::with_hasher(FxBuild::default());
        let read_only = heap.read_only.borrow();
        let mut record = |index: usize, allocation: &Res, view: Option<&TextureObject>| {
            if let Some(view) = view
                && seen_views.insert(Retained::as_ptr(view) as usize)
            {
                collected_views.push(view.clone());
            }
            slots.push(Slot {
                index,
                allocation: NonNull::from(&**allocation),
                read_only: read_only.contains(&index),
            });
        };
        if let Some(dense) = &heap.dense {
            for (index, _, allocation, view) in dense.borrow().iter() {
                record(index, allocation, view);
            }
        } else {
            let refs = heap.refs.borrow();
            let mut entries: Vec<_> = refs.iter().collect();
            entries.sort_unstable_by_key(|&(&index, _)| index);
            for (&index, entry) in entries {
                record(index, &entry.0, entry.1.as_ref());
            }
        }
        (Box::default(), Some(Arc::from(collected_views)))
    } else if need_views {
        match &heap.dense {
            Some(dense) => {
                let mut cache = heap.cached_view_pages.borrow_mut();
                let pages = dense
                    .borrow_mut()
                    .sync_view_pages(&mut cache, |view| Retained::as_ptr(view) as usize);
                (pages, None)
            }
            None => {
                if heap.view_cache_dirty.replace(false) || heap.cached_views.borrow().is_none() {
                    let mut seen_views = HashSet::with_hasher(FxBuild::default());
                    let mut collected = Vec::new();
                    for entry in heap.refs.borrow().values() {
                        if let Some(view) = &entry.1
                            && seen_views.insert(Retained::as_ptr(view) as usize)
                        {
                            collected.push(view.clone());
                        }
                    }
                    *heap.cached_views.borrow_mut() = Some(Arc::from(collected));
                }
                (Box::default(), heap.cached_views.borrow().clone())
            }
        }
    } else {
        (Box::default(), None)
    };

    let samplers = if heap.kind == HeapKind::Sampler {
        let epoch = metal.samplers_epoch.get();
        let mut cached = heap.cached_samplers.borrow_mut();
        if always_build_slots || cached.0 != epoch {
            let list: Arc<[SamplerObject]> = Arc::from(
                metal
                    .samplers
                    .borrow()
                    .iter()
                    .map(|(_, s)| s.clone())
                    .collect::<Vec<_>>(),
            );
            *cached = (epoch, list);
        }
        cached.1.clone()
    } else {
        Arc::from([])
    };

    Generation {
        set,
        gpu_address: buffer.gpuAddress(),
        buffer,
        kind: heap.kind,
        count: heap.count,
        alloc_count,
        slots: slots.into_boxed_slice(),
        read_only_resources,
        writable_resources,
        _alloc_chunks: alloc_chunks,
        _allocations: allocations,
        _view_pages: view_pages,
        _views: views,
        _samplers: samplers,
    }
}

impl Metal {
    /// Consume a writable generation before its first GPU use. An already published heap or a
    /// heap whose residency could not be finalized is returned to the ordered path.
    pub fn seal_heap(&self, mut heap: Heap) -> Result<SealedHeap, Box<Heap>> {
        if heap.published.get() || RESIDENCY.changes().is_none() {
            return Err(Box::new(heap));
        }
        if heap.dirty.get() {
            heap.commit_set(self);
        } else if heap.views_dirty.get() {
            heap.flush_retired_views(self);
        }
        if heap.set.is_some() && (heap.dirty.get() || heap.views_dirty.get()) {
            return Err(Box::new(heap));
        }

        let buffer = heap.buf.take().expect("live heap");
        let set = heap.set.take();
        Ok(SealedHeap(Arc::new(build_generation(self, &heap, buffer, set, true))))
    }

    /// Snapshot or reuse a live heap's current descriptor generation non-destructively so
    /// subsequent submissions can bind it on the encode worker without reallocating or re-sealing.
    pub(crate) fn publish_sealed(&self, heap: &Heap) -> Option<SealedHeap> {
        drop(RESIDENCY.changes()?);
        if heap.dirty.get() {
            if crate::run_guard::check(&self.dev, 0).is_err() {
                return None;
            }
            heap.commit_set(self);
            if let Some(set) = &heap.set {
                self.request(set);
                self.counts.record_heap_set(
                    heap.named_entries() as u64,
                    heap.named_allocations() as u64,
                    set.allocatedSize(),
                );
            }
        } else if heap.views_dirty.get() {
            heap.flush_retired_views(self);
        }
        if heap.set.is_some() && (heap.dirty.get() || heap.views_dirty.get()) {
            return None;
        }
        let samplers_epoch = self.samplers_epoch.get();
        if heap.sealed_valid.get()
            && (heap.kind != HeapKind::Sampler || heap.cached_samplers_epoch.get() == samplers_epoch)
            && let Some(cached) = heap.cached_sealed.borrow().as_ref()
        {
            return Some(cached.clone());
        }
        let sealed = SealedHeap(Arc::new(build_generation(
            self,
            heap,
            heap.buf().clone(),
            heap.set.clone(),
            false,
        )));
        *heap.cached_sealed.borrow_mut() = Some(sealed.clone());
        heap.cached_samplers_epoch.set(samplers_epoch);
        heap.sealed_valid.set(true);
        Some(sealed)
    }
}

impl SealedHeap {
    pub fn kind(&self) -> HeapKind {
        self.0.kind
    }

    #[cfg(test)]
    pub(crate) fn generation_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// The address used by the ordered recorder remains valid for this generation.
    pub fn entry_gpu_address(&self, index: usize) -> Option<u64> {
        (index < self.0.count)
            .then(|| self.0.gpu_address + (index * size_of::<DescriptorWords>()) as u64)
    }

    pub fn descriptor_words(&self, index: usize) -> Option<DescriptorWords> {
        if index >= self.0.count {
            return None;
        }
        let base = self.0.buffer.contents().as_ptr().cast::<DescriptorWords>();
        // SAFETY: Metal allocated aligned storage for count entries. Readers keep the buffer
        // alive through this lease.
        Some(unsafe { base.add(index).read() })
    }

    /// Identity and read-only access of the allocation a pass can reach through this slot.
    pub fn slot_allocation(&self, index: usize) -> Option<(usize, bool)> {
        self.entry_resource(index)
            .map(|(allocation, read_only)| (allocation.as_ptr() as usize, read_only))
    }

    pub(super) fn entry_resource(&self, index: usize) -> Option<(RawRes, bool)> {
        let slot = self
            .0
            .slots
            .binary_search_by_key(&index, |slot| slot.index)
            .ok()?;
        let slot = &self.0.slots[slot];
        Some((slot.allocation, slot.read_only))
    }

    pub(super) fn buffer(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.0.buffer
    }

    pub(super) fn buffer_slots(&self) -> usize {
        self.0.count
    }

    pub(super) fn named_resources(&self) -> (usize, usize) {
        (self.0.slots.len(), self.0.alloc_count)
    }

    pub(super) fn has_residency_set(&self) -> bool {
        self.0.set.is_some()
    }

    pub(super) fn resource_slices(&self) -> (&[RawRes], &[RawRes]) {
        (&self.0.read_only_resources, &self.0.writable_resources)
    }

    /// Pin this heap to one uncommitted command buffer. Repeat for each piece and queue that
    /// reads it. A failed GPU command buffer releases its lease on the real Metal callback.
    /// An abandoned uncommitted buffer releases its lease when Metal drops its handlers.
    pub fn keep_for_command_buffer(
        &self,
        command: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<(), &'static str> {
        if !matches!(
            command.status(),
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
        ) {
            return Err("descriptor generation needs an uncommitted command buffer");
        }
        if !std::ptr::eq(&*command.device(), &*self.0.buffer.device()) {
            return Err("descriptor generation belongs to another Metal device");
        }
        let Some(_active) = RESIDENCY.changes() else {
            return Err("Metal residency has shut down");
        };
        if let Some(set) = &self.0.set {
            let _guard = set.lock.lock().unwrap_or_else(|e| e.into_inner());
            command.useResidencySet(set);
        }
        let keep = Mutex::new(Some(self.clone()));
        let completed =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let lease = keep
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take();
                drop(lease);
            });
        // SAFETY: Metal retains this block. Its captured lease can be released on any thread.
        unsafe { command.addCompletedHandler(&*completed as *const _ as *mut _) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeBackend;
    use crate::resources::{Format, ResourceBackend, TextureDesc};
    use objc2::rc::{Weak, autoreleasepool};
    use objc2_metal::{MTLCommandQueue, MTLDevice, MTLSharedEvent};

    #[test]
    fn seal_keeps_gpu_address_words_and_resource_identity() {
        let metal = Metal::new().unwrap();
        for dense in [false, true] {
            let heap = metal.create_heap_as(HeapKind::Resource, 3, dense).unwrap();
            let texture = metal
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                .unwrap();
            metal.write_texture(&heap, 1, &texture, 0.0);
            let expected_words = heap.argument_words(1);
            let expected_address = metal.heap_address(&heap, 1);
            let expected_allocation = Retained::as_ptr(&texture.tex) as usize;
            let generation = metal.seal_heap(heap).ok().unwrap();
            assert_eq!(generation.kind(), HeapKind::Resource);
            std::thread::spawn(move || {
                assert_eq!(generation.entry_gpu_address(1), Some(expected_address));
                assert_eq!(generation.descriptor_words(1), Some(expected_words));
                assert_eq!(
                    generation.slot_allocation(1).map(|(address, _)| address),
                    Some(expected_allocation)
                );
                assert_eq!(generation.slot_allocation(0), None);
                assert_eq!(generation.entry_gpu_address(3), None);
                assert_eq!(generation.descriptor_words(3), None);
            })
            .join()
            .unwrap();
        }
    }

    #[test]
    fn live_heap_already_used_by_the_ordered_encoder_cannot_be_sealed() {
        let metal = Metal::new().unwrap();
        let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
        metal.use_heap_cb(&heap, &mut Vec::new(), |_| {});
        assert!(metal.seal_heap(heap).is_err());
    }

    #[test]
    fn sealing_preserves_the_view_and_accounts_for_its_parent_once() {
        let (buffer_ref, view_ref) = autoreleasepool(|_| {
            let metal = Metal::new().unwrap();
            let heap = metal.create_heap(HeapKind::Resource, 2).unwrap();
            let (buffer, ptr) = metal.host_buffer(65536).unwrap();
            assert!(metal.write_typed_buffer(
                &heap,
                0,
                &buffer,
                ptr,
                1024,
                Format::Rgba32Uint,
                true
            ));
            metal.write_buffer(&heap, 1, &buffer, ptr, 1024);
            let buffer_ref = Weak::from_retained(&buffer.buf);
            let view_ref = Weak::from_retained(&heap.entry(0).unwrap().1.unwrap());
            let generation = metal.seal_heap(heap).ok().unwrap();
            drop(buffer);
            assert_eq!(generation.slot_allocation(0), generation.slot_allocation(1));
            assert_eq!(generation.0.alloc_count, 1);
            assert!(buffer_ref.load().is_some() && view_ref.load().is_some());
            drop(generation);
            (buffer_ref, view_ref)
        });
        assert!(buffer_ref.load().is_none() && view_ref.load().is_none());
    }

    #[test]
    fn each_queue_pins_the_generation_until_its_metal_completion() {
        let (heap_ref, texture_ref) = autoreleasepool(|_| {
            let metal = Metal::new().unwrap().with_heap_sets();
            let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
            let texture = metal
                .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 2, 2))
                .unwrap();
            metal.write_texture(&heap, 0, &texture, 0.0);
            let texture_ref = Weak::from_retained(&texture.tex);
            let heap_ref = Weak::from_retained(heap.buf());
            let generation = metal.seal_heap(heap).ok().unwrap();
            drop(texture);

            let event = metal.dev.newSharedEvent().unwrap();
            let first_queue = metal.create_queue().unwrap();
            let second_queue = metal.create_queue().unwrap();
            let first = first_queue.0.commandBuffer().unwrap();
            let second = second_queue.0.commandBuffer().unwrap();
            first.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
            second.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 2);
            generation.keep_for_command_buffer(&first).unwrap();
            generation.keep_for_command_buffer(&second).unwrap();
            drop(generation);
            first.commit();
            second.commit();

            event.setSignaledValue(1);
            first.waitUntilCompleted();
            let pinned_by_second = heap_ref.load().is_some() && texture_ref.load().is_some();
            event.setSignaledValue(2);
            second.waitUntilCompleted();
            assert_eq!(first.status(), MTLCommandBufferStatus::Completed);
            assert_eq!(second.status(), MTLCommandBufferStatus::Completed);
            assert!(pinned_by_second);
            drop(first);
            drop(second);
            (heap_ref, texture_ref)
        });
        assert!(heap_ref.load().is_none() && texture_ref.load().is_none());
    }

    #[test]
    fn abandoning_an_uncommitted_buffer_releases_its_lease() {
        let heap_ref = autoreleasepool(|_| {
            let metal = Metal::new().unwrap();
            let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
            let heap_ref = Weak::from_retained(heap.buf());
            let generation = metal.seal_heap(heap).ok().unwrap();
            let queue = metal.create_queue().unwrap();
            let abandoned = queue.0.commandBuffer().unwrap();
            generation.keep_for_command_buffer(&abandoned).unwrap();
            drop(generation);
            assert!(heap_ref.load().is_some());
            drop(abandoned);
            heap_ref
        });
        assert!(heap_ref.load().is_none());
    }
}
