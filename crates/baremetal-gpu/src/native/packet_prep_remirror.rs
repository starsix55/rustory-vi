//! Off-lock descriptor table classification and pool resolution before entering `HoldSubmit`.
//!
//! While `TITLE` is free right before `HoldSubmit`, scans every bound descriptor table span
//! across the submission's command lists, merges overlapping spans per heap, reads guest
//! descriptor records once per slot, deduplicates identical `vVIE` records, locks the global
//! `VIEWS` table once to classify + decode unique records, and resolves `PoolTable` buffer
//! mappings once under a single `PoolTable` lock.
//!
//! Under `HoldSubmit`, `NativeHost::remirror_tables_with_proof` validates each span either via
//! `desc_sites::SpanGens` (zero guest reads when write announces are armed) or via a single
//! live 12-byte record equality check (when `--lifted` or unannounced), skipping redundant
//! `VIEWS` locks, decodes, classifications, and `PoolTable` mutex acquisitions on `TITLE`.

use super::addr::Mapping;
use super::glue::{Lists, MetalTitle};
use super::host::desc_sites::SpanGens;
use super::host::descriptor_batch::union;
use super::host::{
    DescResources, NativeHost, Nothing, Quick, record_loaded, same_record,
};
use super::list::{Cmd, Root};
use super::memory::PoolTable;
use super::FxMap;
use crate::descriptor::View;
use baremetal_backend::resources::HeapKind;
use baremetal_metal::metal::Metal;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

pub(in crate::native) const UNIQUE_EMPTY: u32 = u32::MAX;
pub(in crate::native) const UNIQUE_FOREIGN: u32 = u32::MAX - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum Mode {
    Off,
    Check,
    On,
}

pub(in crate::native) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match baremetal_core::switches::REMIRROR_OFFLOCK.var().as_deref() {
            Ok("0") | Ok("off") | Ok("") => Mode::Off,
            Ok("check") => Mode::Check,
            _ => Mode::On,
        }
    })
}

#[derive(Clone)]
pub(in crate::native) struct HeapSnap {
    pub start: u64,
    pub kind: HeapKind,
    pub writes: Option<baremetal_core::desc_writes::Range>,
    pub owned: bool,
    pub readable: bool,
}

#[derive(Clone)]
pub(in crate::native) struct Snapshot {
    pub memory: Arc<PoolTable>,
    pub memory_epoch: u64,
    pub resource_epoch: u64,
    pub removed_epoch: u64,
    pub forget_epoch: u64,
    pub census_cache: bool,
    pub resources: DescResources,
    pub deferred_epoch: u64,
    pub desc_sites_armed: bool,
    pub heaps: FxMap<usize, HeapSnap>,
}

pub(in crate::native) struct UniqueRecord {
    pub quick: Quick,
    pub pool: Option<Mapping>,
    pub view: Option<View>,
    pub res_keys: (Option<usize>, Option<usize>),
    pub census_key: Option<usize>,
}

impl UniqueRecord {
    /// Single-borrow variant for hot loops that already hold `resource_versions`.
    #[inline]
    pub(super) fn resources_moved_map(
        &self,
        versions: &super::FxMap<usize, u64>,
        since_epoch: u64,
    ) -> bool {
        self.res_keys
            .0
            .is_some_and(|k| versions.get(&k).copied().unwrap_or(0) > since_epoch)
            || self
                .res_keys
                .1
                .is_some_and(|k| versions.get(&k).copied().unwrap_or(0) > since_epoch)
    }
}

pub(in crate::native) struct PreparedSpan {
    pub start: usize,
    pub end: usize,
    pub gens: Option<SpanGens>,
    pub offset: usize,
    pub census_keys: Box<[usize]>,
}

#[derive(Clone, Copy)]
pub(in crate::native) struct PreparedSlot {
    pub record: [u8; 12],
    pub unique_idx: u32,
}

pub(in crate::native) struct PreparedHeap {
    pub spans: Vec<PreparedSpan>,
    pub slots: Vec<PreparedSlot>,
}

impl PreparedHeap {
    #[inline]
    pub(super) fn find_span(&self, at: usize, end: usize) -> Option<&PreparedSpan> {
        let idx = self.spans.partition_point(|s| s.start <= at).checked_sub(1)?;
        let span = &self.spans[idx];
        (span.start <= at && end <= span.end).then_some(span)
    }
}

pub(in crate::native) struct Prepared {
    pub mode: Mode,
    pub memory_epoch: u64,
    pub resource_epoch: u64,
    pub removed_epoch: u64,
    pub forget_epoch: u64,
    pub deferred_epoch: u64,
    pub heaps: FxMap<usize, PreparedHeap>,
    pub unique: Vec<UniqueRecord>,
}

/// Captures a lightweight read-only snapshot of host descriptor state while `TITLE` is held.
pub(in crate::native) fn snapshot(title: &MetalTitle) -> Option<Snapshot> {
    let m = mode();
    if m == Mode::Off || super::descriptor_trace::on() || super::silent::on() {
        return None;
    }
    Some(title.host.remirror_snapshot())
}

/// Extracts at most two resource keys referenced by `view` so selective epoch checks remain
/// valid if unrelated resources are realized before `HoldSubmit`.
pub(in crate::native) fn view_resource_keys(view: &View) -> (Option<usize>, Option<usize>) {
    match view {
        View::Shader(r, _) => ((*r != 0).then_some(*r), None),
        View::Unordered(r, c, _) => ((*r != 0).then_some(*r), (*c != 0).then_some(*c)),
        View::Placed(_, res, d) if res[0] > 1 => {
            let addr = u64::from(d[10]) | u64::from(d[11]) << 32;
            (Some(super::textures::placed_key(addr, res)), None)
        }
        _ => (None, None),
    }
}

fn push_table_span<'a>(
    by_heap: &mut FxMap<usize, (&'a HeapSnap, Vec<Range<usize>>)>,
    snap: &'a Snapshot,
    id: usize,
    h: &super::list::NativeHeap<Metal>,
    slot: usize,
    first: usize,
    binding: Option<&crate::native::list::Binding>,
) {
    let Some(hsnap) = snap.heaps.get(&id) else { return };
    if !hsnap.readable {
        return;
    }
    let span = NativeHost::<Metal>::table_span(h, slot, first, binding);
    if !span.is_empty() {
        by_heap
            .entry(id)
            .or_insert_with(|| (hsnap, Vec::new()))
            .1
            .push(span);
    }
}

fn collect_spans<'a>(
    lists: &Lists<'_>,
    snap: &'a Snapshot,
) -> FxMap<usize, (&'a HeapSnap, Vec<Range<usize>>)> {
    let mut by_heap: FxMap<usize, (&'a HeapSnap, Vec<Range<usize>>)> = FxMap::default();
    lists.each(|list| {
        let mut record_root =
            |root: &[Option<Root<Metal>>], binding: Option<&crate::native::list::Binding>| {
                for (slot, r) in root.iter().enumerate() {
                    let Some(Root::Table(h, first)) = r else { continue };
                    push_table_span(
                        &mut by_heap,
                        snap,
                        std::rc::Rc::as_ptr(h) as usize,
                        h,
                        slot,
                        *first,
                        binding,
                    );
                }
            };
        for (seg, _) in &list.done {
            for cmd in &seg.cmds {
                match cmd {
                    Cmd::Dispatch { root, pso, .. } => record_root(root, pso.binding.as_ref()),
                    Cmd::Draw { root, binding, .. } => record_root(root, binding.as_deref()),
                    _ => {}
                }
            }
        }
        for cmd in &list.list.cmds {
            match cmd {
                Cmd::Dispatch { root, pso, .. } => record_root(root, pso.binding.as_ref()),
                Cmd::Draw { root, binding, .. } => record_root(root, binding.as_deref()),
                _ => {}
            }
        }
        list.fast.visit_table_spans(|h, slot, first, binding| {
            push_table_span(
                &mut by_heap,
                snap,
                h as *const super::list::NativeHeap<Metal> as usize,
                h,
                slot,
                first,
                binding,
            );
        });
    });
    by_heap
}

fn read_span_records(
    hsnap: &HeapSnap,
    span: &Range<usize>,
    reader: Option<&mut super::memory::LinearReader<'_>>,
    raw_scratch: &mut Vec<u8>,
    out: &mut Vec<[u8; 12]>,
) -> bool {
    let step = NativeHost::<Metal>::step(hsnap.kind) as usize;
    let count = span.len();
    out.resize(count, [0; 12]);
    let start_addr = hsnap.start + (span.start * step) as u64;
    if hsnap.owned {
        for (i, dst) in out.iter_mut().enumerate() {
            // SAFETY: caller holds `shader_heaps()` (or test owns heap) and `hsnap.readable` was
            // verified for the full heap range.
            *dst = unsafe { record_loaded(start_addr + (i * step) as u64) };
        }
        return true;
    }
    if let Some(r) = reader
        && r.read_descriptor_records(start_addr, step, out)
    {
        return true;
    }
    raw_scratch.resize(count * step, 0);
    if !super::safe_read(start_addr as *const u8, raw_scratch) {
        return false;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = raw_scratch[i * step..][..12].try_into().expect("12 bytes");
    }
    true
}

/// Scans, deduplicates, classifies, and resolves pool mappings for all bound table spans in
/// `lists` off the `TITLE` lock. Returns `None` if disabled or nothing needed preparation.
pub(in crate::native) fn prepare(lists: &Lists<'_>, snap: Snapshot) -> Option<Prepared> {
    prepare_with_mode(lists, snap, mode())
}

pub(in crate::native) fn prepare_with_mode(
    lists: &Lists<'_>,
    snap: Snapshot,
    m: Mode,
) -> Option<Prepared> {
    if m == Mode::Off || super::descriptor_trace::on() || super::silent::on() {
        return None;
    }
    let collected = collect_spans(lists, &snap);
    if collected.is_empty() {
        return None;
    }

    let any_owned = collected.values().any(|(h, _)| h.owned);
    let any_title = collected.values().any(|(h, _)| !h.owned);
    let mut heaps_out = FxMap::default();
    heaps_out.reserve(collected.len());
    let mut unique_map: FxMap<[u8; 12], u32> = FxMap::default();
    let mut unique_records: Vec<[u8; 12]> = Vec::new();
    let mut rec_scratch: Vec<[u8; 12]> = Vec::new();
    let mut raw_scratch: Vec<u8> = Vec::new();

    // Hold `shader_heaps()` while reading `Records::Owned` heaps so concurrent `heap_released`
    // waits before freeing heap backing memory.
    let _owned_guard = any_owned.then(super::glue::shader_heaps);

    let mut non_owned: Vec<(usize, &HeapSnap, Vec<Range<usize>>)> = Vec::new();
    let mut process_heap = |id: usize,
                            hsnap: &HeapSnap,
                            mut raw_spans: Vec<Range<usize>>,
                            reader: Option<&mut super::memory::LinearReader<'_>>| {
        let merged = union(&mut raw_spans);
        let total_slots: usize = merged.iter().map(|s| s.len()).sum();
        let step = NativeHost::<Metal>::step(hsnap.kind) as u64;
        let mut p_spans = Vec::with_capacity(merged.len());
        let mut slots = Vec::with_capacity(total_slots);
        // SAFETY: `reader` is `None` for owned heaps; borrow mutably via `reborrow` per span.
        let mut reader = reader;
        for span in merged {
            let gens = if snap.desc_sites_armed && hsnap.writes.is_some() {
                SpanGens::new(hsnap.writes, span.start, span.end, step)
            } else {
                None
            };
            if !read_span_records(
                hsnap,
                &span,
                reader.as_deref_mut(),
                &mut raw_scratch,
                &mut rec_scratch,
            ) {
                continue;
            }
            let offset = slots.len();
            for &record in &rec_scratch {
                let unique_idx = classify_key(record, &mut unique_map, &mut unique_records);
                slots.push(PreparedSlot { record, unique_idx });
            }
            p_spans.push(PreparedSpan {
                start: span.start,
                end: span.end,
                gens,
                offset,
                census_keys: Box::default(),
            });
        }
        if !p_spans.is_empty() {
            heaps_out.insert(
                id,
                PreparedHeap {
                    spans: p_spans,
                    slots,
                },
            );
        }
    };

    for (id, (hsnap, raw_spans)) in collected {
        if !hsnap.owned {
            non_owned.push((id, hsnap, raw_spans));
            continue;
        }
        process_heap(id, hsnap, raw_spans, None);
    }
    drop(_owned_guard);

    if any_title && !non_owned.is_empty() {
        snap.memory.with_linear_reader(|reader| {
            for (id, hsnap, raw_spans) in non_owned {
                process_heap(id, hsnap, raw_spans, Some(reader));
            }
        });
    }

    if heaps_out.is_empty() {
        return None;
    }

    // Lock the global view table ONCE for all unique `vVIE` records in the submission.
    let mut unique = Vec::with_capacity(unique_records.len());
    {
        let views = crate::descriptor::view_records();
        for record in unique_records {
            let res = views.get(record);
            let quick = NativeHost::<Metal>::classify(res.as_deref().map(std::borrow::Cow::Borrowed).map_err(|e| *e), &snap.resources);
            let census_key = crate::descriptor::might_name_resource(record)
                .then(|| views.census_key(record, snap.census_cache))
                .flatten();
            let (res_keys, view) = match res {
                Ok(v) => {
                    let keys = view_resource_keys(&v);
                    let keep_view = !matches!(
                        quick,
                        Quick::Buffer { .. }
                            | Quick::Nothing {
                                kind: Nothing::Empty | Nothing::Foreign,
                                words: Some(_),
                                ..
                            }
                    ) && !matches!(quick, Quick::Nothing { words: Some(_), .. });
                    (keys, keep_view.then(|| v.into_owned()))
                }
                Err(_) => ((None, None), None),
            };
            unique.push(UniqueRecord {
                quick,
                pool: None,
                view,
                res_keys,
                census_key,
            });
        }
    }

    let mut span_keys = Vec::new();
    for hp in heaps_out.values_mut() {
        for pspan in &mut hp.spans {
            span_keys.clear();
            let count = pspan.end.saturating_sub(pspan.start);
            let mut last_u = u32::MAX;
            for pslot in &hp.slots[pspan.offset..pspan.offset + count] {
                if pslot.unique_idx < UNIQUE_FOREIGN && pslot.unique_idx != last_u {
                    last_u = pslot.unique_idx;
                    if let Some(k) = unique[pslot.unique_idx as usize].census_key {
                        span_keys.push(k);
                    }
                }
            }
            if span_keys.len() > 1 {
                span_keys.sort_unstable();
                span_keys.dedup();
            }
            pspan.census_keys = span_keys.as_slice().into();
        }
    }

    // Resolve unique `Quick::Buffer` pool mappings under ONE `PoolTable` lock.
    let has_buffers = unique.iter().any(|u| matches!(u.quick, Quick::Buffer { .. }));
    if has_buffers {
        snap.memory.with_linear_reader(|reader| {
            let mut last: Option<Mapping> = None;
            for u in &mut unique {
                let Quick::Buffer { addr, size, .. } = u.quick else { continue };
                let end = match addr.checked_add(u64::from(size.max(1))) {
                    Some(e) => e,
                    None => continue,
                };
                if let Some(m) = last
                    && m.at <= addr
                    && end <= m.at.saturating_add(m.len)
                {
                    u.pool = Some(m);
                    continue;
                }
                if let Some(m) = reader.mapping_for(addr, u64::from(size)) {
                    last = Some(m);
                    u.pool = Some(m);
                }
            }
        });
    }

    Some(Prepared {
        mode: m,
        memory_epoch: snap.memory_epoch,
        resource_epoch: snap.resource_epoch,
        removed_epoch: snap.removed_epoch,
        forget_epoch: snap.forget_epoch,
        deferred_epoch: snap.deferred_epoch,
        heaps: heaps_out,
        unique,
    })
}

#[inline]
fn classify_key(
    record: [u8; 12],
    unique_map: &mut FxMap<[u8; 12], u32>,
    unique_records: &mut Vec<[u8; 12]>,
) -> u32 {
    if same_record(&record, &[0; 12]) {
        UNIQUE_EMPTY
    } else if &record[..4] != b"vVIE" {
        UNIQUE_FOREIGN
    } else {
        *unique_map.entry(record).or_insert_with(|| {
            let idx = unique_records.len() as u32;
            unique_records.push(record);
            idx
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::glue::MetalList;
    use crate::native::list::{Binding, NativeHeap, Records};
    use crate::native::memory::{PoolInfo, PoolObserver};
    use crate::native::host::DescriptorBackend;
    use baremetal_backend::backend::ComputeBackend;
    use baremetal_backend::resources::{
        Cull, Format, GraphicsBackend, RenderPipelineDesc, ResourceBackend, TextureDesc, Topology,
        VertexAttr, VertexFormat, VertexStream,
    };
    use std::rc::Rc;

    fn test_title() -> Option<MetalTitle> {
        let metal = baremetal_metal::msc::test_resource(Metal::new())?;
        Some(MetalTitle::new(metal, Arc::new(PoolTable::default())))
    }

    fn dummy_render_pso(t: &MetalTitle) -> Rc<<Metal as GraphicsBackend>::RenderPipeline> {
        let attrs = [
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
            VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
            VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
        ];
        t.host
            .render_pipeline(&RenderPipelineDesc {
                vs: &super::super::tests::fixture("tri_vs"),
                ps: Some(&super::super::tests::fixture("tri_ps")),
                attributes: &attrs,
                streams: &[VertexStream {
                    slot: 0,
                    stride: 32,
                    per_instance: false,
                    constant: false,
                }],
                color: &[Format::Rgba8Unorm],
                cull: Cull::None,
                ..Default::default()
            })
            .unwrap()
    }

    fn build_draw_list(
        pso: &Rc<<Metal as GraphicsBackend>::RenderPipeline>,
        heap: &Rc<NativeHeap<Metal>>,
        ranges: &[(usize, &Rc<Binding>)],
    ) -> MetalList {
        let mut list = MetalList::default();
        list.list.set_heaps(Some(heap), None);
        list.list.set_graphics_pipeline(pso, Topology::Triangles);
        for &(at, binding) in ranges {
            list.list.set_graphics_binding(Some(binding.clone()));
            list.list.set_graphics_root_table(0, heap, at);
            list.list.draw_instanced(3, 1, 0, 0).unwrap();
        }
        list
    }

    #[test]
    fn offlock_remirror_matches_sync_across_view_kinds_and_check_mode() {
        let Some(t) = test_title() else { return };
        let mut mem = vec![0u8; 64 * 1024];
        let addr = mem.as_mut_ptr() as u64;
        let pool = PoolInfo {
            id: 95_001,
            base: addr as usize,
            len: mem.len(),
            memory_entry: None,
        };
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(addr as usize, mem.len(), &pool, 0);

        const BUF_KEY: usize = 0x9500_0001;
        const UAV_KEY: usize = 0x9500_0002;
        const TEX_KEY: usize = 0x9500_0003;
        t.host.register_buffer(BUF_KEY, addr + 0x1000, 4096);
        t.host.register_buffer(UAV_KEY, addr + 0x2000, 4096);
        let tex = t
            .host
            .texture(&TextureDesc::d2(Format::Rgba8Unorm, 16, 16))
            .unwrap();
        t.host.register_texture(TEX_KEY, &tex);

        const SLOTS: usize = 16;
        let mut raw_heap = vec![[0u32; 8]; SLOTS];
        let heap_start = raw_heap.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, heap_start, SLOTS).unwrap();

        let populate = || {
            crate::descriptor::record(heap_start, View::Constant(addr, 256));
            crate::descriptor::record(heap_start + 32, View::Shader(BUF_KEY, None));
            crate::descriptor::record(heap_start + 64, View::Unordered(UAV_KEY, 0, None));
            crate::descriptor::record(heap_start + 96, View::Shader(TEX_KEY, None));
            crate::descriptor::record(heap_start + 128, View::Constant(0, 64));
            // SAFETY: slots inside `raw_heap`.
            unsafe {
                ((heap_start + 160) as *mut [u8; 12]).write_unaligned([0; 12]);
                ((heap_start + 192) as *mut [u8; 12]).write_unaligned([0xde; 12]);
            }
            for i in 7..SLOTS {
                crate::descriptor::record(
                    heap_start + (i as u64) * 32,
                    View::Constant(addr + (i as u64) * 256, 256),
                );
            }
        };
        populate();

        let binding = Rc::new(Binding {
            name: "offlock_parity".into(),
            heap: true,
            table_entries: vec![(0, 10)],
            ..Default::default()
        });
        let pso = dummy_render_pso(&t);
        let _list = build_draw_list(&pso, &heap, &[(0, &binding), (6, &binding)]);

        // Sync baseline capture on `heap`.
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap.clone(), 6))], Some(&binding));
        let expected_words: Vec<_> = (0..SLOTS)
            .map(|i| t.host.backend.argument_words(&heap.heap, i))
            .collect();

        // Off-lock Check + On (`--lifted`) on a fresh second heap on the same Metal host so
        // device addresses and texture IDs match bit-for-bit.
        let mut raw_heap2 = vec![[0u32; 8]; SLOTS];
        let heap_start2 = raw_heap2.as_mut_ptr() as u64;
        let heap2 = t.host.heap(HeapKind::Resource, heap_start2, SLOTS).unwrap();
        crate::descriptor::record(heap_start2, View::Constant(addr, 256));
        crate::descriptor::record(heap_start2 + 32, View::Shader(BUF_KEY, None));
        crate::descriptor::record(heap_start2 + 64, View::Unordered(UAV_KEY, 0, None));
        crate::descriptor::record(heap_start2 + 96, View::Shader(TEX_KEY, None));
        crate::descriptor::record(heap_start2 + 128, View::Constant(0, 64));
        // SAFETY: slots inside `raw_heap2`.
        unsafe {
            ((heap_start2 + 160) as *mut [u8; 12]).write_unaligned([0; 12]);
            ((heap_start2 + 192) as *mut [u8; 12]).write_unaligned([0xde; 12]);
        }
        for i in 7..SLOTS {
            crate::descriptor::record(
                heap_start2 + (i as u64) * 32,
                View::Constant(addr + (i as u64) * 256, 256),
            );
        }
        let list2 = build_draw_list(&pso, &heap2, &[(0, &binding), (6, &binding)]);
        let mut snap = t.host.remirror_snapshot();
        snap.desc_sites_armed = false; // Simulate `--lifted` where live byte comparison validates.
        let prep = prepare_with_mode(&Lists::Owned(&[&list2]), snap, Mode::Check)
            .expect("prepared off-lock remirror");
        assert!(prep.unique.len() < 16);

        t.host.set_prepared_remirror(Some(prep));
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap2.clone(), 0))], Some(&binding));
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap2.clone(), 6))], Some(&binding));
        t.host.clear_prepared_remirror();

        let actual_words: Vec<_> = (0..SLOTS)
            .map(|i| t.host.backend.argument_words(&heap2.heap, i))
            .collect();
        assert_eq!(actual_words, expected_words);
        assert_eq!(
            t.host.backend.gpu_address(
                &t.host.pool_buffer(pool.id, pool.base, pool.len).unwrap(),
                unsafe { (addr as *const u8).add(0x1000) }
            ),
            expected_words[1].unwrap()[0]
        );
        t.host.drop_heap(heap_start);
        t.host.drop_heap(heap_start2);
        drop(tex);
        drop(mem);
    }

    #[test]
    fn offlock_remirror_detects_concurrent_store_with_and_without_desc_sites() {
        let Some(t) = test_title() else { return };
        let mut mem = vec![0u8; 32 * 1024];
        let addr = mem.as_mut_ptr() as u64;
        let pool = PoolInfo {
            id: 95_002,
            base: addr as usize,
            len: mem.len(),
            memory_entry: None,
        };
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(addr as usize, mem.len(), &pool, 0);

        let mut raw_heap = vec![[0u32; 8]; 16];
        let heap_start = raw_heap.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, heap_start, 16).unwrap();
        let registered = if heap.writes.get().is_none() {
            let r = baremetal_core::desc_writes::register(heap_start, heap_start + 16 * 32);
            heap.writes.set(r);
            r
        } else {
            None
        };

        let binding = Rc::new(Binding {
            name: "concurrent_store".into(),
            heap: true,
            table_entries: vec![(0, 4)],
            ..Default::default()
        });
        let pso = dummy_render_pso(&t);
        let list = build_draw_list(&pso, &heap, &[(0, &binding)]);

        // Case 1: `--lifted` (`desc_sites_armed = false`): guest mutates slot 0 after `prepare`
        // without touching `desc_writes`. Live byte compare detects it and mirrors new constant.
        crate::descriptor::record(heap_start, View::Constant(addr + 0x100, 256));
        let mut snap = t.host.remirror_snapshot();
        snap.desc_sites_armed = false;
        let prep = prepare_with_mode(&Lists::Owned(&[&list]), snap, Mode::On).unwrap();

        crate::descriptor::record(heap_start, View::Constant(addr + 0x400, 256));
        t.host.set_prepared_remirror(Some(prep));
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        t.host.clear_prepared_remirror();

        let buf = t.host.pool_buffer(pool.id, pool.base, pool.len).unwrap();
        let expected_after_lifted = t.host.backend.gpu_address(&buf, unsafe { (addr as *const u8).add(0x400) });
        assert_eq!(t.host.backend.argument_words(&heap.heap, 0).unwrap()[0], expected_after_lifted);

        // Case 2: `desc_sites` armed: chunk write announce after `prepare` invalidates `desc_verified`
        // so the updated record is read live.
        if heap.writes.get().is_some() {
            crate::descriptor::record(heap_start, View::Constant(addr + 0x800, 256));
            let mut snap2 = t.host.remirror_snapshot();
            snap2.desc_sites_armed = true;
            // Ensure test triggers `desc_sites_armed` branch regardless of global default.
            let was_armed = baremetal_core::desc_writes::is_armed();
            let prep2 = prepare_with_mode(&Lists::Owned(&[&list]), snap2, Mode::On).unwrap();
            crate::descriptor::record(heap_start, View::Constant(addr + 0xc00, 256));
            baremetal_core::desc_writes::note_range(heap_start as usize, 32);

            if was_armed {
                t.host.set_prepared_remirror(Some(prep2));
                t.host.remirror_tables_for_test(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
                t.host.clear_prepared_remirror();
                let expected_after_sites = t.host.backend.gpu_address(&buf, unsafe { (addr as *const u8).add(0xc00) });
                assert_eq!(t.host.backend.argument_words(&heap.heap, 0).unwrap()[0], expected_after_sites);
            }
        }

        if let Some(r) = registered {
            baremetal_core::desc_writes::unregister(r, heap_start);
            heap.writes.set(None);
        }
        t.host.drop_heap(heap_start);
    }

    #[test]
    fn offlock_remirror_handles_resource_epoch_removal_deferred_and_pool_remap() {
        let Some(t) = test_title() else { return };
        let mut mem_a = vec![0u8; 32 * 1024];
        let mut mem_b = vec![0u8; 32 * 1024];
        let addr_va = 0x7000_0000usize;
        let pool_a = PoolInfo {
            id: 95_003,
            base: mem_a.as_mut_ptr() as usize,
            len: mem_a.len(),
            memory_entry: None,
        };
        let pool_b = PoolInfo {
            id: 95_004,
            base: mem_b.as_mut_ptr() as usize,
            len: mem_b.len(),
            memory_entry: None,
        };
        t.host.memory().pool_created(&pool_a);
        t.host.memory().mapped(addr_va, mem_a.len(), &pool_a, 0);

        const BUF_STAY: usize = 0x9510_0001;
        const BUF_MOVE: usize = 0x9510_0002;
        const BUF_DROP: usize = 0x9510_0003;
        t.host.register_buffer(BUF_STAY, addr_va as u64 + 0x100, 512);
        t.host.register_buffer(BUF_DROP, addr_va as u64 + 0x200, 512);

        let mut raw_heap = vec![[0u32; 8]; 16];
        let heap_start = raw_heap.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, heap_start, 16).unwrap();
        heap.records.set(Records::Owned);
        crate::descriptor::record(heap_start, View::Shader(BUF_STAY, None));
        crate::descriptor::record(heap_start + 32, View::Shader(BUF_MOVE, None));
        crate::descriptor::record(heap_start + 64, View::Shader(BUF_DROP, None));

        let binding = Rc::new(Binding {
            name: "epoch_remap".into(),
            heap: true,
            table_entries: vec![(0, 4)],
            ..Default::default()
        });
        let pso = dummy_render_pso(&t);
        let list = build_draw_list(&pso, &heap, &[(0, &binding)]);

        let mut snap = t.host.remirror_snapshot();
        snap.desc_sites_armed = false;
        let prep = prepare_with_mode(&Lists::Owned(&[&list]), snap, Mode::On).unwrap();

        // Register BUF_MOVE and forget BUF_DROP after `prepare`, then mark deferred heap touched.
        t.host.register_buffer(BUF_MOVE, addr_va as u64 + 0x800, 512);
        t.host.forget_resource(BUF_DROP);
        t.host.note_deferred_heap(heap_start);

        t.host.set_prepared_remirror(Some(prep));
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        t.host.clear_prepared_remirror();

        let buf_a = t.host.pool_buffer(pool_a.id, pool_a.base, pool_a.len).unwrap();
        assert_eq!(
            t.host.backend.argument_words(&heap.heap, 0).unwrap()[0],
            t.host.backend.gpu_address(&buf_a, unsafe { mem_a.as_ptr().add(0x100) })
        );
        assert_eq!(
            t.host.backend.argument_words(&heap.heap, 1).unwrap()[0],
            t.host.backend.gpu_address(&buf_a, unsafe { mem_a.as_ptr().add(0x800) })
        );
        // Forgotten BUF_DROP must leave slot 2 blank/pending rather than mirroring stale data.
        assert_eq!(t.host.backend.argument_words(&heap.heap, 2), Some([0, 0, 0]));
        assert!(heap.pending_mirror.borrow().contains_key(&2));

        // Remap memory after `prepare` and ensure stale `pre_pool` from `pool_a` is ignored.
        t.host.memory().pool_created(&pool_b);
        let mut snap2 = t.host.remirror_snapshot();
        snap2.desc_sites_armed = false;
        let prep2 = prepare_with_mode(&Lists::Owned(&[&list]), snap2, Mode::On).unwrap();
        t.host.memory().unmapped(addr_va, mem_a.len());
        t.host.memory().mapped(addr_va, mem_b.len(), &pool_b, 0);

        t.host.set_prepared_remirror(Some(prep2));
        t.host.remirror_tables_for_test(&[Some(Root::Table(heap.clone(), 0))], Some(&binding));
        t.host.clear_prepared_remirror();

        let buf_b = t.host.pool_buffer(pool_b.id, pool_b.base, pool_b.len).unwrap();
        assert_eq!(
            t.host.backend.argument_words(&heap.heap, 0).unwrap()[0],
            t.host.backend.gpu_address(&buf_b, unsafe { mem_b.as_ptr().add(0x100) })
        );
        t.host.drop_heap(heap_start);
        drop(mem_a);
        drop(mem_b);
    }

    #[test]
    fn offlock_remirror_accelerates_resources_named_and_tracks_forget_epoch() {
        let Some(t) = test_title() else { return };
        let mut mem = vec![0u8; 8192];
        let pool = PoolInfo {
            id: 95_700,
            base: mem.as_mut_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        let addr_va = 0x7000_0000usize;
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(addr_va, mem.len(), &pool, 0);

        let mut raw_heap = vec![[0u32; 8]; 12];
        let heap_start = raw_heap.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, heap_start, 12).unwrap();
        let tex_a: usize = 0x7001;
        let tex_b: usize = 0x7002;
        let tex_c: usize = 0x7003;
        let tex_d: usize = 0x7004;
        let buf_k: usize = 0x7005;
        for &tex in &[tex_a, tex_b, tex_c, tex_d] {
            let gpu_tex = Rc::new(
                t.host
                    .backend
                    .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
                    .unwrap(),
            );
            t.host.register_texture(tex, &gpu_tex);
        }
        t.host.register_buffer(buf_k, addr_va as u64, 256);

        crate::descriptor::record(heap_start, View::Shader(tex_a, None));
        crate::descriptor::record(heap_start + 32, View::Shader(tex_a, None));
        crate::descriptor::record(heap_start + 64, View::Unordered(tex_b, tex_c, None));
        crate::descriptor::record(heap_start + 96, View::Shader(buf_k, None));

        let binding = Rc::new(Binding {
            name: "census_offlock".into(),
            heap: true,
            table_entries: vec![(0, 6)],
            ..Default::default()
        });
        let pso = dummy_render_pso(&t);
        let list = build_draw_list(&pso, &heap, &[(0, &binding)]);

        let mut snap = t.host.remirror_snapshot();
        snap.desc_sites_armed = false;
        let prep = prepare_with_mode(&Lists::Owned(&[&list]), snap, Mode::On).unwrap();

        t.host.set_prepared_remirror(Some(prep));
        // Overwrite slot 4 live after `prepare` to verify `--lifted` still catches post-prep writes.
        crate::descriptor::record(heap_start + 128, View::Shader(tex_d, None));
        let named = t.host.resources_named(std::iter::once(&list.list));
        t.host.clear_prepared_remirror();
        let expected = t.host.resources_named(std::iter::once(&list.list));
        assert_eq!(named, expected);
        assert!(named.contains(&tex_a));
        assert!(named.contains(&tex_b));
        assert!(named.contains(&tex_d));

        // Bumping `forget_epoch` must prevent stale `census_key` entries from being reused.
        let mut snap2 = t.host.remirror_snapshot();
        snap2.desc_sites_armed = true;
        let prep2 = prepare_with_mode(&Lists::Owned(&[&list]), snap2, Mode::On).unwrap();
        crate::descriptor::forget(tex_d);
        t.host.forget_resource(tex_d);
        t.host.set_prepared_remirror(Some(prep2));
        let after_forget = t.host.resources_named(std::iter::once(&list.list));
        t.host.clear_prepared_remirror();
        assert_eq!(after_forget, t.host.resources_named(std::iter::once(&list.list)));
        assert!(!after_forget.contains(&tex_d));

        t.host.drop_heap(heap_start);
        drop(mem);
    }

    #[test]
    fn indirect_draws_and_dispatches_are_prepared_offlock() {
        let Some(t) = test_title() else { return };
        let mut mem = vec![0u8; 8192];
        let pool = PoolInfo {
            id: 95_701,
            base: mem.as_mut_ptr() as usize,
            len: mem.len(),
            memory_entry: None,
        };
        let addr_va = 0x7100_0000usize;
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(addr_va, mem.len(), &pool, 0);

        let mut raw_heap = vec![[0u32; 8]; 16];
        let heap_start = raw_heap.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, heap_start, 16).unwrap();
        crate::descriptor::record(heap_start, crate::descriptor::View::Constant(addr_va as u64, 256));
        crate::descriptor::record(heap_start + 32, crate::descriptor::View::Constant(addr_va as u64 + 256, 256));

        let binding = Rc::new(Binding {
            name: "indirect_offlock".into(),
            heap: true,
            table_entries: vec![(0, 4)],
            ..Default::default()
        });
        let pso = dummy_render_pso(&t);
        let mut list = MetalList::default();
        list.list.set_heaps(Some(&heap), None);
        list.list.set_graphics_pipeline(&pso, Topology::Triangles);
        list.list.set_graphics_binding(Some(binding.clone()));
        list.list.set_graphics_root_table(0, &heap, 0);
        list.list
            .draw_indirect(addr_va as u64 + 1024, false)
            .unwrap();

        let snap = t.host.remirror_snapshot();
        let prep = prepare_with_mode(&Lists::Owned(&[&list]), snap, Mode::On).unwrap();
        let hp = prep.heaps.get(&(Rc::as_ptr(&heap) as usize)).expect("indirect draw table span must be prepared off-lock");
        assert!(hp.find_span(0, 4).is_some());

        t.host.drop_heap(heap_start);
        drop(mem);
    }
}

