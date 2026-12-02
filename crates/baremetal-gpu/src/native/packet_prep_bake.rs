//! Read recorded bake inputs off `TITLE` before the submission enters `HoldSync`.
use super::FxMap;
use super::descriptors::{Decoded, Res, decode};
use super::glue::{Lists, MetalList, MetalTitle, with_title};
use super::list::{Cmd, NativeList};
use super::memory::PoolTable;
use super::textures::{bake::*, helpers};
use crate::descriptor::View;
use baremetal_metal::metal::Metal;
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

struct Snapshot {
    memory: Arc<PoolTable>,
    memory_epoch: u64,
    resource_epoch: u64,
    buffers: Arc<FxMap<usize, Res<()>>>,
}

struct Input<'a> {
    snap: &'a Snapshot,
    tables: RefCell<HashSet<HeapRead>>,
    block: RefCell<Vec<u8>>,
    observations: RefCell<Observations>,
}

#[derive(Default)]
struct Observations {
    ranges: Vec<Observed>,
    bytes: Vec<u8>,
}

struct Observed {
    address: u64,
    len: usize,
    offset: Option<usize>,
    descriptor_stride: Option<usize>,
}

impl Observations {
    fn record(
        &mut self,
        address: u64,
        bytes: &[u8],
        readable: bool,
        descriptor_stride: Option<usize>,
    ) {
        let offset = readable.then(|| {
            let offset = self.bytes.len();
            self.bytes.extend_from_slice(bytes);
            offset
        });
        self.ranges.push(Observed {
            address,
            len: bytes.len(),
            offset,
            descriptor_stride,
        });
    }

    fn unchanged(
        &self,
        memory: &PoolTable,
        generation: u64,
        buffer_generation: u64,
        scratch: &mut Vec<u8>,
        check: bool,
    ) -> bool {
        let mut unchanged = true;
        for range in &self.ranges {
            scratch.resize(range.len, 0);
            let readable = read_title_bytes(memory, range.address, scratch);
            let captured = range
                .offset
                .map(|offset| &self.bytes[offset..offset + range.len]);
            let current = readable.then_some(scratch.as_slice());
            let first_change = match (captured, current) {
                (Some(old), Some(now)) => old.iter().zip(now).enumerate().position(|(offset, (a, b))| {
                    range
                        .descriptor_stride
                        .is_none_or(|stride| offset % stride < 12)
                        && a != b
                }),
                (None, None) => None,
                _ => Some(0),
            };
            if let Some(offset) = first_change {
                if !check {
                    return false;
                }
                unchanged = false;
                let word = |bytes: Option<&[u8]>, start: usize| {
                    Some(u32::from_le_bytes(
                        bytes?.get(start..start + 4)?.try_into().ok()?,
                    ))
                };
                let descriptor_generation = |bytes| {
                    let stride = range.descriptor_stride?;
                    word(bytes, offset / stride * stride + 8)
                };
                tracing::info!(
                    source = if range.descriptor_stride.is_some() {
                        "descriptor"
                    } else {
                        "buffer"
                    },
                    address = range.address,
                    byte_offset = offset,
                    source_len = range.len,
                    old_word = ?word(captured, offset & !3),
                    new_word = ?word(current, offset & !3),
                    old_descriptor_generation = ?descriptor_generation(captured),
                    new_descriptor_generation = ?descriptor_generation(current),
                    memory_generation = generation,
                    buffer_generation,
                    frame = crate::frame::current(),
                    "off-lock bake source changed"
                );
            }
        }
        unchanged
    }
}

impl ReadViews for Input<'_> {
    fn record(&self, table: HeapRead, index: usize) -> [u8; 12] {
        self.tables.borrow_mut().insert(table);
        let mut record = [0; 12];
        if index < table.count {
            let address = table.start + index as u64 * 32;
            let readable = read_title_bytes(&self.snap.memory, address, &mut record);
            self.observations
                .borrow_mut()
                .record(address, &record, readable, Some(32));
        }
        record
    }

    fn records(&self, table: HeapRead, start: usize, end: usize, out: &mut Vec<[u8; 12]>) {
        if start >= end {
            return;
        }
        self.tables.borrow_mut().insert(table);
        let mut block = self.block.borrow_mut();
        block.resize((end - start) * 32, 0);
        let address = table.start + start as u64 * 32;
        if read_title_bytes(&self.snap.memory, address, &mut block) {
            self.observations
                .borrow_mut()
                .record(address, &block, true, Some(32));
            out.extend(
                block
                    .chunks_exact(32)
                    .map(|slot| <[u8; 12]>::try_from(&slot[..12]).unwrap()),
            );
        } else {
            out.extend((start..end).map(|index| self.record(table, index)));
        }
    }

    fn bytes(&self, memory: &PoolTable, address: u64, out: &mut [u8]) -> bool {
        let readable = read_title_bytes(memory, address, out);
        self.observations
            .borrow_mut()
            .record(address, out, readable, None);
        readable
    }

    fn buffer(&self, view: &View) -> Option<(u64, u32)> {
        match decode(view, &self.snap.buffers)? {
            Decoded::Buffer { addr, size } if addr != 0 && size != 0 => Some((addr, size)),
            _ => None,
        }
    }
}

type Shape = (u64, Vec<usize>, usize);

fn list_shape(list: &MetalList) -> Shape {
    let seg_lens = list
        .done
        .iter()
        .map(|(seg, _)| seg.cmds_len())
        .chain(std::iter::once(list.list.cmds_len()))
        .collect();
    (list.packet_epoch, seg_lens, list.fast.bake_draw_count())
}

struct Piece {
    shape: Shape,
    sources: DrawSources,
    dispatches: DrawSources,
    observations: Observations,
    tables: HashSet<HeapRead>,
}

pub(in crate::native) struct PreparedBake {
    snapshot: Snapshot,
    pieces: Vec<Piece>,
    started: std::time::Instant,
}

fn capture(list: &MetalList, snap: &Snapshot) -> Piece {
    let mut scan = ReadScan::new(snap.memory.clone());
    let mut dispatches = ReadScan::new(snap.memory.clone());
    let reads = Input {
        snap,
        tables: RefCell::default(),
        block: RefCell::default(),
        observations: RefCell::default(),
    };
    for (segment, _) in &list.done {
        visit_segment(segment, &mut scan, &mut dispatches, &reads);
    }
    visit_segment(&list.list, &mut scan, &mut dispatches, &reads);
    list.fast
        .visit_bake_draws(&mut scan, &mut dispatches, &reads);
    Piece {
        shape: list_shape(list),
        sources: scan.by_heap,
        dispatches: dispatches.by_heap,
        observations: reads.observations.into_inner(),
        tables: reads.tables.into_inner(),
    }
}

fn visit_segment(
    segment: &NativeList<Metal>,
    draws: &mut ReadScan,
    dispatches: &mut ReadScan,
    reads: &Input<'_>,
) {
    let dispatches_enabled =
        super::textures::switch::on(super::textures::switch::BAKE_DISPATCH_SOURCES);
    for cmd in &segment.cmds {
        match cmd {
            Cmd::Draw {
                binding: Some(b),
                root,
                heaps: (Some(heap), _),
                ..
            } if segment.may_bake && heap.kind == baremetal_backend::resources::HeapKind::Resource => {
                draws.visit(
                    reads,
                    b,
                    HeapRead::new(heap),
                    root.iter()
                        .enumerate()
                        .filter_map(|(i, r)| Some((i, ReadRoot::of(r.as_ref()?)?))),
                    |_, _| {},
                    false,
                );
            }
            Cmd::Dispatch {
                pso,
                root,
                heaps: (Some(heap), _),
                ..
            } if dispatches_enabled && heap.kind == baremetal_backend::resources::HeapKind::Resource => {
                let Some(b) = &pso.binding else { continue };
                dispatches.visit(
                    reads,
                    b,
                    HeapRead::new(heap),
                    root.iter()
                        .enumerate()
                        .filter_map(|(i, r)| Some((i, ReadRoot::of(r.as_ref()?)?))),
                    |_, _| {},
                    false,
                );
            }
            _ => {}
        }
    }
}

fn snapshot(title: &mut MetalTitle) -> Snapshot {
    let memory = title.host.memory();
    let memory_epoch = memory.generation();
    let (resource_epoch, buffers) = title.host.bake_buffer_snapshot();
    Snapshot {
        memory,
        memory_epoch,
        resource_epoch,
        buffers,
    }
}

pub(in crate::native) fn prepare(lists: &Lists<'_>) -> Option<PreparedBake> {
    if !prepare_enabled() {
        return None;
    }
    let snapshot = with_title(|title| Some(snapshot(title)))??;
    let started = std::time::Instant::now();
    let count = match lists {
        Lists::Live(raw) => raw.iter().filter(|l| !l.is_null()).count(),
        Lists::Owned(owned) => owned.len(),
    };
    if count == 0 {
        return Some(PreparedBake {
            snapshot,
            pieces: Vec::new(),
            started,
        });
    }
    let pieces = match lists {
        Lists::Live(raw) => {
            let live: Vec<usize> = raw
                .iter()
                .filter(|list| !list.is_null())
                .map(|&list| list as usize)
                .collect();
            let slots: Vec<OnceLock<Piece>> = (0..live.len()).map(|_| OnceLock::new()).collect();
            let next = AtomicUsize::new(0);
            let work = || loop {
                let index = next.fetch_add(1, Relaxed);
                let Some(&ptr) = live.get(index) else { break };
                let list = crate::list::native(ptr as crate::object::This)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let _ = slots[index].set(capture(&list, &snapshot));
            };
            if live.len() < 2 || !helpers::run(&work) {
                work();
            }
            slots
                .into_iter()
                .map(|piece| piece.into_inner().unwrap())
                .collect()
        }
        Lists::Owned(owned) => {
            let slots: Vec<OnceLock<Piece>> = (0..owned.len()).map(|_| OnceLock::new()).collect();
            let next = AtomicUsize::new(0);
            // SAFETY: `owned` borrows `&MetalList` items owned solely by the submit thread for the
            // synchronous duration of `prepare`; `Owned` lists are never mutated while `prepare` runs.
            let addrs: Vec<usize> = owned.iter().map(|&l| (l as *const MetalList) as usize).collect();
            let work = || loop {
                let index = next.fetch_add(1, Relaxed);
                let Some(&ptr) = addrs.get(index) else { break };
                // SAFETY: `ptr` comes from `owned` which stays valid and immutable until `work` joins.
                let list = unsafe { &*(ptr as *const MetalList) };
                let _ = slots[index].set(capture(list, &snapshot));
            };
            if addrs.len() < 2 || !helpers::run(&work) {
                work();
            }
            slots
                .into_iter()
                .map(|piece| piece.into_inner().unwrap())
                .collect()
        }
    };
    Some(PreparedBake {
        snapshot,
        pieces,
        started,
    })
}

fn normalize(sources: &mut DrawSources) {
    for (indices, _, _) in sources.values_mut() {
        indices.sort_unstable();
        indices.dedup();
    }
}

pub(in crate::native) fn apply(
    title: &mut MetalTitle,
    lists: &Lists<'_>,
    packet: Option<PreparedBake>,
) -> bool {
    apply_mode(title, lists, packet, record_mode())
}

fn shapes_match(lists: &Lists<'_>, pieces: &[Piece]) -> bool {
    let mut i = 0;
    let mut matched = true;
    lists.each(|list| {
        if matched {
            matched = pieces.get(i).is_some_and(|p| list_shape(list) == p.shape);
        }
        i += 1;
    });
    matched && i == pieces.len()
}

fn apply_mode(
    title: &mut MetalTitle,
    lists: &Lists<'_>,
    packet: Option<PreparedBake>,
    mode: RecordMode,
) -> bool {
    let Some(packet) = packet else { return false };
    let _lock = lock_timer();
    if title.host.bake_buffer_epoch() != Some(packet.snapshot.resource_epoch)
        || packet.snapshot.memory.generation() != packet.snapshot.memory_epoch
        || !shapes_match(lists, &packet.pieces)
    {
        return false;
    }
    let check = mode == RecordMode::Check;
    let mut scratch = Vec::new();
    let mut unchanged = true;
    for piece in &packet.pieces {
        if !piece.observations.unchanged(
            &packet.snapshot.memory,
            packet.snapshot.memory_epoch,
            packet.snapshot.resource_epoch,
            &mut scratch,
            check,
        ) {
            if !check {
                return false;
            }
            unchanged = false;
        }
    }
    // Pool mappings can change outside TITLE. Do not publish a packet if they changed
    // while validation was reading its ranges.
    if packet.snapshot.memory.generation() != packet.snapshot.memory_epoch {
        return false;
    }
    let Some(mut scan) = combine(title, packet.snapshot.memory, packet.pieces) else {
        return false;
    };
    title.scan_held(&mut scan);
    if check {
        let mut expected = HeapDrawScan::new(title.host.memory());
        super::list_local::scan_heap_draw_sources(title, lists, &mut expected);
        title.scan_held(&mut expected);
        normalize(&mut expected.reads.by_heap);
        normalize(&mut expected.dispatches.by_heap);
        let generation = packet.snapshot.memory_epoch;
        let (draws, draw_diffs) = report_differences(
            title,
            &scan.reads.by_heap,
            &expected.reads.by_heap,
            generation,
            packet.snapshot.resource_epoch,
            "draw",
            unchanged,
        );
        let (dispatches, dispatch_diffs) = report_differences(
            title,
            &scan.dispatches.by_heap,
            &expected.dispatches.by_heap,
            generation,
            packet.snapshot.resource_epoch,
            "dispatch",
            unchanged,
        );
        let snapshot_diffs = draw_diffs + dispatch_diffs;
        static COMPARED: AtomicU64 = AtomicU64::new(0);
        static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
        static STALE: AtomicU64 = AtomicU64::new(0);
        static SNAPSHOT_DIFFS: AtomicU64 = AtomicU64::new(0);
        let previous = COMPARED.fetch_add(draws + dispatches, Relaxed);
        let total = previous + draws + dispatches;
        let accepted_diffs = if unchanged { snapshot_diffs } else { 0 };
        let differences = DIFFERENCES.fetch_add(accepted_diffs, Relaxed) + accepted_diffs;
        let snapshot_differences =
            SNAPSHOT_DIFFS.fetch_add(snapshot_diffs, Relaxed) + snapshot_diffs;
        let stale_packets = STALE.fetch_add(u64::from(!unchanged), Relaxed) + u64::from(!unchanged);
        if (previous == 0 && total != 0)
            || previous / 1024 != total / 1024
            || snapshot_diffs != 0
            || !unchanged
        {
            tracing::info!(
                compared = total,
                differences,
                stale_packets,
                snapshot_diffs,
                snapshot_differences,
                "off-lock bake check"
            );
        }
        title.finish_heap_draw_scan(expected);
        return true;
    }
    if !scan.reads.by_heap.is_empty() || !scan.dispatches.by_heap.is_empty() {
        title.host.begin_mirror_scope();
        scan.reads.since = Some(packet.started);
    }
    title.finish_heap_draw_scan(scan);
    true
}

fn report_differences(
    title: &MetalTitle,
    captured: &DrawSources,
    ordered: &DrawSources,
    memory_generation: u64,
    buffer_generation: u64,
    work: &str,
    unchanged: bool,
) -> (u64, u64) {
    let mut compared = 0;
    let mut differences = 0;
    for heap in captured
        .keys()
        .chain(ordered.keys().filter(|heap| !captured.contains_key(heap)))
    {
        compared += 1;
        let old = captured.get(heap);
        let new = ordered.get(heap);
        let old_indices = old.map_or(&[][..], |e| e.0.as_slice());
        let new_indices = new.map_or(&[][..], |e| e.0.as_slice());
        if old_indices == new_indices && old.map(|e| e.2) == new.map(|e| e.2) {
            continue;
        }
        differences += 1;
        let native = title
            .host
            .heap_at(heap.start)
            .filter(|(h, at)| *at == 0 && heap.matches(h.as_ref()));
        for (side, indices, other) in [
            ("captured", old_indices, new_indices),
            ("ordered", new_indices, old_indices),
        ] {
            for &index in indices.iter().filter(|i| other.binary_search(i).is_err()) {
                let texture_id = native
                    .as_ref()
                    .and_then(|(h, _)| title.host.entry_texture(h, index).map(|(key, _)| key));
                let descriptor_generation = native.as_ref().map(|(h, _)| {
                    u32::from_le_bytes(title.host.entry_record(h, index)[8..12].try_into().unwrap())
                });
                tracing::info!(
                    work,
                    side,
                    descriptor_generation,
                    texture_id,
                    heap = heap.start,
                    index,
                    byte_offset = index * 32,
                    memory_generation,
                    buffer_generation,
                    unchanged,
                    frame = crate::frame::current(),
                    "off-lock bake candidate differs"
                );
            }
        }
        if old.map(|e| e.2) != new.map(|e| e.2) {
            tracing::info!(
                work,
                heap = heap.start,
                captured_commands = ?old.map(|e| e.2),
                ordered_commands = ?new.map(|e| e.2),
                memory_generation,
                buffer_generation,
                unchanged,
                frame = crate::frame::current(),
                "off-lock bake command count differs"
            );
        }
    }
    (compared, differences)
}

fn combine(
    title: &MetalTitle,
    memory: Arc<PoolTable>,
    pieces: Vec<Piece>,
) -> Option<HeapDrawScan<Metal>> {
    let mut scan = HeapDrawScan::new(memory);
    for piece in pieces {
        for key in piece
            .tables
            .into_iter()
            .chain(piece.sources.keys().copied())
            .chain(piece.dispatches.keys().copied())
        {
            let (heap, index) = title.host.heap_at(key.start)?;
            if index != 0 || !key.matches(heap.as_ref()) {
                return None;
            }
            scan.heaps.entry(key).or_insert(heap);
        }
        for (part, sources) in [
            (&mut scan.reads, piece.sources),
            (&mut scan.dispatches, piece.dispatches),
        ] {
            for (heap, (indices, name, draws)) in sources {
                let entry = part
                    .by_heap
                    .entry(heap)
                    .or_insert_with(|| (Vec::new(), name, 0));
                entry.0.extend(indices);
                entry.2 += draws;
            }
        }
    }
    normalize(&mut scan.reads.by_heap);
    normalize(&mut scan.dispatches.by_heap);
    Some(scan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::list::Binding;
    use crate::native::memory::{PoolInfo, PoolObserver};
    use baremetal_backend::resources::{
        Cull, Format, HeapKind, RenderPipelineDesc, Topology, VertexAttr, VertexFormat, VertexStream,
    };
    use baremetal_metal::frame_time;
    use std::rc::Rc;

    #[test]
    fn offlock_bake_prepare_validates_unchanged_and_rejects_mutated_buffers() {
        let mut mem = vec![0u8; 4096];
        let addr = mem.as_mut_ptr() as u64;
        let pool = PoolInfo {
            id: 91_001,
            base: addr as usize,
            len: mem.len(),
            memory_entry: None,
        };
        let mut records = [0u32; 8 * 4];
        let heap_start = records.as_mut_ptr() as u64;
        crate::descriptor::record(heap_start, View::Shader(0x5e00_9911, None));
        crate::descriptor::record(heap_start + 32, View::Shader(0x5e00_9912, None));
        let write = |val: u32, m: &mut [u8]| {
            m[..4].copy_from_slice(&val.to_le_bytes());
        };
        write(1, &mut mem);

        let mut list = MetalList::default();
        with_title(|t| {
            t.host.memory().pool_created(&pool);
            t.host.memory().mapped(addr as usize, mem.len(), &pool, 0);
            let heap = t.host.heap(HeapKind::Resource, heap_start, 4).unwrap();
            let attrs = [
                VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 0 },
                VertexAttr { format: VertexFormat::Float2, slot: 0, offset: 8 },
                VertexAttr { format: VertexFormat::Float4, slot: 0, offset: 16 },
            ];
            let dummy_pso = t
                .host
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
                .unwrap();
            let b = Rc::new(Binding {
                name: "offlock_bake_test".into(),
                heap: true,
                views: vec![(0, crate::native::list::View::Cbv)],
                ..Default::default()
            });
            list.list.set_heaps(Some(&heap), None);
            list.list.set_graphics_pipeline(&dummy_pso, Topology::Triangles);
            list.list.set_graphics_binding(Some(b));
            list.list.set_graphics_root_view(0, addr);
            list.list.draw_instanced(3, 1, 0, 0).unwrap();
            list.list.may_bake = true;
            let snap = snapshot(t);

            let _ = frame_time::enabled();
            let lists = Lists::Owned(&[&list]);
            let good = PreparedBake {
                snapshot: Snapshot {
                    memory: snap.memory.clone(),
                    memory_epoch: snap.memory_epoch,
                    resource_epoch: snap.resource_epoch,
                    buffers: snap.buffers.clone(),
                },
                pieces: vec![capture(&list, &snap)],
                started: std::time::Instant::now(),
            };
            assert_eq!(good.pieces[0].sources[&HeapRead::new(&heap)].0, [1]);

            write(2, &mut mem);
            let stale = PreparedBake {
                snapshot: Snapshot {
                    memory: snap.memory.clone(),
                    memory_epoch: snap.memory_epoch,
                    resource_epoch: snap.resource_epoch,
                    buffers: snap.buffers.clone(),
                },
                pieces: vec![capture(
                    &list,
                    &Snapshot {
                        memory: snap.memory.clone(),
                        memory_epoch: snap.memory_epoch,
                        resource_epoch: snap.resource_epoch,
                        buffers: snap.buffers.clone(),
                    },
                )],
                started: std::time::Instant::now(),
            };
            write(1, &mut mem);
            assert!(apply_mode(t, &lists, Some(good), RecordMode::On));
            write(3, &mut mem);
            assert!(!apply_mode(t, &lists, Some(stale), RecordMode::On));
        })
        .unwrap();
    }
}
