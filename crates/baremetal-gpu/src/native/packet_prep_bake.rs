//! Read recorded bake inputs off `TITLE` before the submission enters `HoldSync`.
use super::FxMap;
use super::descriptors::{Decoded, Res, decode};
use super::glue::{Lists, MetalList, MetalTitle, with_title};
use super::list::{Binding, Cmd, NativeList, Root};
use super::memory::PoolTable;
use super::textures::{bake::*, helpers};
use crate::descriptor::View;
use baremetal_metal::metal::Metal;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

struct Snapshot {
    memory: Arc<PoolTable>,
    memory_epoch: u64,
    resource_epoch: u64,
    buffers: Arc<FxMap<usize, Res<()>>>,
    held_fresh: Vec<HeldWork>,
}

enum HeldRoot {
    Constants(Vec<u32>),
    View(u64),
    Table(HeapRead, usize),
}

impl HeldRoot {
    fn as_read_root(&self) -> ReadRoot<'_> {
        match self {
            HeldRoot::Constants(c) => ReadRoot::Constants(c),
            HeldRoot::View(a) => ReadRoot::View(*a),
            HeldRoot::Table(h, i) => ReadRoot::Table(*h, *i),
        }
    }
}

struct HeldCmd {
    is_draw: bool,
    heap: HeapRead,
    binding: Binding,
    roots: Vec<(usize, HeldRoot)>,
}

struct HeldWork {
    key: usize,
    cmds: Vec<HeldCmd>,
}

struct PreparedHeld {
    key: usize,
    found: Vec<(HeapRead, Vec<usize>, String, u64)>,
    fp: u64,
    bufs: Vec<BufRec>,
    records: Vec<(HeapRead, usize, usize, u64)>,
    words: Vec<(u64, Option<[u8; 4]>)>,
    obs_ids: Vec<usize>,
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
    seen: FxMap<(u64, usize, Option<usize>), usize>,
}

struct Observed {
    address: u64,
    len: usize,
    offset: Option<usize>,
    descriptor_stride: Option<usize>,
}

impl Observations {
    fn record_opt(
        &mut self,
        address: u64,
        bytes: Option<&[u8]>,
        len: usize,
        descriptor_stride: Option<usize>,
    ) -> usize {
        let key = (address, len, descriptor_stride);
        if let Some(&idx) = self.seen.get(&key) {
            let prev = &self.ranges[idx];
            let same = match (prev.offset, bytes) {
                (Some(off), Some(b)) => &self.bytes[off..off + len] == b,
                (None, None) => true,
                _ => false,
            };
            if same {
                return idx;
            }
        }
        let offset = bytes.map(|b| {
            let off = self.bytes.len();
            self.bytes.extend_from_slice(b);
            off
        });
        let idx = self.ranges.len();
        self.ranges.push(Observed {
            address,
            len,
            offset,
            descriptor_stride,
        });
        self.seen.insert(key, idx);
        idx
    }

    fn record(
        &mut self,
        address: u64,
        bytes: &[u8],
        readable: bool,
        descriptor_stride: Option<usize>,
    ) -> usize {
        self.record_opt(address, readable.then_some(bytes), bytes.len(), descriptor_stride)
    }

    fn merge_from(&mut self, other: &Observations) -> Vec<usize> {
        let mut ids = Vec::with_capacity(other.ranges.len());
        for range in &other.ranges {
            let captured = range
                .offset
                .map(|off| &other.bytes[off..off + range.len]);
            let id = self.record_opt(range.address, captured, range.len, range.descriptor_stride);
            ids.push(id);
        }
        ids
    }

    fn validate(
        &self,
        memory: &PoolTable,
        generation: u64,
        buffer_generation: u64,
        scratch: &mut Vec<u8>,
        check: bool,
    ) -> (bool, Vec<bool>) {
        let mut valid = vec![true; self.ranges.len()];
        if self.ranges.is_empty() {
            return (true, valid);
        }
        let mut fallback = Vec::new();
        let mut unchanged = true;
        memory.with_linear_reader(|reader| {
            for (idx, range) in self.ranges.iter().enumerate() {
                if let Some(captured) =
                    range.offset.map(|off| &self.bytes[off..off + range.len])
                {
                    if let Some(eq) =
                        reader.slice_eq_volatile(range.address, captured, range.descriptor_stride)
                    {
                        note_test_read();
                        if !eq {
                            unchanged = false;
                            valid[idx] = false;
                            if check {
                                fallback.push(idx);
                            }
                        }
                    } else {
                        fallback.push(idx);
                    }
                } else {
                    fallback.push(idx);
                }
            }
        });
        for idx in fallback {
            let range = &self.ranges[idx];
            scratch.resize(range.len, 0);
            let readable = read_title_bytes(memory, range.address, scratch);
            let captured = range
                .offset
                .map(|offset| &self.bytes[offset..offset + range.len]);
            let current = readable.then_some(scratch.as_slice());
            let first_change = match (captured, current) {
                (Some(old), Some(now)) => {
                    old.iter().zip(now).enumerate().position(|(offset, (a, b))| {
                        range
                            .descriptor_stride
                            .is_none_or(|stride| offset % stride < 12)
                            && a != b
                    })
                }
                (None, None) => None,
                _ => Some(0),
            };
            if let Some(offset) = first_change {
                unchanged = false;
                valid[idx] = false;
                if check {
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
        }
        (unchanged, valid)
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
    obs_ids: Vec<usize>,
    tables: HashSet<HeapRead>,
}

pub(in crate::native) struct PreparedBake {
    snapshot: Snapshot,
    observations: Observations,
    pieces: Vec<Piece>,
    merged_tables: Vec<HeapRead>,
    merged_reads: DrawSources,
    merged_dispatches: DrawSources,
    held_fresh: Vec<PreparedHeld>,
    started: std::time::Instant,
}

fn capture_held(work: HeldWork, snap: &Snapshot) -> (PreparedHeld, Observations) {
    let mut draws = ReadScan::new(snap.memory.clone());
    let mut dispatches = ReadScan::new(snap.memory.clone());
    draws.set_track_held();
    dispatches.set_track_held();
    let reads = Input {
        snap,
        tables: RefCell::default(),
        block: RefCell::default(),
        observations: RefCell::default(),
    };
    for cmd in &work.cmds {
        let scan = if cmd.is_draw { &mut draws } else { &mut dispatches };
        scan.visit(
            &reads,
            &cmd.binding,
            cmd.heap,
            cmd.roots.iter().map(|(i, r)| (*i, r.as_read_root())),
            |_, _| {},
            false,
            &mut |_, _, _| {},
        );
    }
    let rt = draws.take_track_held().unwrap_or_default();
    let dt = dispatches.take_track_held().unwrap_or_default();
    let (fp, bufs, records, words) = merge_held_tracks(rt, dt);
    let found = draws
        .by_heap
        .into_iter()
        .chain(dispatches.by_heap)
        .map(|(k, (ix, name, count))| (k, ix, name, count))
        .collect();
    let observations = reads.observations.into_inner();
    let obs_ids = (0..observations.ranges.len()).collect();
    (
        PreparedHeld {
            key: work.key,
            found,
            fp,
            bufs,
            records,
            words,
            obs_ids,
        },
        observations,
    )
}

fn capture(list: &MetalList, snap: &Snapshot) -> (Piece, Observations) {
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
    let observations = reads.observations.into_inner();
    let obs_ids = (0..observations.ranges.len()).collect();
    (
        Piece {
            shape: list_shape(list),
            sources: scan.by_heap,
            dispatches: dispatches.by_heap,
            obs_ids,
            tables: reads.tables.into_inner(),
        },
        observations,
    )
}

fn build_prepared(
    snapshot: Snapshot,
    mut raw: Vec<(Piece, Observations)>,
    raw_held: Vec<(PreparedHeld, Observations)>,
    started: std::time::Instant,
) -> PreparedBake {
    let mut observations = if raw.is_empty() {
        Observations::default()
    } else {
        std::mem::take(&mut raw[0].1)
    };
    let mut pieces = Vec::with_capacity(raw.len());
    let mut table_set: HashSet<HeapRead> = HashSet::default();
    let mut merged_reads: DrawSources = HashMap::default();
    let mut merged_dispatches: DrawSources = HashMap::default();
    for (i, (mut piece, obs)) in raw.into_iter().enumerate() {
        if i > 0 {
            piece.obs_ids = observations.merge_from(&obs);
        }
        table_set.extend(
            piece
                .tables
                .iter()
                .copied()
                .chain(piece.sources.keys().copied())
                .chain(piece.dispatches.keys().copied()),
        );
        for (part, sources) in [
            (&mut merged_reads, &piece.sources),
            (&mut merged_dispatches, &piece.dispatches),
        ] {
            for (&heap, (indices, name, draws)) in sources {
                let entry = part
                    .entry(heap)
                    .or_insert_with(|| (Vec::new(), name.clone(), 0));
                entry.0.extend_from_slice(indices);
                entry.2 += *draws;
            }
        }
        pieces.push(piece);
    }
    normalize(&mut merged_reads);
    normalize(&mut merged_dispatches);
    let merged_tables: Vec<HeapRead> = table_set.into_iter().collect();
    let mut held_fresh = Vec::with_capacity(raw_held.len());
    for (mut held, obs) in raw_held {
        if !obs.ranges.is_empty() {
            held.obs_ids = observations.merge_from(&obs);
        }
        held_fresh.push(held);
    }
    PreparedBake {
        snapshot,
        observations,
        pieces,
        merged_tables,
        merged_reads,
        merged_dispatches,
        held_fresh,
        started,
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
                    &mut |_, _, _| {},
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
                    &mut |_, _, _| {},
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
    let mut held_fresh = Vec::new();
    let dispatches_enabled =
        super::textures::switch::on(super::textures::switch::BAKE_DISPATCH_SOURCES);
    let held_mode = if record_mode() == RecordMode::Check {
        None
    } else {
        held_once_mode()
            .map(|verify| (HELD_ONCE_KEEP - 1, verify))
            .or_else(held_rescan_age)
    };
    if let Some((age, false)) = held_mode {
        let serial = title.sync_serial;
        for seg in title.held.segments() {
            let key = std::rc::Rc::as_ptr(seg) as usize;
            if title
                .held_scanned
                .get(&key)
                .is_some_and(|e| serial.saturating_sub(e.1) <= age)
            {
                continue;
            }
            let mut cmds = Vec::new();
            let extract_roots = |root: &[Option<Root<Metal>>]| -> Vec<(usize, HeldRoot)> {
                root.iter()
                    .enumerate()
                    .filter_map(|(i, r)| {
                        Some((
                            i,
                            match r.as_ref()? {
                                Root::Constants(c) => HeldRoot::Constants(c.clone()),
                                Root::View(a) => HeldRoot::View(*a),
                                Root::Table(h, idx)
                                    if h.kind == baremetal_backend::resources::HeapKind::Resource =>
                                {
                                    HeldRoot::Table(HeapRead::new(h), *idx)
                                }
                                Root::Table(..) => return None,
                            },
                        ))
                    })
                    .collect()
            };
            for cmd in &seg.cmds {
                match cmd {
                    Cmd::Draw {
                        binding: Some(b),
                        root,
                        heaps: (Some(heap), _),
                        ..
                    } if seg.may_bake
                        && heap.kind == baremetal_backend::resources::HeapKind::Resource
                        && is_heap_draw(b) =>
                    {
                        cmds.push(HeldCmd {
                            is_draw: true,
                            heap: HeapRead::new(heap),
                            binding: Binding::clone(b),
                            roots: extract_roots(root),
                        });
                    }
                    Cmd::Dispatch {
                        pso,
                        root,
                        heaps: (Some(heap), _),
                        ..
                    } if dispatches_enabled
                        && heap.kind == baremetal_backend::resources::HeapKind::Resource =>
                    {
                        let Some(b) = &pso.binding else { continue };
                        if is_heap_draw(b) {
                            cmds.push(HeldCmd {
                                is_draw: false,
                                heap: HeapRead::new(heap),
                                binding: Binding::clone(b),
                                roots: extract_roots(root),
                            });
                        }
                    }
                    _ => {}
                }
            }
            held_fresh.push(HeldWork { key, cmds });
        }
    }
    Snapshot {
        memory,
        memory_epoch,
        resource_epoch,
        buffers,
        held_fresh,
    }
}

pub(in crate::native) fn prepare(lists: &Lists<'_>) -> Option<PreparedBake> {
    if !prepare_enabled() {
        return None;
    }
    let mut snapshot = with_title(|title| Some(snapshot(title)))??;
    let started = std::time::Instant::now();
    let held_works = std::mem::take(&mut snapshot.held_fresh);
    let count = match lists {
        Lists::Live(raw) => raw.iter().filter(|l| !l.is_null()).count(),
        Lists::Owned(owned) => owned.len(),
    };
    if count == 0 && held_works.is_empty() {
        return Some(PreparedBake {
            snapshot,
            observations: Observations::default(),
            pieces: Vec::new(),
            merged_tables: Vec::new(),
            merged_reads: HashMap::default(),
            merged_dispatches: HashMap::default(),
            held_fresh: Vec::new(),
            started,
        });
    }
    let held_slots: Vec<OnceLock<(PreparedHeld, Observations)>> =
        (0..held_works.len()).map(|_| OnceLock::new()).collect();
    let held_works: Vec<std::sync::Mutex<Option<HeldWork>>> =
        held_works.into_iter().map(|w| std::sync::Mutex::new(Some(w))).collect();
    let raw = match lists {
        Lists::Live(raw) => {
            let live: Vec<usize> = raw
                .iter()
                .filter(|list| !list.is_null())
                .map(|&list| list as usize)
                .collect();
            let slots: Vec<OnceLock<(Piece, Observations)>> =
                (0..live.len()).map(|_| OnceLock::new()).collect();
            let total = live.len() + held_works.len();
            let next = AtomicUsize::new(0);
            let work = || loop {
                let index = next.fetch_add(1, Relaxed);
                if index >= total {
                    break;
                }
                if let Some(&ptr) = live.get(index) {
                    let list = crate::list::native(ptr as crate::object::This)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let _ = slots[index].set(capture(&list, &snapshot));
                } else {
                    let h_idx = index - live.len();
                    if let Some(hw) = held_works[h_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        let _ = held_slots[h_idx].set(capture_held(hw, &snapshot));
                    }
                }
            };
            if total < 2 || !helpers::run(&work) {
                work();
            }
            slots
                .into_iter()
                .map(|piece| piece.into_inner().unwrap())
                .collect()
        }
        Lists::Owned(owned) => {
            let slots: Vec<OnceLock<(Piece, Observations)>> =
                (0..owned.len()).map(|_| OnceLock::new()).collect();
            // SAFETY: `owned` borrows `&MetalList` items owned solely by the submit thread for the
            // synchronous duration of `prepare`; `Owned` lists are never mutated while `prepare` runs.
            let addrs: Vec<usize> = owned.iter().map(|&l| (l as *const MetalList) as usize).collect();
            let total = addrs.len() + held_works.len();
            let next = AtomicUsize::new(0);
            let work = || loop {
                let index = next.fetch_add(1, Relaxed);
                if index >= total {
                    break;
                }
                if let Some(&ptr) = addrs.get(index) {
                    // SAFETY: `ptr` comes from `owned` which stays valid and immutable until `work` joins.
                    let list = unsafe { &*(ptr as *const MetalList) };
                    let _ = slots[index].set(capture(list, &snapshot));
                } else {
                    let h_idx = index - addrs.len();
                    if let Some(hw) = held_works[h_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        let _ = held_slots[h_idx].set(capture_held(hw, &snapshot));
                    }
                }
            };
            if total < 2 || !helpers::run(&work) {
                work();
            }
            slots
                .into_iter()
                .map(|piece| piece.into_inner().unwrap())
                .collect()
        }
    };
    let raw_held = held_slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap())
        .collect();
    Some(build_prepared(snapshot, raw, raw_held, started))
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

fn shapes_ok(lists: &Lists<'_>, pieces: &[Piece]) -> Option<Vec<bool>> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut overflow = false;
    lists.each(|list| {
        if let Some(piece) = pieces.get(out.len()) {
            out.push(list_shape(list) == piece.shape);
        } else {
            overflow = true;
        }
    });
    (!overflow && out.len() == pieces.len()).then_some(out)
}

fn apply_mode(
    title: &mut MetalTitle,
    lists: &Lists<'_>,
    packet: Option<PreparedBake>,
    mode: RecordMode,
) -> bool {
    let Some(packet) = packet else { return false };
    let _lock = lock_timer();
    let Some(shape_ok) = shapes_ok(lists, &packet.pieces) else {
        return false;
    };
    if title.host.bake_buffer_epoch() != Some(packet.snapshot.resource_epoch)
        || packet.snapshot.memory.generation() != packet.snapshot.memory_epoch
    {
        return false;
    }
    let check = mode == RecordMode::Check;
    if check && !shape_ok.iter().all(|&ok| ok) {
        return false;
    }
    let mut scratch = Vec::new();
    let (unchanged, range_ok) = packet.observations.validate(
        &packet.snapshot.memory,
        packet.snapshot.memory_epoch,
        packet.snapshot.resource_epoch,
        &mut scratch,
        check,
    );
    // Pool mappings can change outside TITLE. Do not publish a packet if they changed
    // while validation was reading its ranges.
    if packet.snapshot.memory.generation() != packet.snapshot.memory_epoch {
        return false;
    }
    if check {
        let Some(mut scan) = combine(title, packet.snapshot.memory, packet.pieces, None) else {
            return false;
        };
        title.scan_held(&mut scan);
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

    let all_shapes_ok = shape_ok.iter().all(|&ok| ok);
    let mut scan = if unchanged && all_shapes_ok {
        let Some(scan) = combine_premerged(
            title,
            packet.snapshot.memory,
            packet.merged_tables,
            packet.merged_reads,
            packet.merged_dispatches,
        ) else {
            return false;
        };
        scan
    } else {
        let piece_valid: Vec<bool> = shape_ok
            .iter()
            .zip(&packet.pieces)
            .map(|(&ok, piece)| ok && piece.obs_ids.iter().all(|&id| range_ok[id]))
            .collect();
        if !piece_valid.iter().any(|&ok| ok) {
            return false;
        }
        let Some(mut scan) =
            combine(title, packet.snapshot.memory, packet.pieces, Some(&piece_valid))
        else {
            return false;
        };
        let mut idx = 0usize;
        let mut rescanned = false;
        lists.each(|list| {
            if !piece_valid[idx] {
                super::list_local::scan_heap_draw_sources_for_list(title, list, &mut scan);
                rescanned = true;
            }
            idx += 1;
        });
        if rescanned {
            normalize(&mut scan.reads.by_heap);
            normalize(&mut scan.dispatches.by_heap);
        }
        scan
    };
    let mut prevalidated = super::FxSet::default();
    if !packet.held_fresh.is_empty()
        && let Some((age, false)) = held_once_mode()
            .map(|verify| (HELD_ONCE_KEEP - 1, verify))
            .or_else(held_rescan_age)
    {
        let held_live: super::FxMap<usize, &std::rc::Rc<NativeList<Metal>>> = title
            .held
            .segments()
            .map(|s| (std::rc::Rc::as_ptr(s) as usize, s))
            .collect();
        let serial = title.sync_serial;
        for ph in packet.held_fresh {
            let Some(&seg) = held_live.get(&ph.key) else { continue };
            if title
                .held_scanned
                .get(&ph.key)
                .is_some_and(|e| serial.saturating_sub(e.1) <= age)
            {
                continue;
            }
            if !ph.obs_ids.iter().all(|&id| range_ok[id]) {
                continue;
            }
            let mut resolved_found = Vec::with_capacity(ph.found.len());
            let mut heaps_ok = true;
            for (hr, indices, name, draws) in ph.found {
                let Some((heap, at)) = title.host.heap_at(hr.start) else {
                    heaps_ok = false;
                    break;
                };
                if at != 0 || !hr.matches(heap.as_ref()) {
                    heaps_ok = false;
                    break;
                }
                resolved_found.push((heap, indices, std::rc::Rc::from(&*name), draws));
            }
            if !heaps_ok {
                continue;
            }
            let mut resolved_records = Vec::with_capacity(ph.records.len());
            for (hr, at, end, hash) in ph.records {
                let Some((heap, idx0)) = title.host.heap_at(hr.start) else {
                    heaps_ok = false;
                    break;
                };
                if idx0 != 0 || !hr.matches(heap.as_ref()) {
                    heaps_ok = false;
                    break;
                }
                resolved_records.push((heap, at, end, hash));
            }
            if !heaps_ok {
                continue;
            }
            let deps = HeldDeps {
                records: resolved_records,
                words: ph.words,
                record_gens: Default::default(),
            };
            title.held_scanned.insert(
                ph.key,
                (
                    std::rc::Rc::downgrade(seg),
                    serial,
                    resolved_found,
                    ph.fp,
                    ph.bufs,
                    0,
                    deps,
                ),
            );
            prevalidated.insert(ph.key);
        }
    }
    title.scan_held_with_prevalidated(
        &mut scan,
        (!prevalidated.is_empty()).then_some(&prevalidated),
    );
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

fn combine_premerged(
    title: &MetalTitle,
    memory: Arc<PoolTable>,
    tables: Vec<HeapRead>,
    reads: DrawSources,
    dispatches: DrawSources,
) -> Option<HeapDrawScan<Metal>> {
    let mut scan = HeapDrawScan::new(memory);
    for key in tables {
        let (heap, index) = title.host.heap_at(key.start)?;
        if index != 0 || !key.matches(heap.as_ref()) {
            return None;
        }
        scan.heaps.insert(key, heap);
    }
    scan.reads.by_heap = reads;
    scan.dispatches.by_heap = dispatches;
    Some(scan)
}

fn combine(
    title: &MetalTitle,
    memory: Arc<PoolTable>,
    pieces: Vec<Piece>,
    selected: Option<&[bool]>,
) -> Option<HeapDrawScan<Metal>> {
    let mut scan = HeapDrawScan::new(memory);
    for (idx, piece) in pieces.into_iter().enumerate() {
        if selected.is_some_and(|mask| !mask[idx]) {
            continue;
        }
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

    fn test_title() -> Option<MetalTitle> {
        if !std::path::Path::new(baremetal_metal::msc::DEFAULT_DYLIB).exists()
            && std::env::var_os("BAREMETAL_MSC_DYLIB").is_none()
        {
            baremetal_metal::msc::skip_or_fail("Metal Shader Converter not installed");
            return None;
        }
        Some(MetalTitle::new(Metal::for_shader_test()?, Arc::new(PoolTable::default())))
    }

    #[test]
    fn offlock_bake_prepare_validates_unchanged_and_rejects_mutated_buffers() {
        let Some(mut t) = test_title() else { return };
        let t = &mut t;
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
            let good = build_prepared(
                Snapshot {
                    memory: snap.memory.clone(),
                    memory_epoch: snap.memory_epoch,
                    resource_epoch: snap.resource_epoch,
                    buffers: snap.buffers.clone(),
                    held_fresh: Vec::new(),
                },
                vec![capture(&list, &snap)],
                Vec::new(),
                std::time::Instant::now(),
            );
            assert_eq!(good.pieces[0].sources[&HeapRead::new(&heap)].0, [1]);

            write(2, &mut mem);
            let stale = build_prepared(
                Snapshot {
                    memory: snap.memory.clone(),
                    memory_epoch: snap.memory_epoch,
                    resource_epoch: snap.resource_epoch,
                    buffers: snap.buffers.clone(),
                    held_fresh: Vec::new(),
                },
                vec![capture(
                    &list,
                    &Snapshot {
                        memory: snap.memory.clone(),
                        memory_epoch: snap.memory_epoch,
                        resource_epoch: snap.resource_epoch,
                        buffers: snap.buffers.clone(),
                        held_fresh: Vec::new(),
                    },
                )],
                Vec::new(),
                std::time::Instant::now(),
            );
        write(1, &mut mem);
        assert!(apply_mode(t, &lists, Some(good), RecordMode::On));
        write(3, &mut mem);
        assert!(!apply_mode(t, &lists, Some(stale), RecordMode::On));
        t.host.drop_heap(heap_start);
    }

    #[test]
    fn profile_packet_prep_bake_apply_overhead() {
        let Some(mut t) = test_title() else { return };
        let t = &mut t;
        let mut mem = vec![0u8; 64 * 1024];
        let addr = mem.as_mut_ptr() as u64;
        let pool = PoolInfo {
            id: 91_002,
            base: addr as usize,
            len: mem.len(),
            memory_entry: None,
        };
        let mut records = [0u32; 8 * 256];
        let heap_start = records.as_mut_ptr() as u64;
        for i in 0..64usize {
            crate::descriptor::record(heap_start + i as u64 * 32, View::Shader(0x5e00_a000 + i, None));
        }
        for i in 64..128 {
            crate::descriptor::record(heap_start + i as u64 * 32, View::Constant(addr + (i as u64 - 64) * 256, 256));
        }
        for (i, chunk) in mem.chunks_exact_mut(4).enumerate() {
            let val = if i % 4 == 0 { (i % 64) as u32 } else { 999_999 };
            chunk.copy_from_slice(&val.to_le_bytes());
        }
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(addr as usize, mem.len(), &pool, 0);
        let heap = t.host.heap(HeapKind::Resource, heap_start, 256).unwrap();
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
                name: "offlock_bake_prof".into(),
                heap: true,
                views: vec![(0, crate::native::list::View::Cbv)],
                table_entries: vec![(1, 16)],
                texture_indices: vec![crate::native::list::StageTextureIndex {
                    constants: 0,
                    base_view: None,
                    dword: 0,
                    mask: 0xff,
                    table: 1,
                    entry: 0,
                    byte_offset: 0,
                    stride: 0,
                    wide: false,
                    kind: 0,
                }],
                ..Default::default()
            });
            let mut owned_lists = Vec::new();
            for l in 0..8 {
                let mut list = MetalList::default();
                list.list.set_heaps(Some(&heap), None);
                list.list.set_graphics_pipeline(&dummy_pso, Topology::Triangles);
                list.list.set_graphics_binding(Some(b.clone()));
                list.list.may_bake = true;
                for d in 0..125 {
                    let cb = addr + ((l * 8 + (d % 8)) as u64) * 256;
                    list.list.set_graphics_root_constants(0, &[0, 1, 2]);
                    list.list.set_graphics_root_view(0, cb);
                    list.list.set_graphics_root_table(1, &heap, 64);
                    list.list.draw_instanced(3, 1, 0, 0).unwrap();
                }
                owned_lists.push(list);
            }
            let refs: Vec<&MetalList> = owned_lists.iter().collect();
            let lists = Lists::Owned(&refs);
            let mut obs_count = 0usize;
            let mut prep_ms = 0.0;
            let mut validate_ms = 0.0;
            let mut apply_ms = 0.0;
            for _ in 0..20 {
                let t0 = std::time::Instant::now();
                let snap = snapshot(t);
                let raw: Vec<_> = refs.iter().map(|l| capture(l, &snap)).collect();
                let packet = build_prepared(snap, raw, Vec::new(), t0);
                prep_ms += t0.elapsed().as_secs_f64() * 1e3;
                obs_count = packet.observations.ranges.len();

                let t1 = std::time::Instant::now();
                let mut scratch = Vec::new();
                assert!(
                    packet
                        .observations
                        .validate(
                            &packet.snapshot.memory,
                            packet.snapshot.memory_epoch,
                            packet.snapshot.resource_epoch,
                            &mut scratch,
                            false,
                        )
                        .0
                );
                validate_ms += t1.elapsed().as_secs_f64() * 1e3;

                let t2 = std::time::Instant::now();
                assert!(apply_mode(t, &lists, Some(packet), RecordMode::On));
                apply_ms += t2.elapsed().as_secs_f64() * 1e3;
            }
            // Partial staleness rescue: mutating 1 list's buffer leaves the remaining 7 lists off-lock.
            let snap = snapshot(t);
            let raw: Vec<_> = refs.iter().map(|l| capture(l, &snap)).collect();
            let mut packet = build_prepared(snap, raw, Vec::new(), std::time::Instant::now());
            let first_buf_addr = addr + (7 * 8) as u64 * 256;
            if let Some(id) = packet
                .observations
                .ranges
                .iter()
                .position(|r| r.address == first_buf_addr)
            {
                let off = packet.observations.ranges[id].offset.unwrap();
                packet.observations.bytes[off] ^= 0xff;
                assert!(apply_mode(t, &lists, Some(packet), RecordMode::On));
            }
        eprintln!(
            "PROFILE_BAKE_PREP (20 subs x 1000 draws): unique_obs={obs_count} prep={prep_ms:.3}ms unchanged_only={validate_ms:.3}ms total_apply={apply_ms:.3}ms"
        );
        t.host.drop_heap(heap_start);
    }

    #[test]
    fn offlock_bake_populates_and_skips_held_scanned() {
        let Some(mut t) = test_title() else { return };
        let t = &mut t;
        let mut mem = vec![0u8; 8192];
        let addr = mem.as_mut_ptr() as u64;
        let pool = PoolInfo {
            id: 91_099,
            base: addr as usize,
            len: mem.len(),
            memory_entry: None,
        };
        t.host.memory().pool_created(&pool);
        t.host.memory().mapped(addr as usize, mem.len(), &pool, 0);

        const SLOTS: usize = 160;
        let mut records = vec![[0u32; 8]; SLOTS];
        let heap_start = records.as_mut_ptr() as u64;
        let heap = t.host.heap(HeapKind::Resource, heap_start, SLOTS).unwrap();
        let tex_a: usize = 0x5e00_9981;
        let tex_b: usize = 0x5e00_9982;
        crate::descriptor::record(heap_start, View::Constant(addr, 256));
        crate::descriptor::record(heap_start + 32, View::Shader(tex_a, None));
        crate::descriptor::record(heap_start + 64, View::Shader(tex_b, None));
        crate::descriptor::record(heap_start + 96, View::Constant(addr + 256, 64));
        mem[..4].copy_from_slice(&1u32.to_le_bytes());
        mem[4..8].copy_from_slice(&3u32.to_le_bytes());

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
        let binding = Rc::new(Binding {
            name: "held_bake_test".into(),
            heap: true,
            table_entries: vec![(0, 140)],
            ..Default::default()
        });

        let mut held_list = MetalList::default();
        held_list.list.set_heaps(Some(&heap), None);
        held_list.list.set_graphics_pipeline(&dummy_pso, Topology::Triangles);
        held_list.list.set_graphics_binding(Some(binding.clone()));
        held_list.list.set_graphics_root_table(0, &heap, 0);
        held_list.list.draw_instanced(3, 1, 0, 0).unwrap();
        held_list.list.may_bake = true;

        // Keep the segment held behind an unsatisfied memory value wait at `addr + 4096` (= 0).
        let wait = crate::native::title::Wait {
            address: addr + 4096,
            bytes: 4,
            comparison: 3, // Equal to 1
            reference: 1,
            mask: u64::MAX,
        };
        let _ = t.ensure_queue(1);
        t.submit_synced(1, vec![(held_list.list.snapshot(), vec![wait])]);
        assert_eq!(t.held.segments().count(), 1);
        let seg_key = Rc::as_ptr(t.held.segments().next().unwrap()) as usize;
        assert!(!t.held_scanned.contains_key(&seg_key));

        let empty_submit = MetalList::default();
        let lists = Lists::Owned(&[&empty_submit]);
        let mut snap = snapshot(t);
        assert_eq!(snap.held_fresh.len(), 1);
        let hw = snap.held_fresh.pop().unwrap();
        let (ph, ph_obs) = capture_held(hw, &snap);
        let snap2 = snapshot(t);
        let packet = build_prepared(
            snap2,
            vec![capture(&empty_submit, &snap)],
            vec![(ph, ph_obs)],
            std::time::Instant::now(),
        );

        let _ = frame_time::enabled();
        assert!(apply_mode(t, &lists, Some(packet), RecordMode::On));
        assert!(t.held_scanned.contains_key(&seg_key));
        // `table_entries` = 0..140 splits across 64-entry chunks (0..64, 64..128, 128..140).
        let entry = &t.held_scanned[&seg_key];
        assert!(entry.6.records.len() >= 3);
        assert!(entry.6.records.iter().all(|(_, at, end, _)| end - at <= 64));
        assert!(entry.2.iter().any(|(_, idx, ..)| idx.contains(&1)));
        assert!(t.ensure_memo.get_mut(heap_start, 3).is_some());

        // Mutate descriptor slot 2 before apply to ensure stale observations reject the off-lock
        // held result cleanly instead of trusting stale indices.
        mem[8..12].copy_from_slice(&2u32.to_le_bytes());
        t.sync_serial += HELD_ONCE_KEEP + 1;
        let mut snap_mut = snapshot(t);
        assert_eq!(snap_mut.held_fresh.len(), 1);
        let hw2 = snap_mut.held_fresh.pop().unwrap();
        let (ph2, ph2_obs) = capture_held(hw2, &snap_mut);
        let mut packet2 = build_prepared(
            snapshot(t),
            vec![capture(&empty_submit, &snap_mut)],
            vec![(ph2, ph2_obs)],
            std::time::Instant::now(),
        );
        // Simulate a concurrent write between `prepare` and `apply_mode`.
        crate::descriptor::record(heap_start + 64, View::Shader(0x5e00_9983, None));
        if let Some(id) = packet2.held_fresh.first().and_then(|h| h.obs_ids.first().copied()) {
            let off = packet2.observations.ranges[id].offset.unwrap();
            packet2.observations.bytes[off] ^= 0xff;
        }
        assert!(apply_mode(t, &lists, Some(packet2), RecordMode::On));
        assert_eq!(t.held_scanned[&seg_key].1, t.sync_serial);

        // Release held queue cleanly before teardown.
        mem[4096..4100].copy_from_slice(&1u32.to_le_bytes());
        t.pump();
        t.host.drop_heap(heap_start);
        drop(mem);
    }
}
