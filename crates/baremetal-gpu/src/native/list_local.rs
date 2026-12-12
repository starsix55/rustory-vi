//! List-local descriptor binds, resets, and cached pipeline lookups on macOS (#127).
//!
//! `Title` and `NativeList` hold non-atomic `Rc`s (`NativeHeap`, `ComputePso`, `RenderPipeline`,
//! `Binding`, `Texture`). To record `SetDescriptorHeaps`, `Set*RootDescriptorTable`, `Reset`, and
//! warm-cache draws/dispatches under a list's own mutex without taking `TITLE`:
//! - Published heaps and pipelines wrap their `Rc`s in `Arc<TitleOwned<T>>`: worker threads only
//!   clone/drop the outer `Arc`, and if the last `Arc` drops outside `TITLE`, `Drop` moves the
//!   inner `Rc` by value onto `RETIRED` without touching its refcount.
//! - `Reset` moves the old `TitleList` onto `RETIRED` by value (`std::mem::take`).
//! - Every `TITLE` acquisition drains `RETIRED`, and `with_list` / `submit` materialize pending
//!   list-local binds and commands under `TITLE` before `segments` snapshots the list.

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use baremetal_backend::resources::{
    DrawCall, DrawState, Format, GraphicsBackend, ResourceBackend, Topology,
};
use baremetal_metal::metal::Metal;

use super::pipeline_trace::{self, Skip, Work};
use super::glue::{self, MetalList, MetalTitle};
use super::list::{
    Binding, Cmd, ComputePso, NativeHeap, Root, Targets, skip_direct_dispatch, skip_direct_draw,
};
use super::recorded_root::{Input as RootInput, Layout as RootLayout, RecordedArgs};
use super::title::{why, MeshRefusal, Pipe, TargetFormats, Title};
use super::{FxMap, FxSet};
use crate::descriptor::RtvRecord;
use crate::object::This;

type MetalRenderPipeline = <Metal as GraphicsBackend>::RenderPipeline;
type MetalTexture = <Metal as ResourceBackend>::Texture;

/// `BAREMETAL_LIST_BINDS_LOCAL`: on unless `0` (also off when `BAREMETAL_LIST_LOCAL=0`).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BAREMETAL_LIST_LOCAL").as_deref() != Ok("0")
            && std::env::var("BAREMETAL_LIST_BINDS_LOCAL").as_deref() != Ok("0")
    })
}

/// Holds `Rc`-bearing objects moved off worker threads until the next `TITLE` holder drops them.
#[allow(dead_code)]
enum Retired {
    List(Box<MetalList>),
    Heap(Rc<NativeHeap<Metal>>),
    Compute(Rc<ComputePso<Metal>>),
    Render(Rc<MetalRenderPipeline>),
    Binding(Rc<Binding>),
    Root(Root<Metal>),
    Texture(Rc<MetalTexture>),
    Targets(Targets<Metal>),
}

// SAFETY: `Retired` values are moved by value into `RETIRED` without cloning, dropping, or
// dereferencing their inner `Rc` or Objective-C objects, and are dropped exclusively while `TITLE`
// is held (`drain_retired`).
unsafe impl Send for Retired {}

static RETIRED: Mutex<Vec<Retired>> = Mutex::new(Vec::new());
static RETIRED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn retire(item: Retired) {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(item);
    RETIRED_ANY.store(true, std::sync::atomic::Ordering::Release);
}

fn retire_heap(rc: Rc<NativeHeap<Metal>>) {
    retire(Retired::Heap(rc));
}
fn retire_compute(rc: Rc<ComputePso<Metal>>) {
    retire(Retired::Compute(rc));
}
fn retire_render(rc: Rc<MetalRenderPipeline>) {
    retire(Retired::Render(rc));
}
fn retire_binding(rc: Rc<Binding>) {
    retire(Retired::Binding(rc));
}

pub(super) fn retire_list(list: MetalList) {
    retire(Retired::List(Box::new(list)));
}

pub(super) fn retire_root(root: Root<Metal>) {
    retire(Retired::Root(root));
}

fn retire_texture(rc: Rc<MetalTexture>) {
    retire(Retired::Texture(rc));
}

pub(super) fn retire_targets(targets: Targets<Metal>) {
    if !targets.color.is_empty() || targets.depth.is_some() {
        retire(Retired::Targets(targets));
    }
}

/// Drops all retired `Rc`-bearing objects. Caller MUST hold `TITLE`.
pub(super) fn drain_retired() {
    if !RETIRED_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    loop {
        let batch = {
            let mut q = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                RETIRED_ANY.store(false, std::sync::atomic::Ordering::Release);
                break;
            }
            std::mem::take(&mut *q)
        };
        drop(batch);
    }
}

/// Wraps a `Title`-owned `Rc<T>` behind an atomic `Arc` so worker threads can retain and drop
/// references without touching `Rc`'s non-atomic count outside `TITLE`.
pub(crate) struct TitleOwned<T, Metadata = ()> {
    metadata: Metadata,
    inner: Option<Rc<T>>,
    retire: fn(Rc<T>),
}

// SAFETY: `inner` is private and only accessed through `new`/`get`, which by convention on the
// native host are called only while holding `TITLE` (`PUBLISHED_*` never stores standalone test or
// `offline` `Title` instances). Outside `TITLE`, worker threads only clone/drop `Arc<TitleOwned<T>>`;
// `Drop` moves `Rc<T>` by value to `RETIRED` without touching `Rc`'s refcount or `T`.
unsafe impl<T, Metadata: Send> Send for TitleOwned<T, Metadata> {}
// SAFETY: Shared references `&TitleOwned<T>` only expose `inner` when the caller follows the
// `TITLE`-held convention above, serialising all `Rc` accesses onto the `TITLE` holder.
unsafe impl<T, Metadata: Sync> Sync for TitleOwned<T, Metadata> {}

impl<T, Metadata> TitleOwned<T, Metadata> {
    fn new<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        _locked: &Title<P>,
        rc: Rc<T>,
        retire: fn(Rc<T>),
        metadata: Metadata,
    ) -> Arc<Self> {
        Arc::new(Self { inner: Some(rc), retire, metadata })
    }

    fn get<P: baremetal_backend::resources::PresentBackend + super::host::DescriptorBackend>(
        &self,
        _locked: &Title<P>,
    ) -> &Rc<T> {
        self.inner.as_ref().expect("live until Drop")
    }
}

impl<T, Metadata> Drop for TitleOwned<T, Metadata> {
    fn drop(&mut self) {
        if let Some(rc) = self.inner.take() {
            (self.retire)(rc);
        }
    }
}

struct BindingMeta {
    layout: Option<RootLayout>,
    bake_source: bool,
}

type HeapHandle<B> = Arc<TitleOwned<NativeHeap<B>, u64>>;
type ComputeHandle<B> = Arc<TitleOwned<ComputePso<B>, Option<RootLayout>>>;
type BindingHandle = Arc<TitleOwned<Binding, BindingMeta>>;

struct PublishedHeap {
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: HeapHandle<Metal>,
}

static PUBLISHED_HEAPS: RwLock<Vec<PublishedHeap>> = RwLock::new(Vec::new());

pub(super) fn publish_heap(
    t: &MetalTitle,
    start: u64,
    end: u64,
    step: u64,
    sampler: bool,
    heap: &Rc<NativeHeap<Metal>>,
) {
    let mut heaps = PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.start != start);
    heaps.push(PublishedHeap {
        start,
        end,
        step,
        sampler,
        heap: TitleOwned::new(
            t,
            heap.clone(),
            retire_heap,
            super::recorded_root::table_step(heap.kind),
        ),
    });
}

pub(super) fn ensure_published_heap(t: &MetalTitle, heap: &Rc<NativeHeap<Metal>>) {
    let exists = PUBLISHED_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|h| h.start == heap.start);
    if !exists {
        let sampler = heap.kind == baremetal_backend::resources::HeapKind::Sampler;
        let step = if sampler { 16 } else { 32 };
        publish_heap(t, heap.start, heap.start + step * heap.count as u64, step, sampler, heap);
    }
}

pub(super) fn forget_heap(start: u64) {
    PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner()).retain(|h| h.start != start);
}

type PublishedHeapLookup = (HeapHandle<Metal>, usize, bool);

fn find_published_heap(handle: u64) -> Option<PublishedHeapLookup> {
    let heaps = PUBLISHED_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps.iter().find_map(|h| {
        if (h.start..h.end).contains(&handle) {
            let index = ((handle - h.start) / h.step) as usize;
            Some((h.heap.clone(), index, h.sampler))
        } else {
            None
        }
    })
}

const MAX_COLOR_TARGETS: usize = 8;
const MAX_VERTEX_SLOTS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactTargets {
    len: u8,
    color: [Option<Format>; MAX_COLOR_TARGETS],
    depth: Option<Format>,
}

impl CompactTargets {
    fn from_formats(f: &TargetFormats) -> Option<Self> {
        if f.color.len() > MAX_COLOR_TARGETS {
            return None;
        }
        let mut color = [None; MAX_COLOR_TARGETS];
        for (i, &c) in f.color.iter().enumerate() {
            color[i] = Some(c);
        }
        Some(Self { len: f.color.len() as u8, color, depth: f.depth })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CompactStrides {
    len: u8,
    slots: [u32; MAX_VERTEX_SLOTS],
}

impl CompactStrides {
    fn from_slice(s: &[u32]) -> Option<Self> {
        if s.len() > MAX_VERTEX_SLOTS {
            return None;
        }
        let mut slots = [0u32; MAX_VERTEX_SLOTS];
        slots[..s.len()].copy_from_slice(s);
        Some(Self { len: s.len() as u8, slots })
    }
}

#[derive(Clone)]
enum PublishedPipe {
    Compute {
        pso: ComputeHandle<Metal>,
        threads: [usize; 3],
        ambient: Option<super::ambient::Role>,
    },
    Render {
        pso: Arc<TitleOwned<MetalRenderPipeline>>,
        binding: Option<BindingHandle>,
        is_mesh: bool,
        mesh_split: bool,
        rect_strip: bool,
        ambient: Option<super::ambient::Role>,
    },
    Guess,
    MeshRefused(MeshRefusal),
    Skipped,
    Refused(&'static str),
    PutOff { reason: &'static str, frame: u64 },
}

#[derive(Default)]
struct PublishedPipes {
    pipes: FxMap<usize, PublishedPipe>,
    console_pipes: FxMap<(usize, CompactTargets), PublishedPipe>,
    rect_pipes: FxMap<(usize, CompactTargets, bool), PublishedPipe>,
    guessed_pipes: FxMap<(usize, CompactTargets, CompactStrides, bool, bool), PublishedPipe>,
    thread_pipes: FxMap<usize, PublishedPipe>,
}

static PUBLISHED_PIPES: RwLock<Option<PublishedPipes>> = RwLock::new(None);

fn convert_pipe(t: &MetalTitle, p: &Pipe<Metal>, ambient: Option<super::ambient::Role>) -> Option<PublishedPipe> {
    convert_pipe_at(t, p, ambient, crate::frame::current())
}

fn convert_pipe_at(
    t: &MetalTitle,
    p: &Pipe<Metal>,
    ambient: Option<super::ambient::Role>,
    frame: u64,
) -> Option<PublishedPipe> {
    Some(match p {
        Pipe::Compute(pso) => PublishedPipe::Compute {
            threads: pso.threads,
            pso: TitleOwned::new(
                t,
                pso.clone(),
                retire_compute,
                pso.binding.as_ref().and_then(RootLayout::publish),
            ),
            ambient,
        },
        Pipe::Render(pso, binding) => {
            let rect_strip = binding.as_ref().is_some_and(|b| b.rect_strip);
            PublishedPipe::Render {
                is_mesh: pso.mesh_threads().is_some(),
                mesh_split: pso.mesh_passes() > 1,
                pso: TitleOwned::new(t, pso.clone(), retire_render, ()),
                binding: binding.as_ref().map(|b| {
                    TitleOwned::new(
                        t,
                        b.clone(),
                        retire_binding,
                        BindingMeta {
                            layout: RootLayout::publish(b),
                            bake_source: super::textures::bake::is_heap_draw(b),
                        },
                    )
                }),
                rect_strip,
                ambient,
            }
        }
        Pipe::Guess(_) => PublishedPipe::Guess,
        Pipe::MeshRefused(r) => PublishedPipe::MeshRefused(*r),
        Pipe::Skipped => PublishedPipe::Skipped,
        Pipe::Refused(w) if !why::is_put_off(w) => PublishedPipe::Refused(w),
        Pipe::Refused(w) => {
            if frame >= 300 {
                PublishedPipe::PutOff { reason: w, frame }
            } else {
                return None;
            }
        }
    })
}

pub(super) fn reset_all() {
    PUBLISHED_HEAPS.write().unwrap_or_else(|e| e.into_inner()).clear();
    *PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner()) = None;
    *PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner()) = None;
    HAS_PUBLISHED_TARGETS.store(false, Ordering::Release);
}

pub(super) fn forget_pipeline(key: usize) {
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    let Some(p) = guard.as_mut() else { return };
    p.pipes.remove(&key);
    p.thread_pipes.remove(&key);
    p.console_pipes.retain(|k, _| k.0 != key);
    p.rect_pipes.retain(|k, _| k.0 != key);
    p.guessed_pipes.retain(|k, _| k.0 != key);
}

pub(super) fn publish_direct_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let ambient = crate::pipeline::ambient_role(key as This);
    let Some(entry) = convert_pipe(t, made, ambient) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).pipes.insert(key, entry);
}

#[cfg(test)]
pub(super) fn publish_test_direct_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let Some(entry) = convert_pipe(t, made, None) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).pipes.insert(key, entry);
}

pub(super) fn publish_console_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    made: &Pipe<Metal>,
) {
    let ambient = crate::pipeline::ambient_role(key as This);
    let (Some(ct), Some(entry)) = (CompactTargets::from_formats(targets), convert_pipe(t, made, ambient)) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).console_pipes.insert((key, ct), entry);
}

pub(super) fn publish_rect_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    one: bool,
    made: &Pipe<Metal>,
) {
    let ambient = crate::pipeline::ambient_role(key as This);
    let (Some(ct), Some(entry)) = (CompactTargets::from_formats(targets), convert_pipe(t, made, ambient)) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).rect_pipes.insert((key, ct, one), entry);
}

pub(super) fn publish_guessed_pipe(
    t: &MetalTitle,
    key: usize,
    targets: &TargetFormats,
    strides: &[u32],
    rect: bool,
    one: bool,
    made: &Pipe<Metal>,
) {
    let ambient = crate::pipeline::ambient_role(key as This);
    let (Some(ct), Some(cs), Some(entry)) = (
        CompactTargets::from_formats(targets),
        CompactStrides::from_slice(strides),
        convert_pipe(t, made, ambient),
    ) else {
        return;
    };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).guessed_pipes.insert((key, ct, cs, rect, one), entry);
}

pub(super) fn publish_thread_pipe(t: &MetalTitle, key: usize, made: &Pipe<Metal>) {
    let ambient = crate::pipeline::ambient_role(key as This);
    let Some(entry) = convert_pipe(t, made, ambient) else { return };
    let mut guard = PUBLISHED_PIPES.write().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(Default::default).thread_pipes.insert(key, entry);
}

fn resolve_put_off(pipe: PublishedPipe) -> Option<PublishedPipe> {
    resolve_put_off_at(pipe, crate::frame::current())
}

fn resolve_put_off_at(pipe: PublishedPipe, frame: u64) -> Option<PublishedPipe> {
    match pipe {
        PublishedPipe::PutOff { reason, frame: put_off_frame } => {
            (frame == put_off_frame).then_some(PublishedPipe::Refused(reason))
        }
        other => Some(other),
    }
}

fn lookup_compute(key: usize, thread_counted: bool) -> Option<PublishedPipe> {
    let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
    let p = guard.as_ref()?;
    let hit = if thread_counted { p.thread_pipes.get(&key) } else { p.pipes.get(&key) }?;
    resolve_put_off(hit.clone())
}

fn lookup_graphics(
    key: usize,
    targets: &TargetFormats,
    strides: &[u32],
    rect: bool,
    one: bool,
) -> Option<(PublishedPipe, bool)> {
    let ct = CompactTargets::from_formats(targets)?;
    let guard = PUBLISHED_PIPES.read().unwrap_or_else(|e| e.into_inner());
    let p = guard.as_ref()?;
    let base = if rect {
        p.rect_pipes.get(&(key, ct, one))?
    } else {
        p.pipes.get(&key).or_else(|| p.console_pipes.get(&(key, ct)))?
    };
    match base {
        PublishedPipe::Guess => {
            let cs = CompactStrides::from_slice(strides)?;
            let resolved = p.guessed_pipes.get(&(key, ct, cs, rect, one))?;
            Some((resolve_put_off(resolved.clone())?, true))
        }
        other => Some((resolve_put_off(other.clone())?, false)),
    }
}

type TexHandle<B> = Arc<TitleOwned<<B as ResourceBackend>::Texture>>;

struct FastTargets<B: GraphicsBackend> {
    color: Vec<TexHandle<B>>,
    depth: Option<TexHandle<B>>,
}

impl<B: GraphicsBackend> Clone for FastTargets<B> {
    fn clone(&self) -> Self {
        Self { color: self.color.clone(), depth: self.depth.clone() }
    }
}

impl<B: GraphicsBackend> FastTargets<B> {
    fn is_empty(&self) -> bool {
        self.color.is_empty() && self.depth.is_none()
    }

    fn same(&self, other: &Self) -> bool {
        self.color.len() == other.color.len()
            && self.color.iter().zip(&other.color).all(|(a, b)| Arc::ptr_eq(a, b))
            && match (&self.depth, &other.depth) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl FastTargets<Metal> {
    fn from_targets(t: &MetalTitle, targets: Targets<Metal>) -> Self {
        Self {
            color: targets
                .color
                .into_iter()
                .map(|tex| TitleOwned::new(t, tex, retire_texture, ()))
                .collect(),
            depth: targets.depth.map(|tex| TitleOwned::new(t, tex, retire_texture, ())),
        }
    }

    fn to_targets(&self, t: &MetalTitle) -> Targets<Metal> {
        Targets {
            color: self.color.iter().map(|h| h.get(t).clone()).collect(),
            depth: self.depth.as_ref().map(|h| h.get(t).clone()),
        }
    }

    fn matches_targets(&self, t: &MetalTitle, cur: &Targets<Metal>) -> bool {
        self.color.len() == cur.color.len()
            && self.color.iter().zip(&cur.color).all(|(a, b)| Rc::ptr_eq(a.get(t), b))
            && match (&self.depth, &cur.depth) {
                (Some(a), Some(b)) => Rc::ptr_eq(a.get(t), b),
                (None, None) => true,
                _ => false,
            }
    }
}

type RtvTargetKey = (usize, u32, [u32; 6], bool);
type DsvTargetKey = (usize, u32, [u32; 6], bool);

#[derive(Default)]
struct PublishedTargets {
    keys: FxSet<usize>,
    rtvs: FxMap<RtvTargetKey, (TexHandle<Metal>, Format)>,
    dsvs: FxMap<DsvTargetKey, (TexHandle<Metal>, Option<Format>)>,
}

static PUBLISHED_TARGETS: RwLock<Option<PublishedTargets>> = RwLock::new(None);
static HAS_PUBLISHED_TARGETS: AtomicBool = AtomicBool::new(false);

fn rtv_cache_key(record: RtvRecord, extended: bool) -> RtvTargetKey {
    let (resource, described, desc) = record.cache_key();
    (resource, described, desc, extended)
}

fn dsv_cache_key(record: RtvRecord, subresources: bool) -> DsvTargetKey {
    let (resource, described, desc) = record.cache_key();
    if subresources {
        (resource, described, desc, true)
    } else {
        (resource, 0, [0; 6], false)
    }
}

pub(super) fn forget_texture(key: usize) {
    if !HAS_PUBLISHED_TARGETS.load(Ordering::Acquire) {
        return;
    }
    {
        let guard = PUBLISHED_TARGETS.read().unwrap_or_else(|e| e.into_inner());
        if !guard.as_ref().is_some_and(|p| p.keys.contains(&key)) {
            return;
        }
    }
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let Some(p) = guard.as_mut() else { return };
    if !p.keys.remove(&key) {
        return;
    }
    p.rtvs.retain(|k, _| k.0 != key);
    p.dsvs.retain(|k, _| k.0 != key);
}

fn lookup_rtv_target(record: RtvRecord, extended: bool) -> Option<(TexHandle<Metal>, Format)> {
    if !HAS_PUBLISHED_TARGETS.load(Ordering::Acquire) {
        return None;
    }
    let guard = PUBLISHED_TARGETS.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.rtvs.get(&rtv_cache_key(record, extended)).cloned()
}

fn lookup_dsv_target(
    record: RtvRecord,
    subresources: bool,
) -> Option<(TexHandle<Metal>, Option<Format>)> {
    if !HAS_PUBLISHED_TARGETS.load(Ordering::Acquire) {
        return None;
    }
    let guard = PUBLISHED_TARGETS.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.dsvs.get(&dsv_cache_key(record, subresources)).cloned()
}

pub(super) fn publish_rtv_target(
    t: &MetalTitle,
    record: RtvRecord,
    extended: bool,
    tex: &Rc<MetalTexture>,
    format: Format,
) {
    let key = rtv_cache_key(record, extended);
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let p = guard.get_or_insert_with(Default::default);
    if p.rtvs
        .get(&key)
        .is_some_and(|(h, f)| *f == format && Rc::ptr_eq(h.get(t), tex))
    {
        return;
    }
    p.keys.insert(key.0);
    p.rtvs.insert(key, (TitleOwned::new(t, tex.clone(), retire_texture, ()), format));
    HAS_PUBLISHED_TARGETS.store(true, Ordering::Release);
}

pub(super) fn publish_dsv_target(
    t: &MetalTitle,
    record: RtvRecord,
    subresources: bool,
    tex: &Rc<MetalTexture>,
    format: Option<Format>,
) {
    let key = dsv_cache_key(record, subresources);
    let mut guard = PUBLISHED_TARGETS.write().unwrap_or_else(|e| e.into_inner());
    let p = guard.get_or_insert_with(Default::default);
    if p.dsvs
        .get(&key)
        .is_some_and(|(h, f)| *f == format && Rc::ptr_eq(h.get(t), tex))
    {
        return;
    }
    p.keys.insert(key.0);
    p.dsvs.insert(key, (TitleOwned::new(t, tex.clone(), retire_texture, ()), format));
    HAS_PUBLISHED_TARGETS.store(true, Ordering::Release);
}

/// The compute pipeline, scalar roots and table slots an ambient pass after a dispatch reads.
type AmbientCompute<B> = (ComputeHandle<B>, Vec<Option<Root<B>>>, Vec<Option<(u32, usize)>>);

enum FastCmd<B: GraphicsBackend> {
    Dispatch {
        pso: ComputeHandle<B>,
        scalars: Vec<Option<Root<B>>>,
        tables: Vec<Option<(u32, usize)>>,
        heaps: (Option<u32>, Option<u32>),
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    Draw {
        pso: Arc<TitleOwned<B::RenderPipeline>>,
        binding: Option<BindingHandle>,
        topology: Topology,
        scalars: Vec<Option<Root<B>>>,
        tables: Vec<Option<(u32, usize)>>,
        heaps: (Option<u32>, Option<u32>),
        targets: u32,
        vertex: Vec<(usize, u64, u32)>,
        index: Option<(u64, u32, bool)>,
        state: DrawState,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        records: (u32, u32),
    },
    /// Ambient pass after the dispatch or draw recorded just before (`ambient::after`), decided
    /// at record time; the request is built under `TITLE` (it reads the pipeline's table slots).
    Ambient {
        role: super::ambient::Role,
        compute: Option<AmbientCompute<B>>,
        targets: u32,
    },
    ClearRtv {
        target: TexHandle<B>,
        color: [f32; 4],
        rects: Vec<crate::list::Rect>,
    },
    ClearDsv {
        target: TexHandle<B>,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
}

struct FastRecording<B: GraphicsBackend> {
    segment: usize,
    position: usize,
    cmd: FastCmd<B>,
    args: Option<Arc<RecordedArgs>>,
}

pub(crate) struct FastState<B: GraphicsBackend> {
    heaps: Vec<HeapHandle<B>>,
    bound_heaps: Option<(Option<u32>, Option<u32>)>,
    compute_tables: Vec<Option<(u32, usize)>>,
    graphics_tables: Vec<Option<(u32, usize)>>,
    target_sets: Vec<FastTargets<B>>,
    current_targets: u32,
    /// Pending commands in recording order.
    cmds: Vec<FastRecording<B>>,
    bake_draws: Vec<usize>,
    /// The recording was moved to the submit thread (`BAREMETAL_SUBMIT_THREAD`); until `Reset`,
    /// another submission of the list takes the synchronous path.
    pub(super) taken: bool,
}

impl<B: GraphicsBackend> Default for FastState<B> {
    fn default() -> Self {
        Self {
            heaps: Vec::new(),
            bound_heaps: None,
            compute_tables: Vec::new(),
            graphics_tables: Vec::new(),
            target_sets: Vec::new(),
            current_targets: u32::MAX,
            cmds: Vec::new(),
            bake_draws: Vec::new(),
            taken: false,
        }
    }
}

impl<B: GraphicsBackend> FastState<B> {
    pub(super) fn has_packet_commands(&self) -> bool {
        !self.cmds.is_empty()
    }

    pub(super) fn segment_has_cmds(&self, segment: usize) -> bool {
        self.cmds.iter().rev().take_while(|r| r.segment >= segment).any(|r| r.segment == segment)
    }

    fn intern_heap(&mut self, heap: HeapHandle<B>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Arc::ptr_eq(h, &heap)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        self.heaps.push(heap);
        idx
    }

    fn set_table(&mut self, compute: bool, slot: usize, val: Option<(u32, usize)>) {
        let tables = if compute { &mut self.compute_tables } else { &mut self.graphics_tables };
        if val.is_none() && slot >= tables.len() {
            return;
        }
        if tables.len() <= slot {
            tables.resize(slot + 1, None);
        }
        tables[slot] = val;
    }
}

type ResolvedHeaps = (Option<Rc<NativeHeap<Metal>>>, Option<Rc<NativeHeap<Metal>>>);

impl FastState<Metal> {
    fn record(&mut self, (segment, position, cmd): (usize, usize, FastCmd<Metal>)) {
        let args = match &cmd {
            FastCmd::Dispatch { pso, scalars, tables, threads, .. } => {
                (pso.metadata.as_ref(), scalars.as_slice(), tables.as_slice(), *threads, None)
            }
            FastCmd::Draw { binding, scalars, tables, state, .. } => (
                binding.as_ref().and_then(|b| b.metadata.layout.as_ref()),
                scalars.as_slice(),
                tables.as_slice(),
                [u32::MAX; 3],
                state.quad_sample_mask,
            ),
            FastCmd::Ambient { .. } | FastCmd::ClearRtv { .. } | FastCmd::ClearDsv { .. } => {
                self.cmds.push(FastRecording { segment, position, cmd, args: None });
                return;
            }
        };
        let (layout, roots, tables, threads, mask) = args;
        let args = layout.and_then(|layout| {
            layout.capture(
                |slot| {
                    let slot = usize::from(slot);
                    if let Some((heap, at)) = tables.get(slot).copied().flatten() {
                        Some(RootInput::Table((at as u64 * self.heaps[heap as usize].metadata) as u32))
                    } else {
                        roots.get(slot)?.as_ref().map(RootInput::from_root)
                    }
                },
                threads,
                mask,
            )
        });
        if super::textures::bake::record_sources()
            && matches!(&cmd, FastCmd::Draw { binding: Some(b), heaps: (Some(_), _), .. } if b.metadata.bake_source)
        {
            self.bake_draws.push(self.cmds.len());
        }
        self.cmds.push(FastRecording { segment, position, cmd, args });
    }

    fn intern_heap_rc(&mut self, t: &MetalTitle, rc: Rc<NativeHeap<Metal>>) -> u32 {
        if let Some(pos) = self.heaps.iter().position(|h| Rc::ptr_eq(h.get(t), &rc)) {
            return pos as u32;
        }
        let idx = self.heaps.len() as u32;
        let step = super::recorded_root::table_step(rc.kind);
        self.heaps.push(TitleOwned::new(t, rc, retire_heap, step));
        idx
    }

    fn resolve_roots(
        heaps: &[HeapHandle<Metal>],
        t: &MetalTitle,
        mut scalars: Vec<Option<Root<Metal>>>,
        tables: Vec<Option<(u32, usize)>>,
    ) -> Vec<Option<Root<Metal>>> {
        if scalars.len() < tables.len() {
            scalars.resize_with(tables.len(), || None);
        }
        for (slot, entry) in tables.into_iter().enumerate() {
            if let Some((h_slot, idx)) = entry {
                let heap = heaps[h_slot as usize].get(t).clone();
                scalars[slot] = Some(Root::Table(heap, idx));
            }
        }
        scalars
    }

    fn resolve_roots_ref(
        heaps: &[HeapHandle<Metal>],
        t: &MetalTitle,
        scalars: &[Option<Root<Metal>>],
        tables: &[Option<(u32, usize)>],
    ) -> Vec<Option<Root<Metal>>> {
        let len = scalars.len().max(tables.len());
        let mut out = Vec::with_capacity(len);
        for slot in 0..len {
            if let Some(Some((h_slot, idx))) = tables.get(slot) {
                let heap = heaps[*h_slot as usize].get(t).clone();
                out.push(Some(Root::Table(heap, *idx)));
            } else {
                out.push(scalars.get(slot).cloned().flatten());
            }
        }
        out
    }

    fn resolve_heaps(
        heaps: &[HeapHandle<Metal>],
        t: &MetalTitle,
        pair: (Option<u32>, Option<u32>),
    ) -> ResolvedHeaps {
        (
            pair.0.map(|s| heaps[s as usize].get(t).clone()),
            pair.1.map(|s| heaps[s as usize].get(t).clone()),
        )
    }

    pub(super) fn has_cmd_at(&self, seg: usize, pos: usize) -> bool {
        self.cmds.last().is_some_and(|r| r.segment == seg && r.position == pos)
    }
}

fn resolve_target_set(target_sets: &[FastTargets<Metal>], targets: u32, t: &MetalTitle) -> Targets<Metal> {
    if targets == u32::MAX {
        Targets { color: Vec::new(), depth: None }
    } else {
        target_sets[targets as usize].to_targets(t)
    }
}

fn clear_rtv_cmd(
    target: &TexHandle<Metal>,
    color: [f32; 4],
    rects: &[crate::list::Rect],
    t: &MetalTitle,
) -> Cmd<Metal> {
    Cmd::Clear {
        color: Some((target.get(t).clone(), color.map(f64::from))),
        depth: None,
        rects: (!rects.is_empty()).then(|| Rc::from(rects)),
    }
}

fn clear_dsv_cmd(
    target: &TexHandle<Metal>,
    depth: Option<f32>,
    stencil: Option<u8>,
    t: &MetalTitle,
) -> Option<Cmd<Metal>> {
    (depth.is_some() || stencil.is_some()).then(|| Cmd::Clear {
        color: None,
        depth: Some((target.get(t).clone(), depth, stencil)),
        rects: None,
    })
}

impl FastCmd<Metal> {
    fn to_cmd(
        &self,
        fast: &FastState<Metal>,
        t: &MetalTitle,
        recorded: Option<Arc<RecordedArgs>>,
    ) -> Option<Cmd<Metal>> {
        Some(match self {
            FastCmd::Dispatch {
                pso,
                scalars,
                tables,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: pso.get(t).clone(),
                recorded,
                root: FastState::resolve_roots_ref(&fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                groups: *groups,
                threads: *threads,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            FastCmd::Draw {
                pso,
                binding,
                topology,
                scalars,
                tables,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            } => Cmd::Draw {
                pso: pso.get(t).clone(),
                binding: binding.as_ref().map(|b| b.get(t).clone()),
                topology: *topology,
                recorded,
                root: FastState::resolve_roots_ref(&fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&fast.heaps, t, *heaps),
                targets: resolve_target_set(&fast.target_sets, *targets, t),
                vertex: vertex.clone(),
                index: *index,
                state: *state,
                call: *call,
                indirect: *indirect,
                count: *count,
                records: *records,
            },
            FastCmd::Ambient { role, compute, targets } => {
                return ambient_cmd(fast, t, *role, compute.as_ref(), *targets);
            }
            FastCmd::ClearRtv { target, color, rects } => {
                clear_rtv_cmd(target, *color, rects, t)
            }
            FastCmd::ClearDsv { target, depth, stencil } => {
                return clear_dsv_cmd(target, *depth, *stencil, t);
            }
        })
    }
}

/// The `Cmd::Ambient` `ambient::after` would have appended after the recorded dispatch or draw.
fn ambient_cmd(
    fast: &FastState<Metal>,
    t: &MetalTitle,
    role: super::ambient::Role,
    compute: Option<&AmbientCompute<Metal>>,
    targets: u32,
) -> Option<Cmd<Metal>> {
    let pso = compute.map(|c| c.0.get(t).clone());
    let request = super::ambient::request(role, pso.as_deref())?;
    if request.stage.is_sky() {
        let sky = fast.target_sets.get(targets as usize)?.color.first()?.get(t).clone();
        return Some(Cmd::Ambient { request, root: Vec::new(), sky: Some(sky) });
    }
    let (_, scalars, tables) = compute?;
    let root = FastState::resolve_roots_ref(&fast.heaps, t, scalars, tables);
    Some(Cmd::Ambient { request, root, sky: None })
}

fn ambient_compute(
    l: &mut MetalList,
    pso: &ComputeHandle<Metal>,
    role: Option<super::ambient::Role>,
) {
    if !(super::ambient::on() || super::ambient::alpha_on()) {
        return;
    }
    let Some(role) = role else { return };
    let (seg, pos) = (l.done.len(), l.list.cmds_len());
    let compute = Some((pso.clone(), l.list.snapshot_compute_roots(), l.fast.compute_tables.clone()));
    l.fast.record((seg, pos, FastCmd::Ambient { role, compute, targets: u32::MAX }));
}

fn ambient_sky(l: &mut MetalList, role: Option<super::ambient::Role>) {
    if !super::ambient::on() {
        return;
    }
    let Some(role) = role else { return };
    let (seg, pos) = (l.done.len(), l.list.cmds_len());
    l.fast.record((seg, pos, FastCmd::Ambient { role, compute: None, targets: l.fast.current_targets }));
}

/// Builds submission segments directly from `l` under `TITLE` without mutating `l` or double-cloning.
pub(super) fn build_segments(
    t: &MetalTitle,
    l: &MetalList,
) -> Vec<(super::list::NativeList<Metal>, Vec<super::title::Wait>)> {
    let _build = baremetal_metal::frame_time::Timer::new(
        baremetal_metal::frame_time::Metric::HoldBuildSegments,
    );
    if l.fast.cmds.is_empty() {
        return l.segments(t);
    }
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for record in &l.fast.cmds {
        if let Some(cmd) = record.cmd.to_cmd(&l.fast, t, record.args.clone()) {
            by_seg[record.segment.min(done_len)].push((record.position, cmd));
        }
    }
    let current_ins = by_seg.pop().unwrap_or_default();
    let mut out = Vec::with_capacity(done_len + 1);
    for ((seg_list, waits), ins) in l.done.iter().zip(by_seg) {
        let mut snap = seg_list.snapshot();
        snap.merge_cmds(ins);
        out.push((snap, waits.clone()));
    }
    let mut cur_snap = l.list.snapshot();
    cur_snap.merge_cmds(current_ins);
    out.push((cur_snap, l.waits_slice().to_vec()));
    out
}

/// Scans `lists` and any held segments for heap-reading draws and dispatches without materialising or cloning
/// `NativeList` segments when `names_wanted()` is false (#230, #268).
pub(super) fn keep_heap_draw_sources_for_lists(t: &mut MetalTitle, lists: &glue::Lists) {
    if !super::textures::switch::on(super::textures::switch::BAKE_SOURCES) {
        return;
    }
    let _bake = super::textures::bake::lock_timer();
    let mut scan = super::textures::bake::HeapDrawScan::new(t.host.memory());
    scan_heap_draw_sources(t, lists, &mut scan);
    t.scan_held(&mut scan);
    t.finish_heap_draw_scan(scan);
}

/// Populates `scan` with the heap-draw and dispatch sources of `lists` under `TITLE`.
pub(super) fn scan_heap_draw_sources(
    t: &MetalTitle,
    lists: &glue::Lists,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
) {
    lists.each(|l| scan_heap_draw_sources_for_list(t, l, scan));
}

pub(super) fn scan_heap_draw_sources_for_list(
    t: &MetalTitle,
    l: &MetalList,
    scan: &mut super::textures::bake::HeapDrawScan<Metal>,
) {
    let mut root_scratch: Vec<Root<Metal>> = Vec::new();
    let mut slots: Vec<usize> = Vec::new();
    let recorded = super::textures::bake::record_sources();
    for (seg_list, _) in &l.done {
        scan.visit_native_list(t, seg_list);
    }
    scan.visit_native_list(t, &l.list);
    let mut visit_fast = |record: &FastRecording<Metal>| {
        let (b, scalars, tables, h_slot, indirect, dispatch) = match &record.cmd {
            FastCmd::Draw {
                binding: Some(b_arc),
                scalars,
                tables,
                heaps: (Some(h_slot), _),
                indirect,
                ..
            } => (&**b_arc.get(t), scalars, tables, h_slot, indirect, false),
            FastCmd::Dispatch { pso, scalars, tables, heaps: (Some(h_slot), _), indirect, .. } => {
                let Some(b) = &pso.get(t).binding else { return };
                (b, scalars, tables, h_slot, indirect, true)
            }
            _ => return,
        };
        if (!recorded || dispatch) && !super::textures::bake::is_heap_draw(b) {
            return;
        }
        let heap = l.fast.heaps[*h_slot as usize].get(t);
        root_scratch.clear();
        let len = scalars.len().max(tables.len());
        slots.clear();
        for slot in 0..len {
            if let Some(Some((th_slot, idx))) = tables.get(slot) {
                let th = l.fast.heaps[*th_slot as usize].get(t).clone();
                slots.push(slot);
                root_scratch.push(Root::Table(th, *idx));
            } else if let Some(Some(r)) = scalars.get(slot) {
                slots.push(slot);
                root_scratch.push(r.clone());
            }
        }
        let roots = slots.iter().copied().zip(root_scratch.iter());
        if dispatch {
            scan.visit_dispatch(t, b, heap, roots, *indirect);
        } else {
            scan.visit_draw(t, b, heap, roots, *indirect);
        }
    };
    if recorded {
        let dispatches = super::textures::switch::on(super::textures::switch::BAKE_DISPATCH_SOURCES);
        if dispatches {
            l.fast.cmds.iter().for_each(visit_fast);
        } else {
            l.fast.bake_draws.iter().for_each(|&i| visit_fast(&l.fast.cmds[i]));
        }
    } else {
        l.fast.cmds.iter().for_each(visit_fast);
    }
}

impl FastState<Metal> {
    pub(super) fn bake_draw_count(&self) -> usize {
        self.bake_draws.len()
    }

    pub(super) fn visit_bake_draws(
        &self,
        draws: &mut super::textures::bake::ReadScan,
        dispatches: &mut super::textures::bake::ReadScan,
        reads: &impl super::textures::bake::ReadViews,
    ) {
        use super::textures::bake::{HeapRead, ReadRoot};
        // These projections only borrow immutable fields. The list guard or submitter owns the
        // container; no `Rc` count, heap `Cell`, or backend object is accessed on this helper.
        let heap = |index: u32| {
            let heap = self.heaps[index as usize].inner.as_deref().unwrap();
            (heap.kind == baremetal_backend::resources::HeapKind::Resource).then(|| HeapRead::new(heap))
        };
        let dispatches_enabled =
            super::textures::switch::on(super::textures::switch::BAKE_DISPATCH_SOURCES);
        let mut draw_indices = self.bake_draws.iter().copied().peekable();
        for (index, record) in self.cmds.iter().enumerate() {
            let (scan, binding, scalars, tables, h) = match &record.cmd {
                FastCmd::Draw { binding: Some(binding), scalars, tables, heaps: (Some(h), _), .. }
                    if draw_indices.next_if_eq(&index).is_some() =>
                {
                    (&mut *draws, binding.inner.as_deref().unwrap(), scalars, tables, h)
                }
                FastCmd::Dispatch { pso, scalars, tables, heaps: (Some(h), _), .. }
                    if dispatches_enabled =>
                {
                    let Some(binding) = &pso.inner.as_deref().unwrap().binding else { continue };
                    (&mut *dispatches, binding, scalars, tables, h)
                }
                _ => continue,
            };
            let Some(h) = heap(*h) else { continue };
            let roots = (0..scalars.len().max(tables.len())).filter_map(|slot| {
                let root = match tables.get(slot).copied().flatten() {
                    Some((table, index)) => ReadRoot::Table(heap(table)?, index),
                    None => ReadRoot::of(scalars.get(slot)?.as_ref()?)?,
                };
                Some((slot, root))
            });
            scan.visit(reads, binding, h, roots, |_, _| {}, false, &mut |_, _, _| {});
        }
    }

    /// Visits every bound resource/sampler table span across fast-recorded dispatches and draws
    /// without touching `TITLE`, `Rc` refcounts, or backend objects.
    pub(super) fn visit_table_spans(
        &self,
        mut f: impl FnMut(&super::list::NativeHeap<Metal>, usize, usize, Option<&Binding>),
    ) {
        let heap = |slot: u32| self.heaps[slot as usize].inner.as_deref().unwrap();
        for record in &self.cmds {
            let (tables, binding) = match &record.cmd {
                FastCmd::Dispatch { pso, tables, .. } => {
                    (tables, pso.inner.as_deref().and_then(|p| p.binding.as_ref()))
                }
                FastCmd::Draw { binding, tables, .. } => {
                    (tables, binding.as_ref().and_then(|b| b.inner.as_deref()))
                }
                FastCmd::Ambient { .. } | FastCmd::ClearRtv { .. } | FastCmd::ClearDsv { .. } => {
                    continue
                }
            };
            for (slot, entry) in tables.iter().enumerate() {
                if let Some((th_slot, at)) = entry {
                    f(heap(*th_slot), slot, *at, binding);
                }
            }
        }
    }
}

fn collect_named_tables(
    t: &MetalTitle,
    lists: &glue::Lists,
) -> (Vec<std::rc::Rc<super::list::NativeHeap<Metal>>>, Vec<(usize, usize, usize)>) {
    let mut heaps = Vec::new();
    let mut tables = Vec::new();
    lists.each(|l| {
        for (seg_list, _) in &l.done {
            t.host.collect_list_tables(seg_list, &mut heaps, &mut tables);
        }
        t.host.collect_list_tables(&l.list, &mut heaps, &mut tables);
        for record in &l.fast.cmds {
            let (f_tables, binding) = match &record.cmd {
                FastCmd::Dispatch { pso, tables, .. } => (tables, pso.get(t).binding.as_ref()),
                FastCmd::Draw { binding, tables, .. } => {
                    (tables, binding.as_ref().map(|b| &**b.get(t)))
                }
                FastCmd::Ambient { .. } | FastCmd::ClearRtv { .. } | FastCmd::ClearDsv { .. } => {
                    continue
                }
            };
            for (slot, entry) in f_tables.iter().enumerate() {
                let Some((th_slot, at)) = entry else { continue };
                let h = l.fast.heaps[*th_slot as usize].get(t);
                t.host.push_table_range(h, slot, *at, binding, &mut heaps, &mut tables);
            }
        }
    });
    for seg in t.held.segments() {
        t.host.collect_list_tables(seg, &mut heaps, &mut tables);
    }
    (heaps, tables)
}

/// Scans `lists` and any held segments for resource-table texture names without materialising
/// or cloning `NativeList` segments.
pub(super) fn scan_named_for_lists(t: &MetalTitle, lists: &glue::Lists) -> FxSet<usize> {
    let (heaps, tables) = collect_named_tables(t, lists);
    t.host.resources_named_from(&heaps, tables)
}

pub(super) fn keep_named_for_lists(t: &mut MetalTitle, lists: &glue::Lists) -> FxSet<usize> {
    if !t.names_wanted() {
        return FxSet::default();
    }
    let (heaps, tables) = collect_named_tables(t, lists);
    t.keep_named_tables(&heaps, tables)
}

/// Moves current render targets out of `l.list.state` into `l.fast` under `TITLE`.
pub(super) fn sync_targets(t: &MetalTitle, l: &mut MetalList) {
    if !enabled() {
        return;
    }
    let cur = l.list.take_targets();
    if cur.color.is_empty() && cur.depth.is_none() {
        l.fast.current_targets = u32::MAX;
    } else if l.fast.target_sets.last().is_none_or(|prev| !prev.matches_targets(t, &cur)) {
        l.fast.target_sets.push(FastTargets::from_targets(t, cur));
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    } else {
        l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
    }
}

/// Materializes pending list-local binds and commands into `l.done` and `l.list` under `TITLE`.
pub(super) fn materialize(t: &MetalTitle, l: &mut MetalList) {
    if enabled() {
        if l.fast.current_targets == u32::MAX {
            let _ = l.list.take_targets();
        } else {
            let restored = l.fast.target_sets[l.fast.current_targets as usize].to_targets(t);
            l.list.set_render_targets(&restored.color, restored.depth.as_ref());
        }
    }
    if let Some(pair) = l.fast.bound_heaps {
        let (res, samp) = FastState::resolve_heaps(&l.fast.heaps, t, pair);
        l.list.set_heaps(res.as_ref(), samp.as_ref());
    }
    for (slot, entry) in l.fast.compute_tables.iter().enumerate() {
        if let Some((h_slot, idx)) = *entry {
            let heap = l.fast.heaps[h_slot as usize].get(t).clone();
            l.list.set_compute_root_table(slot, &heap, idx);
        }
    }
    for (slot, entry) in l.fast.graphics_tables.iter().enumerate() {
        if let Some((h_slot, idx)) = *entry {
            let heap = l.fast.heaps[h_slot as usize].clone();
            l.list.set_graphics_root_table(slot, heap.get(t), idx);
        }
    }
    if l.fast.cmds.is_empty() {
        return;
    }
    l.fast.bake_draws.clear();
    let pending = std::mem::take(&mut l.fast.cmds);
    let done_len = l.done.len();
    let mut by_seg: Vec<Vec<(usize, Cmd<Metal>)>> = (0..=done_len).map(|_| Vec::new()).collect();
    for FastRecording { segment, position, cmd, args } in pending {
        let cmd = match cmd {
            FastCmd::Dispatch {
                pso,
                scalars,
                tables,
                heaps,
                groups,
                threads,
                indirect,
                count,
                records,
            } => Cmd::Dispatch {
                pso: pso.get(t).clone(),
                recorded: args,
                root: FastState::resolve_roots(&l.fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&l.fast.heaps, t, heaps),
                groups,
                threads,
                indirect,
                count,
                records,
            },
            FastCmd::Draw {
                pso,
                binding,
                topology,
                scalars,
                tables,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            } => Cmd::Draw {
                pso: pso.get(t).clone(),
                binding: binding.map(|b| b.get(t).clone()),
                topology,
                recorded: args,
                root: FastState::resolve_roots(&l.fast.heaps, t, scalars, tables),
                heaps: FastState::resolve_heaps(&l.fast.heaps, t, heaps),
                targets: resolve_target_set(&l.fast.target_sets, targets, t),
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                records,
            },
            FastCmd::Ambient { role, compute, targets } => {
                let Some(cmd) = ambient_cmd(&l.fast, t, role, compute.as_ref(), targets) else { continue };
                cmd
            }
            FastCmd::ClearRtv { target, color, rects } => {
                clear_rtv_cmd(&target, color, &rects, t)
            }
            FastCmd::ClearDsv { target, depth, stencil } => {
                let Some(cmd) = clear_dsv_cmd(&target, depth, stencil, t) else { continue };
                cmd
            }
        };
        let target_seg = segment.min(done_len);
        by_seg[target_seg].push((position, cmd));
    }
    let current = by_seg.pop().unwrap_or_default();
    for ((seg_list, _), ins) in l.done.iter_mut().zip(by_seg) {
        seg_list.merge_cmds(ins);
    }
    l.list.merge_cmds(current);
}

/// Moves `Rc<NativeHeap>` binds out of `l.list.state` back into `l.fast` and snapshots render
/// targets before `TITLE` is released, keeping `l.list.state` 100% free of heap `Rc`s outside `TITLE`.
pub(super) fn dematerialize_state(t: &MetalTitle, l: &mut MetalList) {
    if !enabled() {
        return;
    }
    let (res, samp) = l.list.take_heaps();
    let r_slot = res.map(|rc| l.fast.intern_heap_rc(t, rc));
    let s_slot = samp.map(|rc| l.fast.intern_heap_rc(t, rc));
    l.fast.bound_heaps = Some((r_slot, s_slot));
    l.fast.compute_tables.clear();
    for (slot, rc, idx) in l.list.take_all_root_tables(true) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(true, slot, Some((h_slot, idx)));
    }
    l.fast.graphics_tables.clear();
    for (slot, rc, idx) in l.list.take_all_root_tables(false) {
        let h_slot = l.fast.intern_heap_rc(t, rc);
        l.fast.set_table(false, slot, Some((h_slot, idx)));
    }
    sync_targets(t, l);
}

pub(super) fn try_targets(
    this: This,
    color: &[u64],
    depth: u64,
    subresources: bool,
    drop_depth: bool,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    let extended = baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS);
    let views: Vec<_> = color.iter().map(|&h| crate::descriptor::rtv_record(h)).collect();
    let depth_view = crate::descriptor::dsv_record(depth);
    let mut color_hits = Vec::with_capacity(views.len());
    for slot in &views {
        let Some(r) = slot else { return false };
        let Some(hit) = lookup_rtv_target(*r, extended) else { return false };
        color_hits.push(hit);
    }
    let depth_hit = match depth_view {
        Some(r) => {
            let Some((tex, Some(fmt))) = lookup_dsv_target(r, subresources) else {
                return false;
            };
            Some((tex, fmt))
        }
        None => None,
    };
    let mut target_keys: Vec<usize> = views.iter().flatten().map(|r| r.resource as usize).collect();
    if let Some(d) = depth_view {
        target_keys.push(d.resource as usize);
    }
    let mut target_formats = TargetFormats {
        color: color_hits.iter().map(|(_, f)| *f).collect(),
        depth: depth_hit.as_ref().map(|(_, f)| *f),
    };
    if drop_depth {
        target_formats.depth = None;
    }
    let next_fast = FastTargets {
        color: color_hits.into_iter().map(|(h, _)| h).collect(),
        depth: depth_hit.filter(|_| !drop_depth).map(|(h, _)| h),
    };
    let _ = glue::with_plain_list_inner(this, |l| {
        retire_targets(l.list.take_targets());
        l.target_keys = target_keys;
        l.targets_ready = true;
        l.targets = target_formats;
        if next_fast.is_empty() {
            l.fast.current_targets = u32::MAX;
        } else {
            if l.fast.target_sets.last().is_none_or(|prev| !prev.same(&next_fast)) {
                l.fast.target_sets.push(next_fast);
            }
            l.fast.current_targets = (l.fast.target_sets.len() - 1) as u32;
        }
    });
    true
}

pub(super) fn try_clear_rtv(
    this: This,
    record: RtvRecord,
    color: [f32; 4],
    rects: &[crate::list::Rect],
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    let extended = baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS);
    let Some((target, _)) = lookup_rtv_target(record, extended) else {
        return false;
    };
    let _ = glue::with_plain_list_inner(this, |l| {
        glue::trace_bump(record.resource as usize, 1);
        let (seg, pos) = (l.done.len(), l.list.cmds_len());
        l.fast.record((
            seg,
            pos,
            FastCmd::ClearRtv { target, color, rects: rects.to_vec() },
        ));
    });
    true
}

pub(super) fn try_clear_dsv(
    this: This,
    record: RtvRecord,
    subresources: bool,
    depth: Option<f32>,
    stencil: Option<u8>,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    let Some((target, _)) = lookup_dsv_target(record, subresources) else {
        return false;
    };
    let _ = glue::with_plain_list_inner(this, |l| {
        glue::trace_bump(record.resource as usize, 1);
        let (seg, pos) = (l.done.len(), l.list.cmds_len());
        l.fast.record((seg, pos, FastCmd::ClearDsv { target, depth, stencil }));
    });
    true
}

pub(super) fn set_root_constants(l: &mut MetalList, compute: bool, slot: usize, offset: usize, words: &[u32]) {
    if let Some(old) = l.list.take_root_table(compute, slot) {
        retire_root(old);
    }
    l.fast.set_table(compute, slot, None);
    l.list.set_root_constants_at(compute, slot, offset, words);
}

pub(super) fn set_root_view(l: &mut MetalList, compute: bool, slot: usize, address: u64) {
    if let Some(old) = l.list.take_root_table(compute, slot) {
        retire_root(old);
    }
    l.fast.set_table(compute, slot, None);
    if compute {
        l.list.set_compute_root_view(slot, address);
    } else {
        l.list.set_graphics_root_view(slot, address);
    }
}

/// Attempts `Set*RootDescriptorTable` without `TITLE`. Returns `true` if handled (either bound or
/// ignored because no heap spans `handle`), `false` only when a newly created heap must be
/// realized for the first time under `TITLE`.
pub(super) fn try_root_table(this: This, compute: bool, slot: u32, handle: u64) -> bool {
    if !enabled() {
        return false;
    }
    if let Some((heap, index, _)) = find_published_heap(handle) {
        let _ = glue::with_plain_list_inner(this, |l| {
            if let Some(old) = l.list.take_root_table(compute, slot as usize) {
                retire_root(old);
            }
            let h_slot = l.fast.intern_heap(heap);
            l.fast.set_table(compute, slot as usize, Some((h_slot, index)));
        });
        return true;
    }
    !glue::heap_defined(handle)
}

/// Attempts `SetDescriptorHeaps` without `TITLE`. Returns `false` only if one of `heaps` is a newly
/// created heap not yet realized under `TITLE`.
pub(super) fn try_set_heaps(this: This, heaps: &[This]) -> bool {
    if !enabled() {
        return false;
    }
    let (mut views, mut samplers) = (None, None);
    for &h in heaps {
        let Some((start, sampler, _)) = crate::descriptor::span(h) else {
            continue;
        };
        let Some((published, _, is_sampler)) = find_published_heap(start) else {
            if glue::heap_defined(start) {
                return false;
            }
            continue;
        };
        if sampler || is_sampler {
            samplers = Some(published);
        } else {
            views = Some(published);
        }
    }
    let _ = glue::with_plain_list_inner(this, |l| {
        let (old_r, old_s) = l.list.take_heaps();
        if let Some(rc) = old_r {
            retire_heap(rc);
        }
        if let Some(rc) = old_s {
            retire_heap(rc);
        }
        let v_slot = views.map(|h| l.fast.intern_heap(h));
        let s_slot = samplers.map(|h| l.fast.intern_heap(h));
        l.fast.bound_heaps = Some((v_slot, s_slot));
    });
    true
}

pub(super) fn try_dispatch(this: This, x: u32, y: u32, z: u32) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = lookup_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            PublishedPipe::Compute { pso, ambient, .. } => {
                let groups = [x as usize, y as usize, z as usize];
                let skip = skip_direct_dispatch(groups);
                if !skip {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let scalars = l.list.snapshot_compute_roots();
                    let tables = l.fast.compute_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.record((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso: pso.clone(),
                            scalars,
                            tables,
                            heaps,
                            groups,
                            threads: [u32::MAX; 3],
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                if !skip || groups.contains(&0) {
                    ambient_compute(l, &pso, ambient);
                }
                true
            }
            PublishedPipe::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), 1);
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            _ => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_threads(this: This, threads: [u32; 3]) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, 1) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = lookup_compute(l.pipeline, true) else {
            return false;
        };
        match hit {
            PublishedPipe::Compute { pso, threads: per, ambient } => {
                let groups = std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d]));
                let skip = skip_direct_dispatch(groups);
                if !skip {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let scalars = l.list.snapshot_compute_roots();
                    let tables = l.fast.compute_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.record((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso: pso.clone(),
                            scalars,
                            tables,
                            heaps,
                            groups,
                            threads,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                }
                if !skip || groups.contains(&0) {
                    ambient_compute(l, &pso, ambient);
                }
                true
            }
            PublishedPipe::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), 1);
                glue::dropped_for("a dispatch of thread counts without a host compute pipeline", w);
                true
            }
            _ => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_dispatch_mesh(
    this: This,
    groups: [u32; 3],
    record: Option<u64>,
    count: Option<u64>,
    (stride, n): (u32, u32),
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    let records = u64::from(n);
    glue::with_plain_list_inner(this, |l| {
        if !l.targets_ready {
            for _ in 0..n {
                glue::refuse_mesh(MeshRefusal::NoPipeline, record.is_some());
            }
            return true;
        }
        let Some((hit, _)) = lookup_graphics(l.pipeline, &l.targets, &l.strides, false, false) else {
            return false;
        };
        let failure = match hit {
            PublishedPipe::Render { pso, binding, is_mesh: true, mesh_split, .. } => {
                let call = DrawCall::Mesh { groups };
                if record.is_some() || !skip_direct_draw(&call) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (scalars, vertex, index, state) = l.list.snapshot_draw_state(true);
                    let tables = l.fast.graphics_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.record((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pso,
                            binding,
                            topology: Topology::Triangles,
                            scalars,
                            tables,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: record,
                            count: count.map(|c| (c, 0)),
                            records: (stride, n),
                        },
                    ));
                }
                glue::ENCODED.fetch_add(records, Ordering::Relaxed);
                glue::MESH_COUNTS[0].fetch_add(records, Ordering::Relaxed);
                glue::MESH_SPLIT_DRAWN.fetch_add(u64::from(mesh_split) * records, Ordering::Relaxed);
                glue::mark_targets_drawn(&l.target_keys);
                return true;
            }
            PublishedPipe::MeshRefused(r) => {
                pipeline_trace::record(Work::Mesh, Skip::Refused, n);
                r
            }
            PublishedPipe::Refused(reason) => {
                pipeline_trace::record(Work::Mesh, Skip::from_reason(reason), n);
                if why::is_put_off(reason) {
                    glue::put_off_draws(records);
                }
                MeshRefusal::NoPipeline
            }
            PublishedPipe::Skipped => {
                glue::warn_once("a mesh dispatch whose guessed 0x1c8 stage registers are undecoded");
                MeshRefusal::NoPipeline
            }
            PublishedPipe::Render { is_mesh: false, .. } | PublishedPipe::Compute { .. } => {
                MeshRefusal::NoPipeline
            }
            PublishedPipe::Guess | PublishedPipe::PutOff { .. } => return false,
        };
        for _ in 0..n {
            glue::refuse_mesh(failure, record.is_some());
        }
        true
    })
    .unwrap_or(true)
}

struct ResolvedDraw {
    pso: Arc<TitleOwned<MetalRenderPipeline>>,
    binding: Option<BindingHandle>,
    topology: Topology,
    strip: bool,
    ambient: Option<super::ambient::Role>,
}

enum FastGraphics {
    Ready(ResolvedDraw),
    Dropped,
    Miss,
}

fn resolve_fast_graphics(l: &MetalList, one: bool, records: u32) -> FastGraphics {
    if !l.targets_ready {
        glue::dropped("a draw of a pass whose render targets the host cannot make");
        return FastGraphics::Dropped;
    }
    let rect = l.topology == 17;
    let Some((hit, guessed)) = lookup_graphics(l.pipeline, &l.targets, &l.strides, rect, one) else {
        return FastGraphics::Miss;
    };
    let (pso, binding, is_mesh, rect_strip, ambient) = match hit {
        PublishedPipe::Render { pso, binding, is_mesh, rect_strip, ambient, .. } => {
            (pso, binding, is_mesh, rect_strip, ambient)
        }
        PublishedPipe::Skipped => {
            glue::warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            return FastGraphics::Dropped;
        }
        PublishedPipe::Refused(w) => {
            pipeline_trace::record(Work::Draw, Skip::from_reason(w), records);
            glue::dropped_for("a draw without a host render pipeline", w);
            return FastGraphics::Dropped;
        }
        PublishedPipe::MeshRefused(_) => {
            pipeline_trace::record(Work::Draw, Skip::Refused, records);
            glue::dropped_for("a draw without a host render pipeline", "a mesh pipeline the host refused");
            return FastGraphics::Dropped;
        }
        PublishedPipe::Compute { .. } => {
            glue::dropped_for("a draw without a host render pipeline", "a compute pipeline");
            return FastGraphics::Dropped;
        }
        PublishedPipe::Guess | PublishedPipe::PutOff { .. } => return FastGraphics::Miss,
    };
    if is_mesh {
        glue::dropped("a draw of a mesh pipeline");
        return FastGraphics::Dropped;
    }
    let strip = if guessed { rect } else { rect && rect_strip };
    let topology = if strip {
        Topology::TriangleStrip
    } else if rect {
        Topology::Rectangles
    } else if let Some(top) = super::state::topology(l.topology) {
        top
    } else {
        return FastGraphics::Miss;
    };
    FastGraphics::Ready(ResolvedDraw { pso, binding, topology, strip, ambient })
}

pub(super) fn try_draw_instanced(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| match resolve_fast_graphics(l, false, 1) {
        FastGraphics::Miss => false,
        FastGraphics::Dropped => true,
        FastGraphics::Ready(r) => {
            let (v, inst, fv, fi) = if r.strip {
                (4, vertices / 3, 0, first / 3)
            } else {
                (vertices, instances, first, first_instance)
            };
            let call = DrawCall::Arrays {
                vertex_count: v,
                instance_count: inst,
                first_vertex: fv,
                first_instance: fi,
            };
            if !skip_direct_draw(&call) {
                let seg = l.done.len();
                let pos = l.list.cmds_len();
                let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                let tables = l.fast.graphics_tables.clone();
                let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                l.fast.record((
                    seg,
                    pos,
                    FastCmd::Draw {
                        pso: r.pso,
                        binding: r.binding,
                        topology: r.topology,
                        scalars,
                        tables,
                        heaps,
                        targets: l.fast.current_targets,
                        vertex,
                        index,
                        state,
                        call,
                        indirect: None,
                        count: None,
                        records: (0, 1),
                    },
                ));
                ambient_sky(l, r.ambient);
            }
            glue::ENCODED.fetch_add(1, Ordering::Relaxed);
            glue::mark_targets_drawn(&l.target_keys);
            true
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one, 1) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if one && r.strip && (3..=5).contains(&indices) && i64::from(first) + i64::from(base) == 0 {
                    let call = DrawCall::Arrays {
                        vertex_count: 4,
                        instance_count: instances,
                        first_vertex: 0,
                        first_instance,
                    };
                    if !skip_direct_draw(&call) {
                        let seg = l.done.len();
                        let pos = l.list.cmds_len();
                        let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                        let tables = l.fast.graphics_tables.clone();
                        let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                        l.fast.record((
                            seg,
                            pos,
                            FastCmd::Draw {
                                pso: r.pso,
                                binding: r.binding,
                                topology: r.topology,
                                scalars,
                                tables,
                                heaps,
                                targets: l.fast.current_targets,
                                vertex,
                                index,
                                state,
                                call,
                                indirect: None,
                                count: None,
                                records: (0, 1),
                            },
                        ));
                        ambient_sky(l, r.ambient);
                    }
                    glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                    glue::mark_targets_drawn(&l.target_keys);
                    return true;
                }
                if r.strip || l.topology == 17 {
                    return false;
                }
                let Some((_, _, wide)) = l.list.index_buffer() else {
                    return false;
                };
                let call = DrawCall::Indexed {
                    index_count: indices,
                    instance_count: instances,
                    first_index: first,
                    base_vertex: base,
                    first_instance,
                    wide,
                };
                if !skip_direct_draw(&call) {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                    let tables = l.fast.graphics_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.record((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pso: r.pso,
                            binding: r.binding,
                            topology: r.topology,
                            scalars,
                            tables,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: None,
                            count: None,
                            records: (0, 1),
                        },
                    ));
                    ambient_sky(l, r.ambient);
                }
                glue::ENCODED.fetch_add(1, Ordering::Relaxed);
                glue::mark_targets_drawn(&l.target_keys);
                true
            }
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_indirect_dispatch(
    this: This,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        if glue::skip_builder_dispatches(l.pipeline, max) {
            return true;
        }
        if super::ambient::alpha_on()
            && matches!(crate::pipeline::ambient_role(l.pipeline as This), Some(super::ambient::Role::Alpha(_)))
        {
            return false;
        }
        let Some(hit) = lookup_compute(l.pipeline, false) else {
            return false;
        };
        match hit {
            PublishedPipe::Compute { pso, ambient, .. } => {
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let scalars = l.list.snapshot_compute_roots();
                    let tables = l.fast.compute_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.record((
                        seg,
                        pos,
                        FastCmd::Dispatch {
                            pso: pso.clone(),
                            scalars,
                            tables,
                            heaps,
                            groups: [0; 3],
                            threads: [u32::MAX; 3],
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                    ambient_compute(l, &pso, ambient);
                }
                true
            }
            PublishedPipe::Refused(w) => {
                pipeline_trace::record(Work::Compute, Skip::from_reason(w), max);
                glue::dropped_for("a dispatch without a host compute pipeline", w);
                true
            }
            _ => false,
        }
    })
    .unwrap_or(true)
}

pub(super) fn try_indirect_draw(
    this: This,
    indexed: bool,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    if !glue::fast_recording_allowed() {
        return false;
    }
    glue::with_plain_list_inner(this, |l| {
        let one = indexed && l.topology == 17 && glue::one_rect_indices(l);
        match resolve_fast_graphics(l, one, max) {
            FastGraphics::Miss => false,
            FastGraphics::Dropped => true,
            FastGraphics::Ready(r) => {
                if (r.strip || l.topology == 17) && indexed && !(r.strip && one) {
                    return false;
                }
                let call = if r.strip && one {
                    DrawCall::InstancedRect
                } else if r.strip {
                    DrawCall::Rects
                } else if indexed {
                    let Some((_, _, wide)) = l.list.index_buffer() else {
                        return false;
                    };
                    DrawCall::Indexed {
                        index_count: 0,
                        instance_count: 0,
                        first_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                        wide,
                    }
                } else {
                    DrawCall::Arrays {
                        vertex_count: 0,
                        instance_count: 0,
                        first_vertex: 0,
                        first_instance: 0,
                    }
                };
                if max > 0 {
                    let seg = l.done.len();
                    let pos = l.list.cmds_len();
                    let (scalars, vertex, index, state) = l.list.snapshot_draw_state(false);
                    let tables = l.fast.graphics_tables.clone();
                    let heaps = l.fast.bound_heaps.unwrap_or((None, None));
                    l.fast.record((
                        seg,
                        pos,
                        FastCmd::Draw {
                            pso: r.pso,
                            binding: r.binding,
                            topology: r.topology,
                            scalars,
                            tables,
                            heaps,
                            targets: l.fast.current_targets,
                            vertex,
                            index,
                            state,
                            call,
                            indirect: Some(records),
                            count: count.map(|c| (c, 0)),
                            records: (stride, max),
                        },
                    ));
                    glue::ENCODED.fetch_add(u64::from(max), Ordering::Relaxed);
                    glue::mark_targets_drawn(&l.target_keys);
                }
                true
            }
        }
    })
    .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::list::{capped, Capped};
    use crate::native::title::Wait;
    use crate::object::slot;
    use baremetal_formats::texture::Swizzle;
    use baremetal_shader::native::HwStage;
    use std::sync::mpsc;
    use std::time::Duration;

    const VS_POINT: &[u32] = &[
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_02F2, // v_mov_b32 v5, 1.0
        0xF800_08CF, 0x0504_0302, // exp pos0 v2, v3, v4, v5 done
        0xBF81_0000, // s_endpgm
    ];

    const PS_SOLID: &[u32] = &[
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0x7E02_02F0, // v_mov_b32 v1, 0.5
        0xF800_180F, 0x0001_0100, // exp mrt0 v0, v1, v1, v0 done vm
        0xBF81_0000, // s_endpgm
    ];

    fn translate(stage: HwStage, words: &[u32]) -> baremetal_shader::emit::HostShader {
        let mut meta = [0u8; 0x10];
        meta[12] = 0x40;
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let c = baremetal_shader::emit::graphics::container(stage, &bytes, &meta).unwrap();
        crate::native::shaders::translate(&c).unwrap()
    }

    /// Runs `f` on a worker thread while another thread holds `TITLE`. Reports completion over a
    /// channel with `recv_timeout` and releases `TITLE` before panicking so a lock-taking
    /// regression fails promptly rather than hanging the test binary.
    fn run_while_title_held<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = glue::lock_for_test();
            ready_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        ready_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("holder acquired TITLE");

        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let _ = done_tx.send(res);
        });
        let outcome = done_rx.recv_timeout(Duration::from_secs(5));
        let _ = release_tx.send(());
        holder.join().expect("TITLE holder exited cleanly");
        let res = match outcome {
            Ok(res) => res,
            Err(err) => {
                let _ = worker.join();
                panic!("worker blocked on TITLE while it was held ({err})");
            }
        };
        worker.join().expect("worker thread joined");
        match res {
            Ok(val) => val,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    fn install_recording_pipelines() -> (usize, usize) {
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local test compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");
        glue::with_title(|t| publish_thread_pipe(t, pso_key, &t.pipelines[&pso_key]))
            .expect("publish thread-counted compute pipeline for recording");

        let (vs, ps) = (translate(HwStage::Vs, VS_POINT), translate(HwStage::Ps, PS_SOLID));
        let gfx_state = crate::native::state::Graphics::guess_base()
            .for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
        let gfx_pso = match glue::with_title(|t| t.render_pipe(&vs, Some(&ps), &gfx_state, "list_local draw")).unwrap() {
            Pipe::Render(pso, _) => pso,
            other => panic!("expected render pipeline, got {}", match other {
                Pipe::Refused(w) => w,
                _ => "non-render",
            }),
        };
        let gfx_key = 0xDEAD_BEEF_1270usize;
        glue::install_test_render_pipeline(gfx_key, gfx_pso);

        (pso_key, gfx_key)
    }

    #[test]
    fn fast_path_drops_oversized_direct_dispatches_and_draws() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let (compute, graphics) = install_recording_pipelines();
        let list = crate::list::new_for_native_test();
        let before = capped();

        glue::set_pipeline(list, compute as This);
        assert!(try_dispatch(list, u32::MAX, 1, 1));
        assert!(try_dispatch_threads(list, [u32::MAX, 1, 1]));
        assert!(try_dispatch(list, 4, 1, 1));
        assert!(try_dispatch_threads(list, [65, 1, 1]));

        glue::set_pipeline(list, graphics as This);
        glue::topology(list, 4);
        glue::index_buffer(list, Some((0x6000, 64, false)));
        assert!(try_draw_instanced(list, 3, u32::MAX, 0, 0));
        assert!(try_draw_indexed(list, u32::MAX, 1, 0, 0, 0));
        assert!(try_draw_instanced(list, 3, 1, 0, 0));
        assert!(try_draw_indexed(list, 3, 1, 0, 0, 0));

        let after = capped();
        let commands = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let segments = build_segments(t, l);
                assert_eq!(segments.len(), 1);
                segments[0].0.cmds.iter().map(|cmd| match cmd {
                    Cmd::Dispatch { groups: [4, 1, 1], indirect: None, .. } => "dispatch",
                    Cmd::Dispatch { threads: [65, 1, 1], groups: [2, 1, 1], indirect: None, .. } => "thread-counted dispatch",
                    Cmd::Draw { call: DrawCall::Arrays { vertex_count: 3, instance_count: 1, .. }, indirect: None, .. } => "array draw",
                    Cmd::Draw { call: DrawCall::Indexed { index_count: 3, instance_count: 1, .. }, indirect: None, .. } => "indexed draw",
                    _ => "unexpected",
                }).collect::<Vec<_>>()
            })
        })
        .flatten()
        .expect("submission segments");
        glue::pipeline_released(compute as This);
        glue::pipeline_released(graphics as This);
        crate::list::free_for_native_test(list);

        assert_eq!(after[Capped::Dispatch as usize] - before[Capped::Dispatch as usize], 2);
        assert_eq!(after[Capped::Draw as usize] - before[Capped::Draw as usize], 2);
        assert_eq!(commands, ["dispatch", "thread-counted dispatch", "array draw", "indexed draw"]);
    }

    #[test]
    fn root_table_reset_and_interleaved_commands_record_while_title_is_held() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let srv_heap = crate::descriptor::test_heap(false, 16);
        let samp_heap = crate::descriptor::test_heap(true, 8);
        let srv_start = slot::<extern "system" fn(This) -> u64>(srv_heap, 0x48)(srv_heap);
        let samp_start = slot::<extern "system" fn(This) -> u64>(samp_heap, 0x48)(samp_heap);
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, srv_start)).flatten().is_some(),
            "shader-visible view heap realized and published"
        );
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, samp_start)).flatten().is_some(),
            "shader-visible sampler heap realized and published"
        );

        let (pso_key, gfx_key) = install_recording_pipelines();

        let rtv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rtv_heap, 0x48)(rtv_heap);
        let rt_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv_handle);

        let list_a = crate::list::new_for_native_test();
        let list_b = crate::list::new_for_native_test();

        // Bind render targets via `OMSetRenderTargets` before locking `TITLE`, and populate
        // `list_b` so `reset_list(list_b)` retires an `Rc`-bearing list while `TITLE` is held.
        glue::targets(list_a, &[rtv_handle], 0);
        glue::root_table(list_b, true, 0, srv_start + 64);
        glue::with_list(list_b, |_, _| {});

        let addr_a = list_a as usize;
        let addr_b = list_b as usize;
        let srv_addr = srv_heap as usize;
        let samp_addr = samp_heap as usize;
        run_while_title_held(move || {
            let la = addr_a as This;
            let lb = addr_b as This;
            let heaps = [srv_addr as This, samp_addr as This];
            glue::set_heaps(la, &heaps);
            glue::set_pipeline(la, pso_key as This);
            glue::copy_memory(la, 0x2000, 0x1000, 64);
            glue::root_table(la, true, 0, srv_start + 32 * 3);
            glue::root_table(la, true, 1, srv_start + 32 * 5);
            // Overwriting slot 1 with constants must clear the pending table without `TITLE`.
            glue::root_constants(la, true, 1, 0, &[0xdead_beef]);
            glue::dispatch(la, 4, 1, 1);
            glue::wait_value(
                la,
                Wait { address: 0x3000, bytes: 4, comparison: 3, reference: 1, mask: u64::MAX },
            );
            assert!(glue::execute_indirect(
                la,
                crate::signature::Command::Dispatch,
                12,
                2,
                0x5000,
                None,
            ));
            glue::set_pipeline(la, gfx_key as This);
            glue::topology(la, 4);
            glue::index_buffer(la, Some((0x6000, 64, false)));
            glue::root_table(la, false, 0, srv_start + 32 * 2);
            glue::draw(la, 3, 1, 0, 0);
            assert!(glue::execute_indirect(
                la,
                crate::signature::Command::DrawIndexed,
                20,
                2,
                0x7000,
                None,
            ));
            glue::copy_memory(la, 0x4000, 0x3000, 32);
            glue::reset_list(lb);
        });

        // Verify `build_segments` (used by `submit`) before `with_list` mutates `list_a`, then
        // verify `with_list` materialization as well.
        let built_kinds = glue::with_title(|t| {
            glue::with_plain_list_inner(list_a, |l| {
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 2);
                let kind_of = |c: &Cmd<Metal>| match c {
                    Cmd::Copy { .. } => "copy",
                    Cmd::Dispatch { indirect: None, groups: [4, 1, 1], root, heaps, .. } => {
                        assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 3))));
                        assert_eq!(heaps.0.as_ref().map(|h| h.start), Some(srv_start));
                        assert_eq!(heaps.1.as_ref().map(|h| h.start), Some(samp_start));
                        "dispatch"
                    }
                    Cmd::Dispatch { indirect: Some(0x5000), records: (12, 2), .. } => "indirect-dispatch",
                    Cmd::Draw { indirect: None, targets, root, heaps, call: DrawCall::Arrays { vertex_count: 3, .. }, .. } => {
                        assert_eq!(targets.color.len(), 1, "draw inherited OMSetRenderTargets RTV");
                        assert!(matches!(root.first().and_then(|r| r.as_ref()), Some(Root::Table(_, 2))));
                        assert_eq!(heaps.0.as_ref().map(|h| h.start), Some(srv_start));
                        assert_eq!(heaps.1.as_ref().map(|h| h.start), Some(samp_start));
                        "draw"
                    }
                    Cmd::Draw { indirect: Some(0x7000), targets, records: (20, 2), call: DrawCall::Indexed { .. }, .. } => {
                        assert_eq!(targets.color.len(), 1, "indirect draw inherited RTV");
                        "indirect-draw"
                    }
                    _ => "other",
                };
                let k0: Vec<_> = segs[0].0.cmds.iter().map(kind_of).collect();
                let k1: Vec<_> = segs[1].0.cmds.iter().map(kind_of).collect();
                (k0, k1)
            })
        })
        .flatten()
        .expect("build_segments inspected");
        assert_eq!(built_kinds.0, vec!["copy", "dispatch"]);
        assert_eq!(built_kinds.1, vec!["indirect-dispatch", "draw", "indirect-draw", "copy"]);

        let (cuts, slot0_idx, slot1_const, gfx0_idx, bound_res) = glue::with_list(list_a, |_, l| {
            let slot0 = match l.list.compute_args().first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, srv_start);
                    Some(*idx)
                }
                _ => None,
            };
            let slot1 = match l.list.compute_args().get(1).and_then(|r| r.as_ref()) {
                Some(Root::Constants(words)) => Some(words.clone()),
                _ => None,
            };
            let gfx0 = match l.list.graphics_args().0.first().and_then(|r| r.as_ref()) {
                Some(Root::Table(h, idx)) => {
                    assert_eq!(h.start, srv_start);
                    Some(*idx)
                }
                _ => None,
            };
            (l.cuts, slot0, slot1, gfx0, l.list.resource_heap().map(|h| h.start))
        })
        .expect("materialized list_a");

        assert_eq!(cuts, 1, "wait after fast dispatch cut segment 0");
        assert_eq!(slot0_idx, Some(3), "compute root table resolved to entry 3");
        assert_eq!(slot1_const, Some(vec![0xdead_beef]), "constants overwrote slot 1 table");
        assert_eq!(gfx0_idx, Some(2), "graphics root table resolved to entry 2");
        assert_eq!(bound_res, Some(srv_start), "try_set_heaps bound resource heap");

        let b_empty = glue::with_list(list_b, |_, l| l.list.is_empty() && l.cuts == 0).unwrap();
        assert!(b_empty, "list_b was reset while TITLE was held");

        glue::pipeline_released(pso_key as This);
        glue::pipeline_released(gfx_key as This);
        crate::list::free_for_native_test(list_a);
        crate::list::free_for_native_test(list_b);
        slot::<extern "system" fn(This) -> u32>(rt, 0x10)(rt);
        slot::<extern "system" fn(This) -> u32>(rtv_heap, 0x10)(rtv_heap);
        slot::<extern "system" fn(This) -> u32>(samp_heap, 0x10)(samp_heap);
        slot::<extern "system" fn(This) -> u32>(srv_heap, 0x10)(srv_heap);
    }

    #[test]
    fn dematerialize_state_clears_stale_fast_heaps_when_slow_path_binds_none() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let srv_heap = crate::descriptor::test_heap(false, 8);
        let srv_start = slot::<extern "system" fn(This) -> u64>(srv_heap, 0x48)(srv_heap);
        assert!(
            glue::with_title(|t| glue::realize_heap_for_test(t, srv_start)).flatten().is_some(),
            "realized view heap"
        );
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local stale heap compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline");

        let list = crate::list::new_for_native_test();
        glue::set_heaps(list, &[srv_heap]);
        // Simulate a slow `set_heaps` path binding `(None, None)` (e.g. `heap_of` failing for all
        // passed heaps); `dematerialize_state` must overwrite `fast.bound_heaps` with `(None, None)`.
        glue::with_list(list, |_, l| {
            l.list.set_heaps(None, None);
        });

        let list_addr = list as usize;
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::dispatch(l, 2, 1, 1);
        });

        let (cmd_heaps_none, state_heap_none) = glue::with_list(list, |t, l| {
            let segs = l.segments(t);
            let cmd_none = match segs[0].0.cmds.first() {
                Some(Cmd::Dispatch { heaps, .. }) => heaps.0.is_none() && heaps.1.is_none(),
                _ => false,
            };
            (cmd_none, l.list.resource_heap().is_none())
        })
        .expect("inspected list");
        assert!(cmd_heaps_none, "fast dispatch must not inherit stale bound_heaps after slow (None, None)");
        assert!(state_heap_none, "materialized state must keep (None, None) heaps");

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
        slot::<extern "system" fn(This) -> u32>(srv_heap, 0x10)(srv_heap);
    }

    #[test]
    fn fast_table_bind_and_warm_dispatch_race_heap_and_pipeline_release() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local race compute");
        let pso_key = pso_obj as usize;
        let heap_mem = vec![0u8; 32 * 8];
        let heap_start = heap_mem.as_ptr() as u64;

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_worker = stop.clone();

        let (worker_tx, worker_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let l = list_addr as This;
            let mut iters = 0usize;
            while !stop_worker.load(Ordering::Relaxed) {
                glue::set_pipeline(l, pso_key as This);
                glue::root_table(l, true, 0, heap_start + 32);
                glue::dispatch(l, 1, 1, 1);
                glue::reset_list(l);
                iters += 1;
                std::thread::yield_now();
            }
            let _ = worker_tx.send(iters);
        });

        for _ in 0..24 {
            glue::heap_created(heap_start, false, 8, true);
            let _ = glue::with_title(|t| glue::realize_heap_for_test(t, heap_start));
            glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
                .expect("install compute pipeline");
            std::thread::yield_now();
            glue::heap_released(heap_start);
            glue::pipeline_released(pso_key as This);
        }

        stop.store(true, Ordering::Relaxed);
        let iters = worker_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("race worker finished without deadlocking");
        worker.join().expect("race worker joined cleanly");
        assert!(iters > 0);

        // Drain any remaining retired `Rc`s under `TITLE`.
        glue::with_title(|_| {});
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn warm_fast_path_dispatches_preserve_intervening_barriers() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let dxil_path =
            format!("{}/../baremetal-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"));
        let dxil = std::fs::read(&dxil_path).expect("read affine.dxil");
        let pso_obj = crate::pipeline::test_compute(b"list_local barrier compute");
        let pso_key = pso_obj as usize;
        glue::install_compute_pipeline(pso_key, &dxil, [64, 1, 1])
            .expect("install compute pipeline on macOS");

        let list = crate::list::new_for_native_test();
        let list_addr = list as usize;

        // Recording while `TITLE` is held guarantees `D1`, `D2`, and `D3` take `list_local`'s
        // warm fast path (`l.fast.cmds`), while `glue::barrier` appends to `l.list.cmds`.
        run_while_title_held(move || {
            let l = list_addr as This;
            glue::set_pipeline(l, pso_key as This);
            glue::dispatch(l, 1, 1, 1);
            glue::barrier(l);
            glue::barrier(l); // back-to-back with no intervening command: deduped
            glue::dispatch(l, 2, 1, 1);
            glue::barrier(l); // separated from the previous barrier by D2 in `l.fast.cmds`
            glue::dispatch(l, 3, 1, 1);
        });

        let (fast_len, built_seq) = glue::with_title(|t| {
            glue::with_plain_list_inner(list, |l| {
                let fast_len = l.fast.cmds.len();
                let segs = build_segments(t, l);
                assert_eq!(segs.len(), 1);
                let seq: Vec<&'static str> = segs[0]
                    .0
                    .cmds
                    .iter()
                    .map(|c| match c {
                        Cmd::Dispatch { groups: [1, 1, 1], .. } => "d1",
                        Cmd::Dispatch { groups: [2, 1, 1], .. } => "d2",
                        Cmd::Dispatch { groups: [3, 1, 1], .. } => "d3",
                        Cmd::Barrier => "barrier",
                        _ => "other",
                    })
                    .collect();
                (fast_len, seq)
            })
        })
        .flatten()
        .expect("inspected fast list");
        assert_eq!(fast_len, 3, "all three dispatches queued on the warm fast path");
        assert_eq!(built_seq, vec!["d1", "barrier", "d2", "barrier", "d3"]);

        let materialized_seq = glue::with_list(list, |_, l| {
            l.list
                .cmds
                .iter()
                .map(|c| match c {
                    Cmd::Dispatch { groups: [1, 1, 1], .. } => "d1",
                    Cmd::Dispatch { groups: [2, 1, 1], .. } => "d2",
                    Cmd::Dispatch { groups: [3, 1, 1], .. } => "d3",
                    Cmd::Barrier => "barrier",
                    _ => "other",
                })
                .collect::<Vec<_>>()
        })
        .expect("materialized list");
        assert_eq!(materialized_seq, vec!["d1", "barrier", "d2", "barrier", "d3"]);

        glue::pipeline_released(pso_key as This);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn warm_targets_and_clears_record_without_title_lock_and_invalidate_on_release() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let rt_heap = crate::descriptor::test_heap(false, 4);
        let dsv_heap = crate::descriptor::test_heap(false, 4);
        let rtv_handle = slot::<extern "system" fn(This) -> u64>(rt_heap, 0x48)(rt_heap);
        let dsv_handle = slot::<extern "system" fn(This) -> u64>(dsv_heap, 0x48)(dsv_heap);

        let rt_mem = vec![0u8; 64 * 1024];
        let ds_mem = vec![0u8; 64 * 1024];
        let rt = crate::resource::test_texture_at(
            rt_mem.as_ptr() as u64,
            (16, 16),
            1,
            28,
            Swizzle::SW_64KB_R_X.0,
            1,
        );
        let ds = crate::resource::test_texture_at(
            ds_mem.as_ptr() as u64,
            (16, 16),
            1,
            40,
            Swizzle::SW_64KB_D.0,
            2,
        );
        crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), rtv_handle);
        crate::descriptor::create_dsv(std::ptr::null(), ds, std::ptr::null(), dsv_handle);

        let warm_list = crate::list::new_for_native_test();
        let list = crate::list::new_for_native_test();
        glue::targets(warm_list, &[rtv_handle], dsv_handle);

        let list_addr = list as usize;
        let bound = run_while_title_held(move || {
            let l = list_addr as This;
            glue::targets(l, &[rtv_handle], dsv_handle);
            glue::clear_rtv(l, rtv_handle, [0.25, 0.5, 0.75, 1.0], &[]);
            glue::clear_dsv(l, dsv_handle, 1, 0.5, 0, 0);
            let bound = glue::with_plain_list_inner(l, |ml| {
                (ml.targets_ready, ml.targets.color.clone(), ml.targets.depth, ml.target_keys.clone(), ml.fast.cmds.len())
            })
            .expect("inspected plain list");
            glue::targets(l, &[], 0);
            bound
        });
        assert!(bound.0);
        assert_eq!(bound.1, vec![Format::Rgba8Unorm]);
        assert!(bound.2.is_some());
        assert_eq!(bound.3, vec![rt as usize, ds as usize]);
        assert_eq!(bound.4, 2);

        glue::with_list(list, |_, l| {
            assert_eq!(l.list.cmds.len(), 2, "fast clears materialized into list commands");
            assert!(l.list.color_targets().is_empty(), "trailing unbind cleared materialized color targets");
            assert!(l.list.depth_target().is_none(), "trailing unbind cleared materialized depth target");
        })
        .expect("materialized list");

        let extended = baremetal_core::switch_on!(baremetal_core::switches::RTV_VIEWS);
        let rtv_rec = crate::descriptor::rtv_record(rtv_handle).unwrap();
        assert!(lookup_rtv_target(rtv_rec, extended).is_some());
        glue::resource_released(rt);
        glue::resource_released(ds);
        assert!(lookup_rtv_target(rtv_rec, extended).is_none(), "release must drop cached RTV handle");

        glue::with_title(|_| {});
        crate::list::free_for_native_test(warm_list);
        crate::list::free_for_native_test(list);
    }

    #[test]
    fn put_off_pipe_suppresses_fallbacks_for_the_rest_of_the_frame() {
        let Some(_) = glue::with_title(|_| ()) else {
            return;
        };
        let startup = glue::with_title(|t| {
            convert_pipe_at(t, &Pipe::Refused(why::PUT_OFF_COMPILE), None, 299)
        })
        .flatten();
        assert!(startup.is_none(), "startup put-offs stay uncached");
        let published = glue::with_title(|t| {
            convert_pipe_at(t, &Pipe::Refused(why::PUT_OFF_COMPILE), None, 300)
        })
        .flatten()
        .expect("world put-offs publish for the rest of the frame");
        assert!(matches!(
            resolve_put_off_at(published.clone(), 300),
            Some(PublishedPipe::Refused(w)) if w == why::PUT_OFF_COMPILE
        ));
        assert!(resolve_put_off_at(published, 301).is_none());
    }
}
