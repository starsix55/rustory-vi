//! Offloads Metal command encoding and `commit` from `TITLE` onto a single FIFO worker thread (#745).

use super::{OwnedPassPacket, SERIAL, SealedHeaps};
use crate::backend::Heaps;
use crate::metal::{Metal, Queue};
use crate::resources::{Pass, PassSubmission, SubmitFailure};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, mpsc};

/// Queue wrapper transferred to the encode worker alongside its packet.
struct SendQueue(Queue);

// SAFETY: `MTLCommandQueue` and `MTLSharedEvent` are thread-safe Objective-C handles, and the
// queue's ordered flag and counter are atomics shared via `Arc`.
unsafe impl Send for SendQueue {}

struct WorkerMetal(Metal);

// SAFETY: `Metal::for_worker` clones thread-safe device/archive handles and atomic counters while
// initializing independent `Cell`/`RefCell` encoder scratch owned exclusively by this worker.
unsafe impl Send for WorkerMetal {}

struct QueuedItem {
    metal: WorkerMetal,
    queue: SendQueue,
    packet: OwnedPassPacket,
    serials: Range<u64>,
    fences: FenceLeases,
}

struct FenceLeases(Vec<std::sync::Arc<AtomicUsize>>);

impl Drop for FenceLeases {
    fn drop(&mut self) {
        for fence in &self.0 {
            fence.fetch_sub(1, Ordering::Release);
        }
    }
}

struct SyncSignal {
    done: Mutex<bool>,
    wake: Condvar,
}

enum Msg {
    Work(Box<QueuedItem>),
    Sync(std::sync::Arc<SyncSignal>),
}

static PENDING: AtomicUsize = AtomicUsize::new(0);
static QUEUED_SERIALS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static WORKER: OnceLock<mpsc::Sender<Msg>> = OnceLock::new();

pub(crate) struct SerialLease(Option<(u64, u64)>);

impl SerialLease {
    pub(crate) fn range(&self) -> Option<(u64, u64)> {
        self.0
    }

    pub(crate) fn release(&mut self) {
        if let Some(range) = self.0.take() {
            let mut q = QUEUED_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = q.iter().position(|&r| r == range) {
                q.swap_remove(pos);
            }
        }
    }
}

impl Drop for SerialLease {
    fn drop(&mut self) {
        self.release();
    }
}

fn worker_tx() -> &'static mpsc::Sender<Msg> {
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Msg>();
        std::thread::Builder::new()
            .name("baremetal metal encode".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Msg::Work(item) => {
                            let QueuedItem {
                                metal: WorkerMetal(metal),
                                queue: SendQueue(queue),
                                packet,
                                serials,
                                fences,
                            } = *item;
                            let lease = SerialLease(Some((serials.start, serials.end)));
                            if let Err(err) = packet.submit_with_serial(&metal, &queue, Some(lease)) {
                                tracing::warn!(
                                    committed = err.committed,
                                    refused = ?err.refused,
                                    error = %err.error,
                                    "metal encode worker submit failure"
                                );
                            }
                            drop(fences);
                            PENDING.fetch_sub(1, Ordering::Release);
                        }
                        Msg::Sync(sig) => {
                            *sig.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            sig.wake.notify_all();
                        }
                    }
                }
            })
            .expect("spawn baremetal metal encode worker");
        tx
    })
}

/// Returns `true` only when no un-pushed queued packet has a serial `< mark`.
pub(crate) fn all_above(mark: u64) -> bool {
    if PENDING.load(Ordering::Acquire) == 0 {
        return true;
    }
    QUEUED_SERIALS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .all(|&(start, _)| start >= mark)
}

/// Wait until every previously enqueued packet has finished encoding and entered `flights()` /
/// been committed to its `MTLCommandQueue`.
pub(crate) fn drain() {
    if PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(tx) = WORKER.get() else {
        return;
    };
    let _drain = crate::frame_time::Timer::counted(
        crate::frame_time::Metric::EncodeWorkerDrain,
        crate::frame_time::Metric::EncodeWorkerDrains,
    );
    let sig = std::sync::Arc::new(SyncSignal {
        done: Mutex::new(false),
        wake: Condvar::new(),
    });
    if tx.send(Msg::Sync(sig.clone())).is_err() {
        return;
    }
    let mut done = sig.done.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = sig.wake.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

fn build_sealed_heaps(
    metal: &Metal,
    work: &PassSubmission<'_, Metal>,
) -> Option<Vec<Vec<SealedHeaps>>> {
    let mut cached_pair: Option<((usize, usize), SealedHeaps)> = None;
    let mut published: Vec<(usize, super::SealedHeap)> = Vec::new();
    let mut publish_once = |heap: &super::Heap| -> Option<super::SealedHeap> {
        let ptr = std::ptr::from_ref(heap) as usize;
        if let Some((_, sealed)) = published.iter().find(|&&(p, _)| p == ptr) {
            return Some(sealed.clone());
        }
        let sealed = metal.publish_sealed(heap)?;
        published.push((ptr, sealed.clone()));
        Some(sealed)
    };
    let mut resolve = |heaps: &Heaps<'_, Metal>| -> Option<SealedHeaps> {
        let key = (
            heaps.resource.map_or(0, |h| std::ptr::from_ref(h) as usize),
            heaps.sampler.map_or(0, |h| std::ptr::from_ref(h) as usize),
        );
        if key == (0, 0) {
            return Some(SealedHeaps::default());
        }
        if let Some((k, sealed)) = &cached_pair
            && *k == key
        {
            return Some(sealed.clone());
        }
        let resource = match heaps.resource {
            Some(heap) => Some(publish_once(heap)?),
            None => None,
        };
        let sampler = match heaps.sampler {
            Some(heap) => Some(publish_once(heap)?),
            None => None,
        };
        let sealed = SealedHeaps::new(resource, sampler).ok()?;
        cached_pair = Some((key, sealed.clone()));
        Some(sealed)
    };

    let mut out = Vec::with_capacity(work.passes.len());
    for pass in work.passes {
        let cmd_heaps = match pass {
            Pass::Compute(dispatches) => dispatches
                .iter()
                .map(|d| resolve(&d.heaps))
                .collect::<Option<Vec<_>>>()?,
            Pass::Render(rp) => rp
                .draws
                .iter()
                .map(|d| resolve(&d.heaps))
                .collect::<Option<Vec<_>>>()?,
            Pass::Ambient(_) | Pass::Upscale(_) | Pass::Blit(_) | Pass::ClearColorRects { .. } => Vec::new(),
        };
        out.push(cmd_heaps);
    }
    Some(out)
}

/// Enqueue `work` to the Metal encode worker when `BAREMETAL_METAL_ENCODE_WORKER=1` and no
/// synchronous diagnostic trace is active. Returns `Ok(true)` if offloaded, `Ok(false)` to fall
/// back to the ordered synchronous encoder.
pub(crate) fn try_enqueue(
    metal: &Metal,
    queue: &Queue,
    work: &PassSubmission<'_, Metal>,
) -> Result<bool, SubmitFailure> {
    try_enqueue_mode(
        metal,
        queue,
        work,
        baremetal_core::switch_on!(baremetal_core::switches::METAL_ENCODE_WORKER),
    )
}

pub(crate) fn try_enqueue_mode(
    metal: &Metal,
    queue: &Queue,
    work: &PassSubmission<'_, Metal>,
    enabled: bool,
) -> Result<bool, SubmitFailure> {
    if !enabled {
        return Ok(false);
    }
    let fallback = || {
        crate::frame_time::count(crate::frame_time::Metric::EncodeWorkerFallback, 1);
        Ok(false)
    };
    if metal.is_worker
        || metal.gate_stats.is_some()
        || metal.pass_timing.is_some()
        || crate::gfx::indirect_trace().is_some()
    {
        return fallback();
    }
    #[cfg(test)]
    if super::test_hooks_active() {
        return fallback();
    }
    // Fail fast if residency already shut down before touching worker state.
    if super::RESIDENCY.changes().is_none() && !work.passes.is_empty() {
        return fallback();
    }
    let Some(heaps) = build_sealed_heaps(metal, work) else {
        return fallback();
    };
    let Ok(packet) = OwnedPassPacket::capture_for_worker_prevalidated(work, heaps) else {
        return fallback();
    };
    let fences = FenceLeases(packet.arm_worker_fences());
    let per = metal.passes_per_buffer;
    let cbs_needed = if per > 0 && packet.pass_count() > per {
        packet.pass_count().div_ceil(per) as u64
    } else {
        1
    };
    let first_serial = SERIAL.fetch_add(cbs_needed, Ordering::Relaxed);
    let end_serial = first_serial + cbs_needed;
    QUEUED_SERIALS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((first_serial, end_serial));
    PENDING.fetch_add(1, Ordering::Release);
    let worker_metal = WorkerMetal(metal.for_worker());
    let tx = worker_tx();
    if tx
        .send(Msg::Work(Box::new(QueuedItem {
            metal: worker_metal,
            queue: SendQueue(queue.clone()),
            packet,
            serials: first_serial..end_serial,
            fences,
        })))
        .is_err()
    {
        let mut q = QUEUED_SERIALS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = q.iter().position(|&r| r == (first_serial, end_serial)) {
            q.swap_remove(pos);
        }
        PENDING.fetch_sub(1, Ordering::Release);
        return fallback();
    }
    queue.4.invalidate();
    crate::frame_time::count(crate::frame_time::Metric::EncodeWorkerQueued, 1);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ComputeBackend, Dispatch, HeapAccess, HeapRange, RootArgs, STAGE_FIRST};
    use crate::gfx::{FLIGHTS_IN_TESTS, Raster, RenderPipeline, work_done, work_mark};
    use crate::metal::Pipeline;
    use crate::resources::{
        ColorTarget, Draw, DrawCall, DrawState, Filter, Format, HeapKind, RenderPass,
        ResourceBackend, SamplerDesc, TextureDesc, Topology,
    };
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCullMode, MTLDevice, MTLLibrary, MTLPixelFormat, MTLRenderPipelineDescriptor};

    #[test]
    fn publish_sealed_reuses_same_allocation_writes_and_invalidates_on_changes() {
        for sets in [false, true] {
            let metal = Metal::new().unwrap().with_residency_sets(sets);
            let heap = metal.create_heap(HeapKind::Resource, 4).unwrap();
            let (buf_a, ptr_a) = metal.host_buffer(4096).unwrap();
            let (buf_b, ptr_b) = metal.host_buffer(4096).unwrap();
            metal.write_buffer(&heap, 0, &buf_a, ptr_a, 64);

            let gen1 = metal.publish_sealed(&heap).unwrap();
            // Offset/size edit within the same allocation must hit the cached generation.
            metal.write_buffer(&heap, 0, &buf_a, ptr_a.wrapping_add(256), 128);
            let gen2 = metal.publish_sealed(&heap).unwrap();
            assert_eq!(gen1.generation_id(), gen2.generation_id());

            // Switching the slot to another buffer must rebuild the cached generation.
            metal.write_buffer(&heap, 0, &buf_b, ptr_b, 64);
            let gen3 = metal.publish_sealed(&heap).unwrap();
            assert_ne!(gen1.generation_id(), gen3.generation_id());

            // Typed view additions must invalidate too.
            assert!(metal.write_typed_buffer(&heap, 1, &buf_a, ptr_a, 256, Format::R32Uint, false));
            let gen4 = metal.publish_sealed(&heap).unwrap();
            assert_ne!(gen3.generation_id(), gen4.generation_id());

            // Sampler heap invalidates when a new sampler is created.
            let sampler_heap = metal.create_heap(HeapKind::Sampler, 2).unwrap();
            let s0 = metal.create_sampler(&SamplerDesc::default()).unwrap();
            metal.write_sampler(&sampler_heap, 0, &s0, 0.0);
            let sg1 = metal.publish_sealed(&sampler_heap).unwrap();
            let sg2 = metal.publish_sealed(&sampler_heap).unwrap();
            assert_eq!(sg1.generation_id(), sg2.generation_id());
            let _s1 = metal
                .create_sampler(&SamplerDesc {
                    min: Filter::Linear,
                    mag: Filter::Linear,
                    ..SamplerDesc::default()
                })
                .unwrap();
            let sg3 = metal.publish_sealed(&sampler_heap).unwrap();
            assert_ne!(sg1.generation_id(), sg3.generation_id());
        }
    }

    #[test]
    fn worker_encodes_mixed_passes_with_pool_memory_and_gates_work_done() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        for sets in [false, true] {
            let metal = Metal::new()
                .unwrap()
                .with_residency_sets(sets)
                .with_passes_per_buffer(1);
            let library = metal
                .dev
                .newLibraryWithSource_options_error(
                    &NSString::from_str(
                        "#include <metal_stdlib>
                         using namespace metal;
                         kernel void write(device const ulong *heaps [[buffer(0)]],
                                           const device uchar *args [[buffer(2)]]) {
                             device atomic_uint *buf = (device atomic_uint *)heaps[0];
                             (void)args[0];
                             atomic_store_explicit(buf, 0xff000040u, memory_order_relaxed);
                         }
                         vertex float4 vs(uint vid [[vertex_id]]) {
                             float2 p[3] = { {-1, -1}, {3, -1}, {-1, 3} };
                             return float4(p[vid], 0, 1);
                         }
                         fragment half4 ps(device const ulong *heaps [[buffer(0)]]) {
                             const device uint *buf = (const device uint *)heaps[0];
                             uint px = *buf;
                             return half4(px & 255, (px >> 8) & 255, (px >> 16) & 255, (px >> 24) & 255) / 255.0h;
                         }",
                    ),
                    None,
                )
                .unwrap();
            let compute = Pipeline(
                metal
                    .dev
                    .newComputePipelineStateWithFunction_error(
                        &library.newFunctionWithName(&NSString::from_str("write")).unwrap(),
                    )
                    .unwrap(),
                None,
                false,
            );
            let rpd = MTLRenderPipelineDescriptor::new();
            rpd.setVertexFunction(Some(&library.newFunctionWithName(&NSString::from_str("vs")).unwrap()));
            rpd.setFragmentFunction(Some(&library.newFunctionWithName(&NSString::from_str("ps")).unwrap()));
            // SAFETY: attachment 0 exists on a new render pipeline descriptor.
            unsafe {
                rpd.colorAttachments()
                    .objectAtIndexedSubscript(0)
                    .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            }
            let render = RenderPipeline {
                pso: metal.dev.newRenderPipelineStateWithDescriptor_error(&rpd).unwrap(),
                depth: None,
                cull: Some(MTLCullMode::None),
                raster: Raster::default(),
                stencil: false,
                targetless: false,
                vs_static: None,
                ps_static: None,
                object_static: None,
                mesh: None,
            };

            let queue = metal.create_queue().unwrap();
            let memory = crate::mem::Alias::new(65536).unwrap();
            let pool_buf = metal.wrap_title_memory(memory.primary, memory.len).unwrap();
            metal.make_resident(&queue, &[&pool_buf]).unwrap();
            let heap = metal.create_heap(HeapKind::Resource, 1).unwrap();
            metal.write_buffer(&heap, 0, &pool_buf, memory.primary, 4);

            let target = metal
                .create_texture(&TextureDesc {
                    render_target: true,
                    ..TextureDesc::d2(Format::Rgba8Unorm, 2, 2)
                })
                .unwrap();
            let gate = metal.create_fence(0).unwrap();
            let done = metal.create_fence(0).unwrap();

            let range = [HeapRange { start: 0, end: 1, writes: true, fragment: false, pool_pairs: false }];
            let frag_range = [HeapRange { start: 0, end: 1, writes: false, fragment: true, pool_pairs: false }];
            let heaps = || Heaps { resource: Some(&heap), sampler: None };
            let dispatches = [Dispatch {
                pipeline: &compute,
                root: RootArgs(64_u32.to_ne_bytes().to_vec()),
                resources: vec![],
                heaps: heaps(),
                heap_access: HeapAccess {
                    all_stages: STAGE_FIRST,
                    all_buffer_stages: STAGE_FIRST,
                    all_writes: true,
                    ranges: &range,
                    ranges_complete: false,
                    buffer_only: false,
                    writes_textures: true,
                    reads_typed_buffers: true,
                    root_title_buffers: false,
                },
                root_heap_views: None,
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                indirect: None,
                count: None,
                barrier_before: crate::backend::BarrierBefore::None,
            }];
            let passes = [
                Pass::Compute(&dispatches),
                Pass::Render(RenderPass {
                    color: vec![ColorTarget { texture: &target, clear: Some([0.0; 4]) }],
                    depth: None,
                    draws: vec![Draw {
                        pipeline: &render,
                        topology: Topology::Triangles,
                        state: DrawState::default(),
                        root: RootArgs::default(),
                        fragment_root: None,
                        object_root: None,
                        heaps: heaps(),
                        heap_access: HeapAccess {
                            all_stages: 0,
                            all_buffer_stages: 0,
                            all_writes: false,
                            ranges: &frag_range,
                            ranges_complete: false,
                            buffer_only: false,
                            writes_textures: true,
                            reads_typed_buffers: true,
                            root_title_buffers: false,
                        },
                        resources: vec![],
                        vertex_buffers: vec![],
                        index_buffer: None,
                        call: DrawCall::Arrays {
                            vertex_count: 3,
                            instance_count: 1,
                            first_vertex: 0,
                            first_instance: 0,
                        },
                        indirect: None,
                        count: None,
                    }],
                    barrier_before: true,
                }),
            ];
            let work = PassSubmission {
                waits: &[(&gate, 1)],
                passes: &passes,
                signals: &[(&done, 1)],
            };
            let before_cbs = metal.command_buffers();
            assert!(try_enqueue_mode(&metal, &queue, &work, true).unwrap());
            let mark = work_mark();
            // Worker is blocked waiting for `gate = 1` on GPU (after encode) or still queued.
            assert!(!work_done(mark), "work_done must stay false while queued/gated");
            // Unrelated fence wait/signal must not force a global drain or hang while `gate` blocks.
            let unrelated = metal.create_fence(5).unwrap();
            metal.signal(&unrelated, 6);
            assert!(metal.wait(&unrelated, 6, 500));

            metal.signal(&gate, 1);
            assert!(metal.wait(&done, 1, 5_000), "offloaded packet did not finish");
            assert_eq!(metal.command_buffers() - before_cbs, 2);

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !work_done(mark) && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert!(work_done(mark));

            let mut picture = [0; 16];
            metal.read_texture(&target, 0, 0, &mut picture, 8, 0);
            assert_eq!(picture.as_slice(), [64, 0, 0, 255].repeat(4).as_slice());
        }
    }

    #[test]
    fn profile_encode_worker_title_cost_on_world_scale_heap() {
        let _flight = FLIGHTS_IN_TESTS.read().unwrap_or_else(|e| e.into_inner());
        let metal = Metal::new().unwrap().with_heap_sets();
        let heap = metal.create_heap_as(HeapKind::Resource, 65_536, true).unwrap();
        let sampler_heap = metal.create_heap_as(HeapKind::Sampler, 2_048, true).unwrap();
        let (buf, ptr) = metal.host_buffer(65_536).unwrap();
        let tex = metal
            .create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4))
            .unwrap();
        let samp = metal.create_sampler(&SamplerDesc::default()).unwrap();
        for i in 0..20_000 {
            metal.write_texture(&heap, i, &tex, 0.0);
        }
        for i in 20_000..28_000 {
            metal.write_buffer(&heap, i, &buf, ptr, 256);
        }
        for i in 28_000..37_000 {
            assert!(metal.write_typed_buffer(&heap, i, &buf, ptr, 256, Format::R32Uint, false));
        }
        for i in 0..512 {
            metal.write_sampler(&sampler_heap, i, &samp, 0.0);
        }
        let _ = metal.publish_sealed(&heap).unwrap();
        let _ = metal.publish_sealed(&sampler_heap).unwrap();

        let (dyn_buf, dyn_ptr) = metal.host_buffer(4096).unwrap();
        let t_hit = std::time::Instant::now();
        for _ in 0..30 {
            let _ = metal.publish_sealed(&heap).unwrap();
        }
        let hit_ms = t_hit.elapsed().as_secs_f64() * 1e3;

        let t_alloc = std::time::Instant::now();
        for frame_sub in 0..30 {
            let slot = 37_000 + frame_sub;
            let (tmp_buf, tmp_ptr) = metal.host_buffer(256).unwrap();
            metal.write_buffer(&heap, slot, &tmp_buf, tmp_ptr, 64);
            let _ = metal.publish_sealed(&heap).unwrap();
        }
        let alloc_miss_ms = t_alloc.elapsed().as_secs_f64() * 1e3;

        let t_view = std::time::Instant::now();
        for frame_sub in 0..30 {
            let slot = 28_000 + (frame_sub % 8) * 1024;
            let (tmp_buf, tmp_ptr) = metal.host_buffer(4096).unwrap();
            assert!(metal.write_typed_buffer(
                &heap,
                slot,
                &tmp_buf,
                tmp_ptr,
                256,
                Format::R32Uint,
                false,
            ));
            let _ = metal.publish_sealed(&heap).unwrap();
        }
        let view_miss_ms = t_view.elapsed().as_secs_f64() * 1e3;

        let library = metal
            .dev
            .newLibraryWithSource_options_error(
                &NSString::from_str(
                    "#include <metal_stdlib>
                     using namespace metal;
                     kernel void noop(device const ulong *heaps [[buffer(0)]]) { (void)heaps; }
                     vertex float4 vs(uint vid [[vertex_id]]) { return float4(0, 0, 0, 1); }
                     fragment half4 ps() { return half4(1); }",
                ),
                None,
            )
            .unwrap();
        let compute = Pipeline(
            metal
                .dev
                .newComputePipelineStateWithFunction_error(
                    &library.newFunctionWithName(&NSString::from_str("noop")).unwrap(),
                )
                .unwrap(),
            None,
            false,
        );
        let rpd = MTLRenderPipelineDescriptor::new();
        rpd.setVertexFunction(Some(&library.newFunctionWithName(&NSString::from_str("vs")).unwrap()));
        rpd.setFragmentFunction(Some(&library.newFunctionWithName(&NSString::from_str("ps")).unwrap()));
        // SAFETY: attachment 0 exists on a new render pipeline descriptor.
        unsafe {
            rpd.colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let render = RenderPipeline {
            pso: metal.dev.newRenderPipelineStateWithDescriptor_error(&rpd).unwrap(),
            depth: None,
            cull: Some(MTLCullMode::None),
            raster: Raster::default(),
            stencil: false,
            targetless: false,
            vs_static: None,
            ps_static: None,
            object_static: None,
            mesh: None,
        };
        let target = metal
            .create_texture(&TextureDesc {
                render_target: true,
                ..TextureDesc::d2(Format::Rgba8Unorm, 2, 2)
            })
            .unwrap();
        let ranges = [HeapRange { start: 0, end: 8, writes: false, fragment: true, pool_pairs: false }];
        let access = HeapAccess {
            all_stages: STAGE_FIRST,
            all_buffer_stages: STAGE_FIRST,
            all_writes: false,
            ranges: &ranges,
            ranges_complete: false,
            buffer_only: false,
            writes_textures: true,
            reads_typed_buffers: true,
            root_title_buffers: true,
        };
        let dispatches: Vec<_> = (0..100)
            .map(|i| Dispatch {
                pipeline: &compute,
                root: RootArgs(vec![i as u8; 16]),
                resources: vec![&dyn_buf, &buf],
                heaps: Heaps {
                    resource: Some(&heap),
                    sampler: if i % 2 == 0 { Some(&sampler_heap) } else { None },
                },
                heap_access: access,
                root_heap_views: None,
                groups: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                indirect: None,
                count: None,
                barrier_before: crate::backend::BarrierBefore::None,
            })
            .collect();
        let draws: Vec<_> = (0..100)
            .map(|i| Draw {
                pipeline: &render,
                topology: Topology::Triangles,
                state: DrawState::default(),
                root: RootArgs(vec![i as u8; 24]),
                fragment_root: Some(RootArgs(vec![i as u8; 16])),
                object_root: None,
                heaps: Heaps {
                    resource: Some(&heap),
                    sampler: if i % 2 == 0 { Some(&sampler_heap) } else { None },
                },
                heap_access: access,
                resources: vec![&dyn_buf],
                vertex_buffers: vec![(0, &buf, ptr)],
                index_buffer: Some((&buf, ptr)),
                call: DrawCall::Indexed {
                    index_count: 3,
                    instance_count: 1,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                    wide: true,
                },
                indirect: None,
                count: None,
            })
            .collect();
        let passes = [
            Pass::Compute(&dispatches),
            Pass::Render(RenderPass {
                color: vec![ColorTarget { texture: &target, clear: Some([0.0; 4]) }],
                depth: None,
                draws,
                barrier_before: false,
            }),
        ];
        let work = PassSubmission {
            waits: &[],
            passes: &passes,
            signals: &[],
        };
        let t_build = std::time::Instant::now();
        let mut built_ms = 0.0;
        let mut capture_ms = 0.0;
        let mut for_worker_ms = 0.0;
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            let heaps = build_sealed_heaps(&metal, &work).unwrap();
            built_ms += t0.elapsed().as_secs_f64() * 1e3;
            let t1 = std::time::Instant::now();
            let _pkt = OwnedPassPacket::capture_for_worker_prevalidated(&work, heaps).unwrap();
            capture_ms += t1.elapsed().as_secs_f64() * 1e3;
            let t2 = std::time::Instant::now();
            let _w = WorkerMetal(metal.for_worker());
            for_worker_ms += t2.elapsed().as_secs_f64() * 1e3;
        }
        let total_title_ms = t_build.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "PROFILE_ENCODE_WORKER (30 subs, 6000 cmds): publish_hit={hit_ms:.3}ms publish_alloc_miss={alloc_miss_ms:.3}ms publish_view_miss={view_miss_ms:.3}ms build_sealed_heaps={built_ms:.3}ms capture_for_worker={capture_ms:.3}ms for_worker={for_worker_ms:.3}ms loop_total={total_title_ms:.3}ms"
        );
        let _ = dyn_ptr;
    }
}
