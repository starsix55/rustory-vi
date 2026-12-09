//! Optional native-host wall-time accounting. Legacy counters charge a scope at its end
//! and a GPU buffer at its callback. The interval tracker clips CPU and GPU spans to the
//! same present boundaries and allows two presents for timestamps to arrive.

mod intervals;

use self::intervals::{Totals, Tracker, Window};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static ORIGIN: OnceLock<Instant> = OnceLock::new();
static INTERVALS: Mutex<Tracker<Option<(u64, bool)>>> = Mutex::new(Tracker::new());

fn host_clock() -> u64 {
    host_nanos(objc2_quartz_core::CACurrentMediaTime())
}

fn host_nanos(seconds: f64) -> u64 {
    (seconds * 1e9).round() as u64
}

fn intervals() -> std::sync::MutexGuard<'static, Tracker<Option<(u64, bool)>>> {
    INTERVALS.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = baremetal_core::switches::TRACE_FRAME_TIME.on()
            || baremetal_core::switches::AB_SCHEDULE.var().is_ok_and(|s| !s.trim().is_empty());
        if on {
            let _ = ORIGIN.set(Instant::now());
            intervals().start(host_clock());
        }
        on
    })
}

#[derive(Clone, Copy)]
enum Unit {
    Ms,
    Count,
    GiB,
}

macro_rules! metrics {
    ($($metric:ident => ($name:literal, $unit:ident)),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub enum Metric { $($metric),+ }
        const FIELDS: &[(&str, Unit)] = &[$(($name, Unit::$unit)),+];
    };
}

metrics! {
    LockHeld => ("lock_held", Ms),
    LockWait => ("lock_wait", Ms),
    LockTakes => ("lock_takes", Count),
    LockMaxHold => ("lock_max_hold", Ms),
    HoldSubmit => ("hold_submit", Ms),
    HoldSync => ("hold_sync", Ms),
    HoldBakeScan => ("hold_bake_scan", Ms),
    HoldBuildSegments => ("hold_build_segments", Ms),
    HoldSyncApply => ("hold_sync_apply", Ms),
    TextureBake => ("texture_bake", Ms),
    TextureSweep => ("texture_sweep", Ms),
    TextureSweeps => ("texture_sweeps", Count),
    TextureUploadBytes => ("texture_upload_bytes", Count),
    UploadStagedBytes => ("upload_staged_bytes", Count),
    UploadStagedRowBytes => ("upload_staged_row_bytes", Count),
    UploadRingBytes => ("upload_ring_bytes", Count),
    UploadRingWaits => ("upload_ring_waits", Count),
    UploadRingDeferrals => ("upload_ring_deferrals", Count),
    UploadRingFull => ("upload_ring_full", Count),
    UploadRingFailures => ("upload_ring_failures", Count),
    UploadChecked => ("upload_checked", Count),
    UploadCheckedRows => ("upload_checked_rows", Count),
    UploadCheckSkipped => ("upload_check_skipped", Count),
    UploadDifferences => ("upload_differences", Count),
    HoldRefreshDue => ("hold_refresh_due", Ms),
    HoldTimer => ("hold_timer", Ms),
    SyncJobs => ("sync_jobs", Ms),
    SyncApplyProbes => ("sync_apply_probes", Ms),
    SyncUpload => ("sync_upload", Ms),
    SyncBegin => ("sync_begin", Ms),
    SyncPoolAliases => ("sync_pool_aliases", Ms),
    SyncBudget => ("sync_budget", Ms),
    SyncNamed => ("sync_named", Ms),
    SyncNamedTables => ("sync_named_tables", Ms),
    SyncNamedScanHeld => ("sync_named_scan_held", Ms),
    SyncNamedEnsure => ("sync_named_ensure", Ms),
    HeldRevalRecords => ("held_reval_records", Ms),
    HeldRevalWords => ("held_reval_words", Ms),
    HeldRevalBufs => ("held_reval_bufs", Ms),
    HeldRevalRecordCount => ("held_reval_record_count", Count),
    HeldRevalBytes => ("held_reval_bytes", Count),
    BakeHeldScanned => ("bake_held_scanned", Count),
    BakeHeldSkipped => ("bake_held_skipped", Count),
    BakeHeldRevalidated => ("bake_held_revalidated", Count),
    BakeHeldChanged => ("bake_held_changed", Count),
    BakeSkipMissed => ("bake_skip_missed", Count),
    BakeHeldMissedSegs => ("bake_held_missed_segs", Count),
    BakeHeldRace => ("bake_held_race", Count),
    BakeHeldTwiceDiffers => ("bake_held_twice_differs", Count),
    BakeHeldTwiceMissed => ("bake_held_twice_missed", Count),
    BakeMemoHits => ("bake_memo_hits", Count),
    BakeMemoMissed => ("bake_memo_missed", Count),
    SyncSnapshot => ("sync_snapshot", Ms),
    SubmitPrepTitle => ("submit_segments", Ms),
    HoldList => ("hold_list", Ms),
    HoldMirror => ("hold_mirror", Ms),
    HoldFence => ("hold_fence", Ms),
    HoldResource => ("hold_resource", Ms),
    HoldOther => ("hold_other", Ms),
    HoldListTargets => ("hold_list_targets", Ms),
    HoldListClearRtv => ("hold_list_clear_rtv", Ms),
    HoldListClearDsv => ("hold_list_clear_dsv", Ms),
    HoldListCopyResource => ("hold_list_copy_resource", Ms),
    HoldListCopyRegion => ("hold_list_copy_region", Ms),
    SubmitQueueDepth => ("submit_queue_depth", Count),
    SubmitBusy => ("submit_busy", Ms),
    SubmitEnqueue => ("submit_enqueue", Ms),
    DrainDeferred => ("drain_deferred", Ms),
    DrainRetired => ("drain_retired", Ms),
    TimerPump => ("timer_pump", Ms),
    TimerFences => ("timer_fences", Ms),
    Submits => ("submits", Count),
    SubmitReexec => ("submit_reexec", Count),
    OrderWait => ("order_wait", Ms),
    SyncProbe => ("sync_probe", Ms),
    PipeOfflock => ("pipe_offlock", Ms),
    PipeOfflocks => ("pipe_offlocks", Count),
    ProbeReads => ("probe_reads", Count),
    ProbeStale => ("probe_stale", Count),
    SyncPrepare => ("sync_prepare", Ms),
    TextureCensus => ("texture_census_ms", Ms),
    Pump => ("pump", Ms),
    Pumps => ("pumps", Count),
    Execute => ("execute", Ms),
    Executes => ("executes", Count),
    Prep => ("prep", Ms),
    PageMap => ("page_map_ms", Ms),
    PrepArgs => ("prep_args", Ms),
    PrepTyped => ("prep_typed", Ms),
    PrepBatch => ("prep_batch", Ms),
    PrepCmds => ("prep_cmds", Ms),
    PrepNote => ("prep_note", Ms),
    PrepSyncTables => ("prep_sync_tables", Ms),
    PrepResolve => ("prep_resolve", Ms),
    PrepPairs => ("prep_pairs", Ms),
    PrepRanges => ("prep_ranges", Ms),
    NoteWrittenMemoMismatch => ("note_written_memo_mismatch", Count),
    EntriesPageLiveMismatch => ("entries_page_live_mismatch", Count),
    Cmds => ("cmds", Count),
    Mirror => ("mirror", Ms),
    Mirrors => ("mirrors", Count),
    PoolLast => ("pool_last", Count),
    PoolSearch => ("pool_search", Count),
    PoolMapSignatureCompared => ("pool_map_signature_compared", Count),
    PoolMapSignatureMismatch => ("pool_map_signature_mismatch", Count),
    BufferFast => ("buffer_fast", Count),
    BufferRetained => ("buffer_retained", Count),
    TableClean => ("table_clean", Count),
    TableScan => ("table_scan", Count),
    TableEntriesSkipped => ("table_entries_skipped", Count),
    TableEntriesScanned => ("table_entries_scanned", Count),
    MissCold => ("miss_cold", Count),
    MissEvicted => ("miss_evicted", Count),
    MissStale => ("miss_stale", Count),
    MissUncacheable => ("miss_uncacheable", Count),
    MissDisabled => ("miss_disabled", Count),
    MissConstant => ("miss_constant", Count),
    MissTyped => ("miss_typed", Count),
    MissBuffer => ("miss_buffer", Count),
    MissImage => ("miss_image", Count),
    MissSampler => ("miss_sampler", Count),
    MissNull => ("miss_null", Count),
    MissUnknown => ("miss_unknown", Count),
    MissEmpty => ("miss_empty", Count),
    MissForeign => ("miss_foreign", Count),
    MissDeadView => ("miss_dead_view", Count),
    MissUnregistered => ("miss_unregistered", Count),
    MirrorQuick => ("mirror_quick", Count),
    QuickBufferCleanupCompared => ("quick_buffer_cleanup_compared", Count),
    QuickBufferCleanupMismatch => ("quick_buffer_cleanup_mismatch", Count),
    RecordLoads => ("record_loads", Count),
    RegionQueries => ("region_queries", Count),
    CacheWorking => ("cache_working", Count),
    CacheEntriesMax => ("cache_entries_max", Count),
    CacheEvictions => ("cache_evictions", Count),
    MirrorCached => ("mirror_cached", Count),
    MirrorSame => ("mirror_same", Count),
    StampRevalidated => ("stamp_revalidated", Count),
    MirrorBuffer => ("mirror_buffer", Count),
    MirrorTyped => ("mirror_typed", Count),
    MirrorImage => ("mirror_image", Count),
    MirrorSampler => ("mirror_sampler", Count),
    MirrorNull => ("mirror_null", Count),
    ViewMade => ("view_made", Count),
    ViewCached => ("view_cached", Count),
    TexbufMade => ("texbuf_made", Count),
    TexbufCached => ("texbuf_cached", Count),
    EntrySame => ("entry_same", Count),
    SetCommits => ("set_commits", Count),
    SetAdds => ("set_adds", Count),
    SetRemoves => ("set_removes", Count),
    SetCommit => ("set_commit", Ms),
    SafeReads => ("safe_reads", Count),
    SafeRead => ("safe_read", Ms),
    PlainReads => ("plain_reads", Count),
    KernelReads => ("kernel_reads", Count),
    ListFallback => ("list_fallback", Count),
    ListLocal => ("list_local", Count),
    MirrorBatches => ("mirror_batches", Count),
    MirrorsDeferred => ("mirrors_deferred", Count),
    DeviceMirrors => ("device_mirrors", Count),
    DeviceMirror => ("device_mirror", Ms),
    Realize => ("realize", Ms),
    Remirror => ("remirror", Ms),
    Remirrors => ("remirrors", Count),
    RefreshSpans => ("refresh_spans", Ms),
    Twin => ("twin", Ms),
    Backend => ("backend", Ms),
    Follow => ("follow", Ms),
    FollowVisited => ("follow_visited", Count),
    Released => ("released", Ms),
    Resident => ("resident", Ms),
    Build => ("build", Ms),
    Cbs => ("cbs", Count),
    GraphicsCbs => ("graphics_cbs", Count),
    CbsCoalesced => ("cbs_coalesced", Count),
    PassesCompute => ("passes_compute", Count),
    PassesRender => ("passes_render", Count),
    PassesBlit => ("passes_blit", Count),
    PassesClear => ("passes_clear", Count),
    Dispatches => ("dispatches", Count),
    BarrierMarkersRecorded => ("barrier_markers_recorded", Count),
    BarrierMarkersSubmitted => ("barrier_markers_submitted", Count),
    ComputeDispatches => ("compute_dispatches", Count),
    ComputeBarriersTitle => ("compute_barriers_title", Count),
    ComputeBarriersList => ("compute_barriers_list", Count),
    ComputeBarriersSynthetic => ("compute_barriers_synthetic", Count),
    ComputeHazardRaw => ("compute_hazard_barriers_raw", Count),
    ComputeHazardWaw => ("compute_hazard_barriers_waw", Count),
    ComputeHazardWar => ("compute_hazard_barriers_war", Count),
    ComputeHazardExact => ("compute_hazard_barriers_exact", Count),
    ComputeHazardConservative => ("compute_hazard_barriers_conservative", Count),
    ComputeHazardWholeBuffer => ("compute_hazard_barriers_whole_buffer", Count),
    ComputeHazardHeapUnknown => ("compute_hazard_barriers_heap_unknown", Count),
    ComputeHazardAllWrites => ("compute_hazard_barriers_all_writes", Count),
    ComputeHazardRawBindless => ("compute_hazard_barriers_raw_bindless", Count),
    ComputeHazardCoveredSynthetic => ("compute_hazard_barriers_covered_synthetic", Count),
    ComputeHazardCoveredTitle => ("compute_hazard_barriers_covered_title", Count),
    ComputeHazardSamePipeline => ("compute_hazard_barriers_same_pipeline", Count),
    ComputeHazardIdentical => ("compute_hazard_barriers_identical", Count),
    ComputeHazardPartial => ("compute_hazard_barriers_partial", Count),
    ComputeHazardBarriersDropped => ("compute_hazard_barriers_dropped", Count),
    ComputeBarriersSkippable => ("compute_barriers_skippable", Count),
    ComputeBarriersFull => ("compute_barriers_full", Count),
    ComputeBarriersBuffers => ("compute_barriers_buffers", Count),
    ComputeBarriersVerifyDiff => ("compute_barriers_verify_diff", Count),
    ComputeBarrierPassBoundaries => ("compute_barrier_pass_boundaries", Count),
    RenderBarrierPassBoundaries => ("render_barrier_pass_boundaries", Count),
    Draws => ("draws", Count),
    EncCompute => ("enc_compute", Ms),
    EncRender => ("enc_render", Ms),
    EncBlit => ("enc_blit", Ms),
    EncGate => ("enc_gate", Ms),
    Gates => ("gates", Count),
    Commit => ("commit", Ms),
    HeapSets => ("heap_sets", Ms),
    Gpu => ("gpu", Ms),
    Kernel => ("kernel", Ms),
    CbsDone => ("cbs_done", Count),
    CbLatency => ("cb_latency", Ms),
    CbLatencyMax => ("cb_latency_max", Ms),
    Present => ("present", Ms),
    PresentGpuGap => ("present_gpu_gap", Ms),
    PresentGpuSamples => ("present_gpu_samples", Count),
    PacedDelay => ("paced_delay", Ms),
    PresentCompletionWait => ("present_completion_wait", Ms),
    Drawable => ("drawable", Ms),
    FenceWait => ("fence_wait", Ms),
    FenceWaits => ("fence_waits", Count),
    FencePolls => ("fence_polls", Count),
    TimerSkipped => ("timer_skipped", Count),
    TimerTicks => ("timer_ticks", Count),
    ZeroCopyTextures => ("zero_copy_textures", Count),
    ZeroCopyBytes => ("zero_copy_bytes", Count),
    ZeroCopyChecked => ("zero_copy_checked", Count),
    ZeroCopyDifferences => ("zero_copy_differences", Count),
    ZeroCopyCheckSkipped => ("zero_copy_check_skipped", Count),
    TextureCache => ("texture_cache_gib", GiB),
    TextureEvictions => ("texture_evictions", Count),
    TextureReuploads => ("texture_reuploads", Count),
    TextureReuploadBytes => ("texture_reupload_bytes", Count),
    Segments => ("segments", Ms),
    Drain => ("drain", Ms),
    NoteWritten => ("note_written", Ms),
    Typed => ("typed", Ms),
    Args => ("args", Ms),
    MemoryTable => ("memory_table", Ms),
    MemoryTables => ("memory_tables", Count),
    MoreRecords => ("more_records", Ms),
    Texbuf => ("texbuf", Ms),
    FrameCpuLead => ("frame_cpu_lead", Count),
    FrameAdmitted => ("frame_admitted", Count),
    FrameRetired => ("frame_retired", Count),
    FrameAdmissionFull => ("frame_admission_full", Count),
    FrameAdmission => ("frame_admission", Ms),
    FrameInputSamples => ("frame_input_samples", Count),
    FrameInputToPresent => ("input_to_cpu_present", Ms),
    PacketPrep => ("packet_prep", Ms),
    PacketCommands => ("packet_commands", Count),
    // #745 C4.1: Metal's allocated memory at the frame's largest commit, and the CPU copies to
    // and from private render targets (`BAREMETAL_PRIVATE_TARGETS`), which wait for a blit.
    AllocMib => ("alloc_mib", Count),
    PrivateStage => ("private_stage", Ms),
    PrivateStages => ("private_stages", Count),
    // #745 C1.2: render pass boundaries between draws on the same texture levels through
    // different view objects (one pass with `BAREMETAL_MERGE_SAME_TARGETS=1`), and render passes
    // on the targets of the render pass before them with other passes between.
    RpSameSubresource => ("rp_same_subresource", Count),
    RpRepeatTargets => ("rp_repeat_targets", Count),
    // #745 C5.1: compute passes encoded on a second queue (`BAREMETAL_SIDE_QUEUE`).
    SidePasses => ("side_passes", Count),
    EncodeWorkerQueued => ("encode_worker_queued", Count),
    EncodeWorkerFallback => ("encode_worker_fallback", Count),
    EncodeWorkerDrain => ("encode_worker_drain", Ms),
    EncodeWorkerDrains => ("encode_worker_drains", Count),
}

impl Metric {
    fn samples_cpu(self) -> bool {
        matches!(
            self,
            Self::HoldSubmit
                | Self::HoldSync
                | Self::HoldTimer
                | Self::HoldList
                | Self::HoldMirror
                | Self::HoldResource
                | Self::HoldFence
                | Self::SyncProbe
                | Self::SyncPrepare
                | Self::Execute
        )
    }
}

const N: usize = FIELDS.len();

struct Counters {
    values: [AtomicU64; N],
    gpu_first: AtomicU64,
    gpu_last: AtomicU64,
    present_gpu: Mutex<(u64, u64)>,
}

impl Counters {
    const fn new() -> Self {
        Self {
            values: [const { AtomicU64::new(0) }; N],
            gpu_first: AtomicU64::new(u64::MAX),
            gpu_last: AtomicU64::new(0),
            present_gpu: Mutex::new((0, 0)),
        }
    }

    fn add(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_add(value, Relaxed);
    }

    fn max(&self, metric: Metric, value: u64) {
        self.values[metric as usize].fetch_max(value, Relaxed);
    }

    fn gpu_range(&self, first: u64, last: u64) {
        self.gpu_first.fetch_min(first, Relaxed);
        self.gpu_last.fetch_max(last, Relaxed);
    }

    fn present_gpu_gap(&self, gap: u64) {
        let mut present = self.present_gpu.lock().unwrap_or_else(|e| e.into_inner());
        present.0 += gap;
        present.1 += 1;
    }

    fn snapshot(&self) -> Snapshot {
        let mut values = std::array::from_fn(|i| self.values[i].swap(0, Relaxed));
        // The sum and sample count must land on the same line.
        let (gap, samples) = std::mem::take(
            &mut *self.present_gpu.lock().unwrap_or_else(|e| e.into_inner()),
        );
        values[Metric::PresentGpuGap as usize] = gap;
        values[Metric::PresentGpuSamples as usize] = samples;
        let first = self.gpu_first.swap(u64::MAX, Relaxed);
        let last = self.gpu_last.swap(0, Relaxed);
        Snapshot {
            values,
            gpu_span: last.saturating_sub(first),
        }
    }
}

static TOTAL: Counters = Counters::new();

struct Snapshot {
    values: [u64; N],
    gpu_span: u64,
}

impl fmt::Display for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for ((name, unit), value) in FIELDS.iter().zip(self.values) {
            match unit {
                Unit::Ms => write!(f, " {name}={:.1}", value as f64 / 1_000_000.0)?,
                Unit::Count => write!(f, " {name}={value}")?,
                Unit::GiB => write!(f, " {name}={:.3}", value as f64 / (1u64 << 30) as f64)?,
            }
        }
        let full = self.values[Metric::ComputeBarriersFull as usize];
        let dispatches = self.values[Metric::Dispatches as usize];
        if dispatches > 0 {
            write!(f, " compute_barriers_full_pct={:.2}", 100.0 * full as f64 / dispatches as f64)?;
        }
        write!(f, " gpu_span={:.1}", self.gpu_span as f64 / 1_000_000.0)
    }
}

#[inline]
pub fn count(metric: Metric, n: u64) {
    if enabled() {
        TOTAL.add(metric, n);
    }
}

/// Cache size at the present boundary, before the frame line drains its counters.
pub fn texture_cache_bytes(bytes: u64) {
    if enabled() {
        TOTAL.values[Metric::TextureCache as usize].store(bytes, Relaxed);
    }
}

/// Count the first upload into a rebuilt cache entry and its payload bytes.
pub fn texture_reupload(bytes: u64) {
    if enabled() {
        TOTAL.add(Metric::TextureReuploads, 1);
        TOTAL.add(Metric::TextureReuploadBytes, bytes);
    }
}

/// Largest observed value in the current frame interval (diagnostics only).
#[inline]
pub fn maximum(metric: Metric, n: u64) {
    if enabled() { TOTAL.max(metric, n); }
}

#[inline]
pub fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

fn nanos(time: Duration) -> u64 {
    time.as_nanos().min(u128::from(u64::MAX)) as u64
}

/// A timed host-work scope. Use after acquiring any explicit pacing waits.
pub(crate) struct CpuScope(u64);

impl CpuScope {
    pub(crate) fn new() -> Option<Self> {
        enabled().then(Self::start)
    }

    fn start() -> Self {
        let mut tracker = intervals();
        let start = host_clock();
        tracker.cpu_start(start);
        Self(start)
    }
}

impl Drop for CpuScope {
    fn drop(&mut self) {
        intervals().cpu_end(self.0, host_clock());
    }
}

/// A disabled timer neither reads the clock nor updates counters. Counted scopes record
/// their time and count together on exit, including early returns and errors.
pub struct Timer {
    started: Option<Instant>,
    metric: Metric,
    count: Option<Metric>,
    _cpu: Option<CpuScope>,
}

impl Timer {
    #[inline]
    pub fn new(metric: Metric) -> Self {
        Self::with_count(metric, None)
    }

    #[inline]
    pub fn counted(metric: Metric, count: Metric) -> Self {
        Self::with_count(metric, Some(count))
    }

    #[inline]
    fn with_count(metric: Metric, count: Option<Metric>) -> Self {
        let started = start();
        let cpu = started.filter(|_| metric.samples_cpu()).map(|_| CpuScope::start());
        Self { started, metric, count, _cpu: cpu }
    }

    #[inline]
    pub fn started(&self) -> Option<Instant> {
        self.started
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            TOTAL.add(self.metric, nanos(started.elapsed()));
            if let Some(count) = self.count {
                TOTAL.add(count, 1);
            }
        }
    }
}

pub struct LockTiming {
    held: Instant,
    _cpu: Option<CpuScope>,
}

/// Called just after TITLE.lock(), only when `start()` returned a timestamp.
pub fn lock_acquired(waiting: Instant, kind: Metric) -> LockTiming {
    let held = Instant::now();
    TOTAL.add(Metric::LockWait, nanos(held.duration_since(waiting)));
    TOTAL.add(Metric::LockTakes, 1);
    LockTiming { held, _cpu: kind.samples_cpu().then(CpuScope::start) }
}

/// Called immediately before the TITLE guard unlocks. `drained` and `refresh` nanoseconds of the
/// hold were billed to their own counters (`DrainRetired`/`DrainDeferred` and `HoldRefreshDue`),
/// so `kind` does not get them.
pub fn lock_released(timing: LockTiming, kind: Metric, drained: u64, refresh: u64) {
    let ns = nanos(timing.held.elapsed());
    TOTAL.add(Metric::LockHeld, ns);
    TOTAL.add(kind, ns.saturating_sub(drained).saturating_sub(refresh));
    if refresh != 0 {
        TOTAL.add(Metric::HoldRefreshDue, refresh);
    }
    TOTAL.max(Metric::LockMaxHold, ns);
}

/// Crosses the commit-to-completion boundary of a traced command buffer.
pub(crate) struct GpuSubmission {
    started: Instant,
    submitted: u64,
}

impl GpuSubmission {
    pub(crate) fn begin(started: Instant) -> Self {
        let mut tracker = intervals();
        let submitted = host_clock();
        tracker.gpu_start(submitted);
        Self { started, submitted }
    }

    pub(crate) fn execution(&self, first: f64, last: f64) {
        let execution = valid_timestamps(first, last).then(|| Window {
            start: host_nanos(first),
            end: host_nanos(last),
        });
        intervals().gpu_end(self.submitted, host_clock(), execution);
    }

    pub(crate) fn present_completed(&self, first: f64, last: f64) {
        self.execution(first, last);
        if valid_timestamps(first, last)
            && let Some(gap) = host_nanos(last).checked_sub(self.submitted)
        {
            TOTAL.present_gpu_gap(gap);
        }
    }
}

fn valid_timestamps(first: f64, last: f64) -> bool {
    first.is_finite() && last.is_finite() && first > 0.0 && last >= first
}

/// Only called by the existing submit-path completion handlers.
pub(crate) fn completed(
    submission: &GpuSubmission,
    gpu_start: f64,
    gpu_end: f64,
    kernel_start: f64,
    kernel_end: f64,
) {
    TOTAL.add(Metric::CbsDone, 1);
    let latency = nanos(submission.started.elapsed());
    TOTAL.add(Metric::CbLatency, latency);
    TOTAL.max(Metric::CbLatencyMax, latency);
    submission.execution(gpu_start, gpu_end);
    if valid_timestamps(gpu_start, gpu_end) {
        TOTAL.add(Metric::Gpu, ((gpu_end - gpu_start) * 1e9) as u64);
        TOTAL.gpu_range((gpu_start * 1e9) as u64, (gpu_end * 1e9) as u64);
    }
    if valid_timestamps(kernel_start, kernel_end) {
        TOTAL.add(Metric::Kernel, ((kernel_end - kernel_start) * 1e9) as u64);
    }
}

/// The A/B settings used since this instant. An untagged report uses the launch settings.
#[derive(Clone, Copy)]
pub struct Phase {
    pub number: u64,
    pub started: Instant,
}

struct FrameLine<'a> {
    phase: Option<Phase>,
    now: Instant,
    wall: Duration,
    snapshot: &'a Snapshot,
    unions: Option<&'a Totals<Option<(u64, bool)>>>,
}

impl fmt::Display for FrameLine<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "frame time: wall={:.1}", self.wall.as_secs_f64() * 1e3)?;
        if let Some((phase, settled)) = phase_tag(self.phase, self.now, self.wall) {
            write!(f, " ab_phase={phase} ab_settled={}", u8::from(settled))?;
        }
        write!(f, "{}", self.snapshot)?;
        if let Some(totals) = self.unions {
            let ms = |ns: u64| ns as f64 / 1_000_000.0;
            write!(
                f,
                " union_lag={} union_wall={:.1} cpu_union={:.1} gpu_union={:.1} cpu_gpu_overlap={:.1} gpu_union_complete={}",
                intervals::LAG, ms(totals.wall), ms(totals.cpu), ms(totals.gpu),
                ms(totals.overlap), u8::from(totals.gpu_complete),
            )?;
            if let Some((phase, settled)) = totals.tag {
                write!(f, " union_phase={phase} union_settled={}", u8::from(settled))?;
            }
        }
        Ok(())
    }
}

fn phase_tag(phase: Option<Phase>, now: Instant, wall: Duration) -> Option<(u64, bool)> {
    phase.map(|phase| {
        let age = now.duration_since(phase.started);
        let settled = age.saturating_sub(wall) >= Duration::from_secs(5);
        (phase.number, settled)
    })
}

/// One line after the title lock and present timer drop. Report before changing A/B settings.
pub fn report(phase: Option<Phase>) {
    if !enabled() {
        return;
    }
    // Serialize the snapshots and their log lines. Interval writers use a separate mutex.
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let wall = now.duration_since(last.replace(now).unwrap_or(*ORIGIN.get().expect("enabled")));
    let snapshot = TOTAL.snapshot();
    let unions = intervals().present(host_clock(), phase_tag(phase, now, wall));
    let line = FrameLine { phase, now, wall, snapshot: &snapshot, unions: unions.as_ref() };
    tracing::warn!("{line}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_compute_barrier_fraction_uses_the_existing_dispatch_count() {
        let counters = Counters::new();
        counters.add(Metric::Dispatches, 8);
        counters.add(Metric::ComputeDispatches, 4);
        counters.add(Metric::ComputeBarriersFull, 1);
        counters.add(Metric::ComputeBarriersBuffers, 2);
        assert!(counters.snapshot().to_string().contains(" compute_barriers_full_pct=12.50 "));
    }

    #[test]
    fn report_tags_the_completed_phase_and_excludes_intervals_that_overlap_warmup() {
        let started = Instant::now();
        let snapshot = Counters::new().snapshot();
        let line = |number: Option<u64>, elapsed_ms, wall_ms| {
            let phase = number.map(|number| Phase { number, started });
            let now = started + Duration::from_millis(elapsed_ms);
            let wall = Duration::from_millis(wall_ms);
            FrameLine { phase, now, wall, snapshot: &snapshot, unions: None }.to_string()
        };
        assert!(line(None, 0, 16).starts_with("frame time: wall=16.0 lock_held=0.0"));
        assert!(line(Some(1), 5015, 16).starts_with("frame time: wall=16.0 ab_phase=1 ab_settled=0 "));
        assert!(line(Some(1), 5016, 16).starts_with("frame time: wall=16.0 ab_phase=1 ab_settled=1 "));
        assert!(line(Some(2), 16, 16).starts_with("frame time: wall=16.0 ab_phase=2 ab_settled=0 "));
    }

    #[test]
    fn line_labels_delayed_clocks_with_their_own_ab_phase() {
        let now = Instant::now();
        let snapshot = Counters::new().snapshot();
        let unions = Totals {
            tag: Some((1, true)),
            wall: 10_000_000,
            cpu: 8_000_000,
            gpu: 5_000_000,
            overlap: 4_000_000,
            gpu_complete: true,
        };
        let line = FrameLine {
            phase: Some(Phase { number: 2, started: now }),
            now,
            wall: Duration::from_millis(11),
            snapshot: &snapshot,
            unions: Some(&unions),
        }
        .to_string();
        assert!(line.starts_with("frame time: wall=11.0 ab_phase=2 ab_settled=0 "));
        assert!(line.ends_with(
            " union_lag=2 union_wall=10.0 cpu_union=8.0 gpu_union=5.0 cpu_gpu_overlap=4.0 gpu_union_complete=1 union_phase=1 union_settled=1"
        ));
    }

    #[test]
    fn metal_execution_timestamps_use_the_present_clock() {
        use objc2_foundation::NSRange;
        use objc2_metal::*;

        let Some(device) = MTLCreateSystemDefaultDevice() else {
            assert!(!baremetal_core::switches::REQUIRE_GPU.on(), "Metal device required");
            return;
        };
        objc2::rc::autoreleasepool(|_| {
            let queue = device.newCommandQueue().expect("command queue");
            let cb = queue.commandBuffer().expect("command buffer");
            let buf = device
                .newBufferWithLength_options(4096, MTLResourceOptions::StorageModeShared)
                .expect("buffer");
            let blit = cb.blitCommandEncoder().expect("blit encoder");
            blit.fillBuffer_range_value(&buf, NSRange::new(0, 4096), 1);
            blit.endEncoding();

            let submitted = host_clock();
            cb.commit();
            cb.waitUntilCompleted();
            let completed = host_clock();
            let first = cb.GPUStartTime();
            let last = cb.GPUEndTime();
            assert!(cb.error().is_none(), "{:?}", cb.error());
            assert!(valid_timestamps(first, last));
            assert!(submitted <= host_nanos(first));
            assert!(host_nanos(last) <= completed);
        });
    }

    #[test]
    fn add_and_snapshot_reset_totals_maxima_and_gpu_bounds() {
        // Local counters, independent of both the process environment and concurrent users.
        let counters = Counters::new();
        counters.add(Metric::Submits, 1);
        counters.add(Metric::Submits, 2);
        counters.add(Metric::LockHeld, 1_500_000);
        counters.add(Metric::LockHeld, 2_000_000);
        counters.max(Metric::LockMaxHold, 2_000_000);
        counters.max(Metric::LockMaxHold, 1_500_000);
        counters.gpu_range(10_000_000, 12_000_000);
        counters.gpu_range(9_000_000, 11_000_000);
        counters.present_gpu_gap(10_000_000);
        counters.present_gpu_gap(20_000_000);
        let snapshot = counters.snapshot();
        assert_eq!(snapshot.values[Metric::Submits as usize], 3);
        assert_eq!(snapshot.values[Metric::LockHeld as usize], 3_500_000);
        assert_eq!(snapshot.values[Metric::LockMaxHold as usize], 2_000_000);
        assert_eq!(snapshot.gpu_span, 3_000_000);
        let line = snapshot.to_string();
        assert!(line.contains(" lock_held=3.5"));
        assert!(line.contains(" submits=3 "));
        assert!(line.contains(" present_gpu_gap=30.0 present_gpu_samples=2 "));
        assert!(line.ends_with(" gpu_span=3.0"));
        let empty = counters.snapshot();
        assert_eq!(empty.values, [0; N]);
        assert_eq!(empty.gpu_span, 0);
        counters.gpu_range(20_000_000, 21_000_000);
        assert_eq!(counters.snapshot().gpu_span, 1_000_000);
    }
}
