# Native Victory — Release Optimization & Bug Checklist

Plain-English tracker covering what is already done on `main` and everything left before this runs like a clean, fast, shippable macOS release (not just a test harness).

> **Related detailed docs:** [Roadmap](ROADMAP.md) · [Hang notes](hang-notes.md) · [Outfit & black-face notes](outfit-notes.md) · [Benchmark baseline](status.md) · [Recompiler notes](recompiler.md)

---

## Already Done (Foundation & First Lock Breakup)

- [x] **Native Apple Silicon binary (`--lifted`)**: Runs lifted ARM64 game code directly instead of Rosetta x86_64 emulation.
- [x] **Cut queue wait contention (`1f6fdfb4`)**: Moved command-list recording, render targets, clears, and `DREW` tracking off the global `TITLE` lock (`lock_wait` dropped ~4× in headless testing, from `234.9 ms/frame` in `ZeMCpK` down to `59.4 ms/frame` in `LOOfWm`).
- [x] **Texture upload ring, draw scan filter & per-frame sweep (`911ccc91`)**: Added streaming upload ring, `may_bake` filtering on command lists, and per-frame texture sweeping.
- [x] **Background Metal encoding & completion (`9acad01c`)**: Added the Metal encode worker and completion thread off `TITLE`, plus faster descriptor mirroring (`FxMap`/`FxSet`, in-place view decode, typed pending bitsets). *(Note: `BAREMETAL_METAL_ENCODE_WORKER` stays opt-in after live 150s benchmarks showed re-sealing invalidated heaps on `TITLE` cost 84–107 ms/frame vs 8 ms synchronous.)*
- [x] **Off-lock texture bake prep & view tracking (`4eb6cb54`)**: Prepped bake work off `TITLE` and tracked descriptor view indices (`#797`).
- [x] **Direct descriptor-store announcements (`3d6158a7`)**: Ported `BAREMETAL_DESC_SITES` (`#536`, guarded so unpatched `--lifted` builds never skip rescans) to cut per-frame 60k+ descriptor scans.
- [x] **Zero-copy textures & memory trims (`eaa7e383`, `f1634726`)**: Ported zero-copy linear textures (`BAREMETAL_TEXTURE_OVER_MEMORY`), `16 KiB` host-page accounting (`#820`), auto texture budget (`METAL_TEXTURE_BUDGET_MB=auto`), idle span pruning (`BAREMETAL_SPAN_PRUNE`, kept opt-in after benchmarks showed `IDLE_SPANS=64` thrashing world spans at 62–75 ms/frame), LUT/twin/residency memory trims (`#768`, `#808`).
- [x] **Clear folding, CB coalescing & barrier cuts (`fcc3f020`)**: Folded whole-target clears into draw load actions (`BAREMETAL_RENDER_FOLD_CLEARS`), coalesced settled/clear-only command buffers (`BAREMETAL_METAL_COALESCE_CBS`), narrowed buffer-only barriers (`BAREMETAL_COMPUTE_NARROW_BARRIERS`), and elided provably safe compute barriers (`BAREMETAL_COMPUTE_DEP_BARRIERS`, `BAREMETAL_COMPUTE_EXACT_HAZARDS`).
- [x] **Temporal MetalFX option (`64aa74b7`)**: Wired `BAREMETAL_UPSCALER=9` / `9-check` (`MTLFXTemporalScaler`, `#283`) while preserving `8` (Spatial MetalFX for 720p Series S) and worker compatibility.
- [x] **Expanded zero-copy formats, `#487` probe fix, `#815`/`#821` shader/pipeline wins, `#280` Stage 1 & ambient/BVH prep (`8636e654`..`e16c90c5`)**: Bounded `one_rect_indices` without heap copy (`#487`), cut dead-lanes translation retries (`#815`) and keyed pipelines by bindings (`#821`), expanded `BAREMETAL_TEXTURE_OVER_MEMORY` to all uncompressed linear 2D single-mip color formats (`#500`), ported Stage 1 view-indexed resource heaps (`BAREMETAL_HEAP_VIEW_INDEX`, `#280`), added `BAREMETAL_AMBIENT_SKY_ONCE`, and ported `BAREMETAL_BUILDER_COHERENT` (`#227` prep).
- [x] **Faster lifted ARM64 dispatch, jump tables & frame-pointer `rbp` (`4d0b820b`, `2f7e9597`)**: Added lock-free 64-bit L1 dispatch cache + `images[0]` fast path in `rt_host.c`, arbitrary-depth `group_chained` `.pdata` merge, 8/16-bit & pre-shifted `scale == 1` jump-table recovery with `cmp + jbe/jb` incoming block bounds and direct switch-table tail calls, verified RCpc `ldapr`, and kept proven frame-pointer `rbp` and immutable `[rip + disp]` loads plain under `RT_TSO`.
- [x] **Wired verified flags into [run-native.sh](../tools/macos/run-native.sh)**: Updated `--max-fps` (now 50 switches after pulling out `BAREMETAL_SPAN_PRUNE` and `BAREMETAL_METAL_ENCODE_WORKER`) and `--low-memory` (with matching launcher regression tests).

---

## 1. Performance Hogs Still Eating FPS

*Goal: Stop paying emulator overhead every frame so FPS is limited only by M5 Pro hardware, targeting [M4](ROADMAP.md#m4-performance) & [M5](ROADMAP.md#m5-arm64-without-rosetta).*

- [x] **Measure new live baseline**: Live headless runs on M5 Pro 24 GB (`--console series-s`) measured **6.8 median / 5.9 p10 FPS** on Dec 1 defaults vs **11.4 median / 10.9 p10 FPS** with tuned `--max-fps`, and Dec 2/3 re-lifted runs cleanly measured **9.1 median / 4.0 p10 FPS** (`83.0s` to world; `7.4` FPS / `114.0 ms` `cpu_union` traced) on base `--lifted --max-fps`, **10.4–11.6 median FPS** (`6.6–9.1` p10) with static `BAREMETAL_LIFT_*`, and **12.3 median / 8.4 p10 FPS** (**11.5 median FPS**, `81.95 ms` `cpu_union` / `42.7 ms` `gpu_union` even with `TRACE_FRAME_TIME=1`) adding `BAREMETAL_LIFT_PGO` + `BAREMETAL_LIFT_ORDER_FILE`. *(Pre-reboot runs with `19–21 GB` system swap dropped to `5.5–5.7 FPS`.)*
- [x] **Move heavy prep off `TITLE` (`hold_sync`, `hold_bake_scan`) (`4eb6cb54`)**: Ported off-lock texture bake prep and view index tracking (`#797`).
- [x] **Bounded `one_rect_indices` index probe (`8636e654`, `#487`)**: Checks index count before stack-reading up to 5 indices (no whole-buffer `vec!` allocation).
- [x] **Zero-copy single-mip linear textures & upload ring (`eaa7e383`, `f1634726`, `b992bb79`, `bd820aca`, `e1eacd22`, `#500`)**: Expanded `BAREMETAL_TEXTURE_OVER_MEMORY` across all uncompressed linear 2D single-mip color formats (18 tested), alongside `BAREMETAL_TEXTURE_UPLOAD_RING=1`, `16 KiB` page sizing, auto budget, twin/LUT trims, plus opt-in `#720` `BAREMETAL_TARGETS_IN_TITLE` and `#886` `BAREMETAL_TEXTURE_VOLUME_MIPS` *(multi-mip and Xbox-tiled `_X`/`_T` textures still use staged upload blits and still rely on `--low-memory` budget caps on 16–24 GB Macs)*.
- [x] **Stop re-walking tens of thousands of descriptors per frame + view heap Stage 1 (`3d6158a7`, `33065623`, `#536`, `#537`, `#280`)**: Ported `BAREMETAL_DESC_SITES`, table-clean/page-live optimizations (`ENTRIES_PAGE_LIVE`, `QUICK_RUN`, `POOL_MAP_SIGNATURE`, `NOTE_WRITTEN_MEMO`, `QUICK_BUFFER_CLEANUP`), and Stage 1 `BAREMETAL_HEAP_VIEW_INDEX=on|check` prep *(descriptor heap entries still use 24-byte `IRDescriptorTableEntry`; 8-byte `gpuResourceID` shader ABI refactor in `metal-shaderconverter` lowering remains open)*.
- [x] **Batch tiny GPU submissions, trim barriers & cache sky pass (`fcc3f020`, `d59ba398`)**: Ported whole-target clear folding (`#795`), Metal CB coalescing (`#791`), buffer-only/dependency/hazard barrier reduction (`#681`/`#526`), and `BAREMETAL_AMBIENT_SKY_ONCE` (`#627`, wired in `--max-fps`).
- [x] **Trim lifted ARM64 CPU overhead (`4d0b820b`, `2f7e9597`, [M5](ROADMAP.md#m5-arm64-without-rosetta))**: Added lock-free L1 dispatch cache in `rt_host.c`, arbitrary-depth `group_chained`, 8/16-bit & pre-shifted jump-table recovery + incoming `cmp + jbe/jb` bounds, direct switch tail-calls, verified RCpc `ldapr`, and kept proven Win64 frame-pointer `rbp` + immutable `[rip + disp]` loads plain under `RT_TSO` *(shared mutable accesses remain `ldapr`/`stlr`-ordered for TSO correctness; untabled indirect tail calls stay on `rt_dispatch`; existing pre-lifted game dylibs need `tools/macos/lift-all.sh` re-run to pick up new lifter C code)*.
- [x] **Lower actual GPU frame cost (`64aa74b7`, `#283`)**: Wired Temporal MetalFX (`BAREMETAL_UPSCALER=9` / `9-check`) into FidelityFX's pass using depth + motion vectors while keeping Spatial (`8`) intact *(M3 bounce-light BVH GPU cost still needs live measuring & tuning once `#54`/`#227`/`#329` stabilize)*.

---

## 2. Visual Bugs & Missing Effects

*Goal: Match clean console-like picture quality without missing shaders, corrupted meshes, or black textures ([M1](ROADMAP.md#m1-picture-correctness-direct-light-geometry-characters), [M3](ROADMAP.md#m3-ray-tracing-and-interior-light)).*

- [ ] **Fix refused shaders (`#1`, `#2`, `#11`, `#12`, `#288`, `#308`)**: Resolve the ~50 shader translation refusals (e.g., descriptor fields read as raw data, lane-mask joins, lockstep loops) so dropped draws, hair, and indoor lights actually render.
- [ ] **Fix broken 3D geometry (`#533`, `#534`, `#535`)**: Eliminate exploded character meshes, giant flat polygons, and stray detached triangles.
- [ ] **Fix black faces, swapped outfits & texture blackouts (`#230`, `#465`, `#489`, [outfit-notes.md](outfit-notes.md))**: Validate and default-enable the fixes for runtime GPU skin/garment bakes (`CopyTextureRegion` into dropped top mips, placed alias sharing, covered/evicted bindless bake sources).
- [ ] **Stabilize and enable ray tracing / bounced interior light (`#54`, `#329`, `#496`)**: Ported `BAREMETAL_BUILDER_COHERENT` (`e16c90c5`, opt-in `#227` prep for coherent BVH builder title memory), but the builder stays off by default until `#329` white-screen bugs, load crashes, and M3 GPU cost are tuned cleanly.
- [ ] **Fix secondary render & audio polish**: Fix TAA fine-grain artifacts (`#67`), `AlphaToCoverageEnable` pipelines (`#397`), GPU-written / CPU-read textures (`#22`), and silent audio reverb/convolution effects (`#26`).

---

## 3. Crashes, Hangs & Long-Run Stability Bugs

*Goal: Play 30+ minutes cleanly with zero GPU hangs, memory leaks, or world freezes ([M2](ROADMAP.md#m2-stability), [hang-notes.md](hang-notes.md)).*

- [ ] **Resolve cutscene & world GPU hangs (`#529`, [hang-notes.md](hang-notes.md))**: Pinpoint and fix the `kIOGPUCommandBufferCallbackErrorHang` / MMU fault during heavy streaming & 12-fill command buffers.
- [ ] **Prevent out-of-memory kills & clean shutdown leaks (`#8`, `#530`)**: Keep GPU working set safely bounded on 16–24 GB Macs without needing aggressive visual eviction, and ensure exiting never strands gigabytes of GPU memory.
- [ ] **Fix world freezes & mid-run crashes (`#9`, `#18`, `#28`, `#227`, `#366`, `#531`, `#541`)**:
  - [ ] Job-thread spin freezes on freed objects (`#9`)
  - [ ] Metal shader compiler service crashes on heavy world pipelines (`#18`)
  - [ ] Title `Building` pool exhaustion at low frame rates (`#28`, `#531`)
  - [ ] World-load float/pointer corruptions (`#227`) & 7–24 minute crashes (`#366`)
  - [ ] Silent stack-overflow crashes (`#541`)

---

## 4. "Release" Polish & Out-of-the-Box Defaults

*Goal: Launch cleanly with normal settings — no shell flag soup, no broken starts, no multi-minute shader waits.*

- [x] **Stabilize `BAREMETAL_METAL_ENCODE_WORKER` & `BAREMETAL_SPAN_PRUNE` + `A4.1`/`A5.1`**: Raised `IDLE_SPANS = 1024`, added dirty-chunk & view-page tracking, fused mirror eviction, 2-way `named_cache`, `for_worker` private-target initialization, plus `A4.1` (`BAREMETAL_PACKET_PREP`), `A5.1` (`BAREMETAL_FRAME_GENERATION_OVERLAP`), `#890` (`pass_trace`), and `#918`/`#919`/`#925`.
- [x] **Lower actual GPU frame cost & compute barrier stalls**: Ported `C1.2` (`BAREMETAL_MERGE_SAME_TARGETS`), `C3.1` (`BAREMETAL_WAVE32_SAFE`), `C4.1` (`BAREMETAL_PRIVATE_TARGETS`), `C5.1` (`BAREMETAL_SIDE_QUEUE`), `#896` (`BAREMETAL_DEPTH_CLEAR_SKIP_UNUSED_PLANE`), `#830` (`BAREMETAL_PRESENT_PACING`), `#877` (`BAREMETAL_METALFX_FRAME_INTERPOLATION` scaffold), and fixed `compute_dependencies` `root_title_buffers`/`root_heap_views`/`pool_pairs` unknowns.
- [x] **ARM64 recompiler speedups & memory diagnostics**: Ported `L2` (`BAREMETAL_LIFT_HOST_LIB`), `L3` (`BAREMETAL_LIFT_ABI_SPILL`), `L5` (`BAREMETAL_LIFT_FPCR_AH`), `L7` (`BAREMETAL_LIFT_FIXED_BASE`/`PGO`/`ORDER_FILE`), `#894` (`BAREMETAL_LIFT_NEON_HELPERS`), `BAREMETAL_LIFT_HOST_CPU`, `D1.1` (`BAREMETAL_LIFT_TSO`), lift store `#832`/`#895`, `BAREMETAL_MEMWATCH`, per-site indirect inline cache (`RT_IC`), extended stack-frame TSO cuts, and bulk-copy `"iii>i"` thunk fix (`342ceb86`). Live verified: `9.1 -> 10.4–11.6 FPS` (6 static `BAREMETAL_LIFT_*`) -> `12.3` raw / `11.5` traced FPS (`cpu_union=81.95 ms` with `PGO` + `ORDER_FILE`). *(Note: `BAREMETAL_LIFT_FIXED_BASE=1` hits intermittent macOS ASLR collisions at `0x140000000`.)*
- [x] **Live fixes for `DESC_SITES=1` (`table_clean.rs`), Metal archive eviction (`archive.rs`), and Winsock tests (`#148`)**: Replaced `CleanTables` full-map scan with per-heap width buckets (`f58cdb57`, `drain_deferred` `1479 -> 13 ms`), raised `MAX_ARCHIVE_FILES` (`64 -> 128`) and deprioritized `<1 MiB` trickle shards so `65–72 MiB` compute archives aren't evicted, and added RAII teardown resets to `winsock::tests` so `--lib` runs cleanly without shared-state leaks.
- [x] **M3 BVH & misc polish**: Ported `#878` Metal BVH acceleration-structure snapshot rebuild (`bvh_metal.rs`), `#862` (`ALPHA_TO_COVERAGE`), `#872` (`TRACE_RECORDS` off-lock), `#875` (`IDLE_CURSOR_HIDE`), `#871` (key/active fullscreen), `#861` (16:9 aspect), `#724` (open-file soft limit), and `#823` (DirectStorage file refs).
- [x] **Promote safe `--max-fps` switches to built-in Rust defaults**: Baked 36 verified host/HLE/Metal speedups ON by default (each keeping a `=0`/`=off` kill switch), while keeping `UPSCALER`, `SHADER_OPT`, `F16_DENORMAL_ADD`, `GRAPHICS_BUDGET_MS`, `DESC_SITES`, `NATIVE_NO_APPNAP`, `AMBIENT_*`, and test-invariant switches (`PLAIN_READS`, `TEXTURE_OVER_MEMORY`, `QUICK_RUN`, `RENDER_FOLD_CLEARS`) explicit under `--max-fps`.
- [ ] **Remaining blocked / open items**: `#280` Stage 2 8-byte `gpuResourceID` ABI (blocked cleanly without rewriting Apple MSC 24-byte `IRDescriptorTableEntry` lowering), `#500` multi-mip / `_X`/`_T` zero-copy (blocked by Metal's `_mtlValidateStrideTextureParameters` assertion; single-remaining-mip collapsed linear 2D textures now use zero-copy when enabled), `#19` semantic DXIL translator changes still trigger clean rebuilds, shared mutable `RT_TSO` (`ldapr`/`stlr`), live M3 BVH / `--lifted` parity benchmarks, and `#314` Dock icon / UI polish.
- [ ] **Reliable launch-to-world flow ([status.md](status.md))**: Fix flaky menu-to-world transitions and stalled loads so normal boots reach gameplay consistently without scripted retries.
- [ ] **Multi-scene & automated soak verification ([M0](ROADMAP.md#m0-measurement-harness-and-a-trustworthy-main))**: Wire fixed camera benchmark paths (`#282`) across interior, daylight, and character scenes with automated picture/FPS/crash tracking.
