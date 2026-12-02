# Native Victory — Release Optimization & Bug Checklist

Plain-English tracker covering what is already done on `main` and everything left before this runs like a clean, fast, shippable macOS release (not just a test harness).

> **Related detailed docs:** [Roadmap](ROADMAP.md) · [Hang notes](hang-notes.md) · [Outfit & black-face notes](outfit-notes.md) · [Benchmark baseline](status.md) · [Recompiler notes](recompiler.md)

---

## Already Done (Foundation & First Lock Breakup)

- [x] **Native Apple Silicon binary (`--lifted`)**: Runs lifted ARM64 game code directly instead of Rosetta x86_64 emulation.
- [x] **Cut queue wait contention (`1f6fdfb4`)**: Moved command-list recording, render targets, clears, and `DREW` tracking off the global `TITLE` lock (`lock_wait` dropped ~4× in headless testing, from `234.9 ms/frame` in `ZeMCpK` down to `59.4 ms/frame` in `LOOfWm`).
- [x] **Texture upload ring, draw scan filter & per-frame sweep (`911ccc91`)**: Added streaming upload ring, `may_bake` filtering on command lists, and per-frame texture sweeping.
- [x] **Background Metal encoding & completion (`9acad01c`)**: Added the Metal encode worker and completion thread off `TITLE`, plus faster descriptor mirroring (`FxMap`/`FxSet`, in-place view decode, typed pending bitsets).
- [x] **Off-lock texture bake prep & view tracking (`4eb6cb54`)**: Prepped bake work off `TITLE` and tracked descriptor view indices (`#797`).
- [x] **Direct descriptor-store announcements (`3d6158a7`)**: Ported `BAREMETAL_DESC_SITES` (`#536`, guarded so unpatched `--lifted` builds never skip rescans) to cut per-frame 60k+ descriptor scans.
- [x] **Zero-copy textures & memory trims (`eaa7e383`, `f1634726`)**: Ported zero-copy linear textures (`BAREMETAL_TEXTURE_OVER_MEMORY`), `16 KiB` host-page accounting (`#820`), auto texture budget (`METAL_TEXTURE_BUDGET_MB=auto`), idle span pruning (`BAREMETAL_SPAN_PRUNE`), LUT/twin/residency memory trims (`#768`, `#808`).
- [x] **Clear folding, CB coalescing & barrier cuts (`fcc3f020`)**: Folded whole-target clears into draw load actions (`BAREMETAL_RENDER_FOLD_CLEARS`), coalesced settled/clear-only command buffers (`BAREMETAL_METAL_COALESCE_CBS`), narrowed buffer-only barriers (`BAREMETAL_COMPUTE_NARROW_BARRIERS`), and elided provably safe compute barriers (`BAREMETAL_COMPUTE_DEP_BARRIERS`, `BAREMETAL_COMPUTE_EXACT_HAZARDS`).
- [x] **Temporal MetalFX option (`64aa74b7`)**: Wired `BAREMETAL_UPSCALER=9` / `9-check` (`MTLFXTemporalScaler`, `#283`) while preserving `8` (Spatial MetalFX for 720p Series S) and worker compatibility.
- [x] **Faster lifted ARM64 dispatch & plain RO loads (`4d0b820b`)**: Added lock-free 64-bit L1 dispatch cache + `images[0]` fast path in `rt_host.c`, direct switch-table tail calls, and kept immutable `[rip + disp]` section reads plain under `RT_TSO`.
- [x] **Wired verified flags into [run-native.sh](../tools/macos/run-native.sh)**: Updated `--max-fps` and `--low-memory` (with matching launcher regression tests).

---

## 1. Performance Hogs Still Eating FPS

*Goal: Stop paying emulator overhead every frame so FPS is limited only by M5 Pro hardware, targeting [M4](ROADMAP.md#m4-performance) & [M5](ROADMAP.md#m5-arm64-without-rosetta).*

- [ ] **Measure new live baseline**: Run one `--max-fps --low-memory` session when ready (skipped here to avoid spinning fans) to capture exact live FPS, `wall`, `hold_sync`, `hold_bake_scan`, and GPU span gains.
- [x] **Move heavy prep off `TITLE` (`hold_sync`, `hold_bake_scan`) (`4eb6cb54`)**: Ported off-lock texture bake prep and view index tracking (`#797`).
- [x] **Zero-copy / unified-memory textures & memory churn fixes (`eaa7e383`, `f1634726`)**: Ported `BAREMETAL_TEXTURE_OVER_MEMORY`, `16 KiB` host-page sizing, `auto` texture budget, idle span pruning (`BAREMETAL_SPAN_PRUNE`), and twin/LUT memory trims (`#789`, `#820`, `#765`, `#805`, `#768`, `#808`).
- [x] **Stop re-walking tens of thousands of descriptors per frame (`3d6158a7`)**: Ported `BAREMETAL_DESC_SITES` (`#536`) with safe armed guard + `#537` clean-table/page-live optimizations (`ENTRIES_PAGE_LIVE`, `QUICK_RUN`, `POOL_MAP_SIGNATURE`, `NOTE_WRITTEN_MEMO`, `QUICK_BUFFER_CLEANUP`).
- [x] **Batch tiny GPU submissions & trim barriers (`fcc3f020`)**: Ported whole-target clear folding (`#795`), Metal CB coalescing (`#791`), and buffer-only/dependency/hazard barrier reduction (`#681`/`#526`).
- [x] **Trim lifted ARM64 CPU overhead (`4d0b820b`, [M5](ROADMAP.md#m5-arm64-without-rosetta))**: Added lock-free L1 dispatch cache in `rt_host.c`, direct switch tail-calls, and kept immutable `[rip + disp]` loads plain under `RT_TSO` *(Note: existing pre-lifted game dylibs need `tools/macos/lift-all.sh` re-run later to pick up new lifter C code).*
- [x] **Lower actual GPU frame cost (`64aa74b7`, `#283`)**: Wired Temporal MetalFX (`BAREMETAL_UPSCALER=9` / `9-check`) into FidelityFX's pass using depth + motion vectors while keeping Spatial (`8`) intact.

---

## 2. Visual Bugs & Missing Effects

*Goal: Match clean console-like picture quality without missing shaders, corrupted meshes, or black textures ([M1](ROADMAP.md#m1-picture-correctness-direct-light-geometry-characters), [M3](ROADMAP.md#m3-ray-tracing-and-interior-light)).*

- [ ] **Fix refused shaders (`#1`, `#2`, `#11`, `#12`, `#288`, `#308`)**: Resolve the ~50 shader translation refusals (e.g., descriptor fields read as raw data, lane-mask joins, lockstep loops) so dropped draws, hair, and indoor lights actually render.
- [ ] **Fix broken 3D geometry (`#533`, `#534`, `#535`)**: Eliminate exploded character meshes, giant flat polygons, and stray detached triangles.
- [ ] **Fix black faces, swapped outfits & texture blackouts (`#230`, `#465`, `#489`, [outfit-notes.md](outfit-notes.md))**: Validate and default-enable the fixes for runtime GPU skin/garment bakes (`CopyTextureRegion` into dropped top mips, placed alias sharing, covered/evicted bindless bake sources).
- [ ] **Stabilize and enable ray tracing / bounced interior light (`#54`, `#329`, `#496`)**: Fix the BVH builder white-screen bug (`#329`) and load crashes (`#227`) so indirect interior lighting works by default.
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

- [ ] **Promote proven `--max-fps` & memory flags to built-in defaults**: [run-native.sh](../tools/macos/run-native.sh) currently toggles 51 performance/upscaler switches under `--max-fps` plus span-pruning/eviction/budget caps under `--low-memory`; audit each flag on real world runs and bake the safe winners directly into binary defaults.
- [ ] **Reliable launch-to-world flow ([status.md](status.md))**: Fix flaky menu-to-world transitions and stalled loads so normal boots reach gameplay consistently without scripted retries.
- [ ] **Eliminate long cold starts (`#19`)**: Keep shader/pipeline caches durable across updates or ship pre-warmed archives so first launch doesn't stall for minutes compiling pipelines.
- [ ] **Native macOS app polish (`#314`)**: Clean single-click `.app` bundle experience, proper Dock icon, clean audio/input defaults, and zero required CLI workarounds.
- [ ] **Multi-scene & automated soak verification ([M0](ROADMAP.md#m0-measurement-harness-and-a-trustworthy-main))**: Wire fixed camera benchmark paths (`#282`) across interior, daylight, and character scenes with automated picture/FPS/crash tracking.
