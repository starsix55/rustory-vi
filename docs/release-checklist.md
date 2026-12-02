# Native Victory — Release Optimization & Bug Checklist

Plain-English tracker covering what is already done on `main` and everything left before this runs like a clean, fast, shippable macOS release (not just a test harness).

> **Related detailed docs:** [Roadmap](ROADMAP.md) · [Hang notes](hang-notes.md) · [Outfit & black-face notes](outfit-notes.md) · [Benchmark baseline](status.md) · [Recompiler notes](recompiler.md)

---

## Already Done (Foundation & First Lock Breakup)

- [x] **Native Apple Silicon binary (`--lifted`)**: Runs lifted ARM64 game code directly instead of Rosetta x86_64 emulation.
- [x] **Cut queue wait contention (`1f6fdfb4`)**: Moved command-list recording, render targets, clears, and `DREW` tracking off the global `TITLE` lock (`lock_wait` dropped ~4× in headless testing, from `234.9 ms/frame` in `ZeMCpK` down to `59.4 ms/frame` in `LOOfWm`).
- [x] **Texture upload ring, draw scan filter & per-frame sweep (`911ccc91`)**: Added streaming upload ring, `may_bake` filtering on command lists, and per-frame texture sweeping.
- [x] **Background Metal encoding & completion (`9acad01c`)**: Added the Metal encode worker and completion thread off `TITLE`, plus faster descriptor mirroring (`FxMap`/`FxSet`, in-place view decode, typed pending bitsets).
- [x] **Wired into `--max-fps` (`99ec5082`)**: All 5 new speedups enabled by `--max-fps` in [run-native.sh](../tools/macos/run-native.sh), verified with targeted & crate test suites (`baremetal-core`, `baremetal-metal`, `baremetal-gpu --lib`) and release build.

---

## 1. Performance Hogs Still Eating FPS

*Goal: Stop paying emulator overhead every frame so FPS is limited only by M5 Pro hardware, targeting [M4](ROADMAP.md#m4-performance) & [M5](ROADMAP.md#m5-arm64-without-rosetta).*

- [ ] **Measure current baseline after `9acad01c` / `99ec5082`**: Run one clean `--max-fps --low-memory` benchmark when ready to see the exact new `wall`, `lock_held`, `hold_submit`, and `hold_refresh_due` numbers with all 5 worker switches active.
- [ ] **Finish moving heavy work off `TITLE` (`hold_sync`, `hold_bake_scan`)**: Even after encoding and completion moved to background threads, memory mirroring (`hold_sync`: `27.3 ms/frame` in `LOOfWm`) and texture draw scanning (`hold_bake_scan`: `12.7 ms/frame` in `LOOfWm`) still grab the lock every frame.
- [ ] **Zero-copy / unified-memory textures (`#128`, `#500`, `#8`)**: Share Apple Silicon unified memory between CPU and GPU instead of keeping extra copies and constantly evicting/remaking textures under `--low-memory` to stay under the ~13.3 GB limit.
- [ ] **Stop re-walking tens of thousands of descriptors per frame (`#537`, `#280`)**: Replace full-table rescanning and burst re-mirroring with direct incremental updates / compact 8-byte GPU resource handles, eliminating multi-hundred-ms asset-load frame spikes.
- [ ] **Batch tiny GPU submissions & barrier gates**: Cut down from ~61 command buffers and thousands of barrier gates per frame (`LOOfWm`) so macOS driver overhead drops and the GPU stops idling (`47.6 ms` actual GPU work stretched over `79.6 ms` span).
- [ ] **Trim lifted ARM64 CPU overhead ([M5](ROADMAP.md#m5-arm64-without-rosetta))**: Remove unnecessary memory-ordering fences (`RT_TSO`) in safe single-threaded lifted code and speed up indirect calls/branches ([recompiler.md](recompiler.md)).
- [ ] **Lower actual GPU frame cost (`#283`)**: Wire true **Temporal MetalFX** (`MTLFXTemporalScaler`) into the game's render loop using depth + motion vectors (instead of basic upscaling) and clean up redundant GPU passes.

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

- [ ] **Promote proven `--max-fps` & memory flags to built-in defaults**: [run-native.sh](../tools/macos/run-native.sh) currently toggles 36 optimization flags under `--max-fps` plus eviction/budget caps under `--low-memory`; audit each flag on real world runs and bake the safe winners directly into binary defaults.
- [ ] **Reliable launch-to-world flow ([status.md](status.md))**: Fix flaky menu-to-world transitions and stalled loads so normal boots reach gameplay consistently without scripted retries.
- [ ] **Eliminate long cold starts (`#19`)**: Keep shader/pipeline caches durable across updates or ship pre-warmed archives so first launch doesn't stall for minutes compiling pipelines.
- [ ] **Native macOS app polish (`#314`)**: Clean single-click `.app` bundle experience, proper Dock icon, clean audio/input defaults, and zero required CLI workarounds.
- [ ] **Multi-scene & automated soak verification ([M0](ROADMAP.md#m0-measurement-harness-and-a-trustworthy-main))**: Wire fixed camera benchmark paths (`#282`) across interior, daylight, and character scenes with automated picture/FPS/crash tracking.
