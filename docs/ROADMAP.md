# Roadmap

The tracker holds the work; this file holds the order. Work is grouped in milestones M0 to M5, each with its issues, an order and an exit test. For a plain-English checklist of what is already landed vs remaining for a clean release build, see [release-checklist.md](release-checklist.md). Numbers for fps, crash rate and picture scores are written to [status.md](status.md) by `tools/macos/bench.sh`, and nowhere else. Every threshold marked "proposal" must be reset from the first baseline in `status.md`. M0 also sets the picture threshold used by M1 and M3 and names the baseline Mac used by M4; both are recorded in `status.md`. The house scene is the first bench scene; whether it serves as one of the three M0 scenes is decided in M0. Each milestone has an owner line; "unowned, wanted" means nobody is named yet.

Tracking issues hold no work of their own: #13 (M1), #23 (M4), #196 (M5). The rules for pull requests are in [CONTRIBUTING.md](../CONTRIBUTING.md).

## M0. Measurement harness and a trustworthy main

Owner: unowned, wanted. Everything else waits on this milestone.

- [#21](../../../issues/21) Pass trace writes no pictures when the folder is missing
- [#148](../../../issues/148) Flaky tests in local macOS runs
- [#208](../../../issues/208) Test for #195's GDS refusal and guarded-write lanes
- [#282](../../../issues/282) Scripted input for a fixed camera path
- [#297](../../../issues/297) Differential equivalence fuzzer over split-LDS programs
- [#411](../../../issues/411) dev does not compile baremetal-gpu's tests (repaired by #518)
- [#492](../../../issues/492) Traced import stubs clobber XMM0
- [#513](../../../issues/513) One typed switch registry
- [#561](../../../issues/561) GPU tests: the remaining inline skip sites
- [#562](../../../issues/562) Nightly GPU suite on one team Mac against main
- [#563](../../../issues/563) CI: the macOS checks required under their real names
- [#524](../../../issues/524) Audio: a switch to keep unattended runs off the speakers
- [#539](../../../issues/539) Run summary: fatal signals, timing lines and switch docs
- [#540](../../../issues/540) HDR decode in the target dump

Work: `bench.sh` v0; scripted input for a fixed camera path (#282); pass trace and target dump fixed (#21, #540); three scenes (prologue interior, exterior daylight, character close-up); a reference picture per scene kept outside the repository; running `tools/macos/nightly-gpu.sh` nightly on a named machine (unowned, wanted); a score per scene (proposal: SSIM on the tone-mapped frame plus mean colour error on the character mask).

Exit: `bench.sh` on 3 scenes x 3 runs fills `status.md` with fps, seconds to world, refusals, draws without a pipeline, crash or hang, and picture score; the run-to-run spread of each number is recorded; CI compiles all test targets and runs all tests that need no GPU; the nightly GPU suite is green on main three nights in a row; the switch policy check is on.

## M1. Picture correctness (direct light, geometry, characters)

Owner: unowned, wanted.

- [#1](../../../issues/1) Prologue interior is black: the light-list compute shaders are refused
- [#2](../../../issues/2) Cross-lane compute: a wave vote used as a branch is refused
- [#4](../../../issues/4) Depth twin textures: the lit world still needs the depth-twin switch off
- [#11](../../../issues/11) Shaders that read descriptor fields as numbers are refused
- [#12](../../../issues/12) Lane-mask joins and other wave64 lowering refusals
- [#13](../../../issues/13) Tracker: world draws with no pipeline (children #11, #12, #288)
- [#22](../../../issues/22) Textures the GPU writes and the title reads on the CPU
- [#67](../../../issues/67) Fine grain in interiors settles into the TAA history
- [#230](../../../issues/230) The same objects are textured in one run and black in another
- [#288](../../../issues/288) Lockstep: barriers in loops with an unproved trip count
- [#308](../../../issues/308) Refused-shader dispatch drops; character hair does not render
- [#397](../../../issues/397) Pipelines ignore AlphaToCoverageEnable
- [#465](../../../issues/465) A texture that inherits a shared copy is filed under the released owner's address
- [#476](../../../issues/476) The mesh conversion cache key misses the unaligned-typed-buffer switch
- [#489](../../../issues/489) After a CPU Unmap of a barrier-owned texture, zero levels are not uploaded
- [#533](../../../issues/533) Exploded character geometry and zeroed mesh data in the world
- [#534](../../../issues/534) Huge flat polygons with the ray-tracing builder on
- [#535](../../../issues/535) Stray detached triangles on walls and characters
- [#536](../../../issues/536) Descriptor entries are mirrored at submission instead of at recording *(landed behind `BAREMETAL_DESC_SITES=1` with lifted guard in `3d6158a7`; default flip pending live bench)*

Order: run-to-run flakes first (#230, #465, #489), because nothing can be scored against a picture that changes by itself; then the default flips (#4, and rule 5 of "Switches" in CONTRIBUTING.md); then refusals (#1, #2, #11, #12, #288, #476) and the geometry faults (#533, #534, #535, #536); then #308, #67, #397, #22.

Exit: with the default launcher command and no switches, the exterior and character scenes reach the picture threshold in 5 of 5 runs; black skin in 0 of 20 runs; no refused program is reached in the three scenes; draws without a pipeline under 0.1% (proposal; the baseline is in `status.md`). The interior scene is judged on G-buffer targets only until M3.

## M2. Stability

Owner: unowned, wanted.

- [#8](../../../issues/8) Metal runs out of GPU memory on 16 GB Macs after the menus
- [#9](../../../issues/9) World freezes about 2 minutes in: a job thread spins on a lookup for a freed object
- [#18](../../../issues/18) Metal's compiler service crashes on some world pipelines
- [#28](../../../issues/28) The title's Building pool fills up at low frame rates
- [#227](../../../issues/227) Runs crash during the world load: title pointers overwritten with floats
- [#366](../../../issues/366) Runs crash in the world after 7 to 24 minutes
- [#466](../../../issues/466) The fast recording path skips the #20 work caps
- [#477](../../../issues/477) Present drops an open render encoder when the pipeline fails
- [#478](../../../issues/478) The queue order event signals before the refused-fills blit
- [#484](../../../issues/484) A submission that never committed pays its fills on the CPU
- [#486](../../../issues/486) Queue or fence creation failure drops work with no log
- [#501](../../../issues/501) Depth-state allocation is unwrapped while encoding
- [#505](../../../issues/505) Mutation through shared references (soundness)
- [#529](../../../issues/529) GPU hangs and time-outs in the world
- [#530](../../../issues/530) A stop strands about 20 GB of GPU memory
- [#531](../../../issues/531) Crash at the intro mission prestream (check against #28 first)
- [#532](../../../issues/532) A refused submission loses its fence signals
- [#541](../../../issues/541) Stack-overflow fault ends the run with a silent exit 139
- [#542](../../../issues/542) AVX and AVX2 are reported on the Rosetta path
- [#528](../../../issues/528) Code-review findings waiting for a failing test (includes the three memory-safety claims; each gets a failing test or is dropped)

Exit: 10 of 10 scripted 30-minute world runs on a 16 GB Mac end without a crash, hang, GPU time-out or title breakpoint; after a stop, process memory is gone within 10 s (no stranded 20 GB); the nightly crash rate is in `status.md`.

## M3. Ray tracing and interior light

Owner: unowned, wanted.

- [#54](../../../issues/54) Interiors get no indirect light: the structure builder is off and the irradiance cache stays empty *(coherent BVH builder title memory [`BAREMETAL_BUILDER_COHERENT`](switches.md) landed in `e16c90c5` plus Metal acceleration-structure snapshot rebuild `bvh_metal.rs` `#878`; builder stays off by default until `#329` white-screen and live M3 GPU cost are verified)*
- [#329](../../../issues/329) The house scene can still turn white with the builder enabled
- [#496](../../../issues/496) Check the compacted-size read-back for overflows into title memory

Exit: the structure builder is on by default; the irradiance cache is non-empty (a counter in the run summary); the interior scene reaches the picture threshold in 5 of 5 runs; the house scene (the first bench scene; whether it serves as one of the three M0 scenes is decided in M0) never turns white in 20 runs; the compacted-size read-back is covered by a guard-page test; the fps cost of the builder is in `status.md`.

## M4. Performance

Owner: unowned, wanted. *(36 verified host/Metal/HLE speedups are now baked ON by default in Rust with `=0`/`=off` kill switches; `--max-fps` in `tools/macos/run-native.sh` adds `UPSCALER=8`, `SHADER_OPT=704`, `F16_DENORMAL_ADD`, `GRAPHICS_BUDGET_MS=25`, `DESC_SITES`, `PLAIN_READS`, `TEXTURE_OVER_MEMORY`, `QUICK_RUN`, `RENDER_FOLD_CLEARS`, `NATIVE_NO_APPNAP`, `AMBIENT_*`, keeping `SPAN_PRUNE` and `METAL_ENCODE_WORKER` off.)*

- [#19](../../../issues/19) The world takes minutes to appear, and every translator change makes the next run cold *(dead-lanes retry caching `#815`, binding-only pipeline keys `#821`, build-hash / warm-cache reuse, and `#605` priority pipeline compile queue landed; semantic translator DXIL changes still trigger clean rebuilds)*
- [#23](../../../issues/23) Tracker: measure where a frame goes, then speed it up *(150s live M5 Pro readings: `cpu_union ~72–109 ms` dominates `gpu_union ~49–58 ms`; turning off `BAREMETAL_SPAN_PRUNE` cut `refresh_spans` 62–75 ms -> 0.5–1.0 ms and turning off `BAREMETAL_METAL_ENCODE_WORKER` cut `backend` 84–107 ms -> 8 ms; `A4.1`, `A5.1`, `pass_trace`, `MEMWATCH`, and compute `root_title_buffers`/`root_heap_views` unknown-barrier fixes landed)*
- [#128](../../../issues/128) Texture sync under the host lock *(lock breakup, queue wait reduction, background encode/completion, off-lock texture bake prep, and baked-in default host speedups landed)*
- [#202](../../../issues/202) Command recording stalls under the lock *(off-lock recording, `A4.1`/`A5.1`, CB coalescing & compute barrier cuts landed)*
- [#280](../../../issues/280) Descriptor heap entries as 8-byte gpuResourceIDs *(Stage 1 view-indexed resource heap `BAREMETAL_HEAP_VIEW_INDEX=on|check` landed; Stage 2 shrinking `IRDescriptorTableEntry` from 24 bytes to 8 bytes remains blocked cleanly on Apple Metal Shader Converter lowering)*
- [#283](../../../issues/283) MetalFX for the output *(Spatial `8`, Temporal `9` / `9-check`, and `#877` frame-interpolation scaffold `BAREMETAL_METALFX_FRAME_INTERPOLATION` landed)*
- [#487](../../../issues/487) `one_rect_indices` checks index count against stack buffer before allocating *(landed in `8636e654`)*
- [#500](../../../issues/500) Zero-copy textures for linear single-mip textures *(`BAREMETAL_TEXTURE_OVER_MEMORY` covers linear 2D single-realized-mip textures across all uncompressed color formats including leading-mip-dropped trims; multi-mip linear buffer textures hit Metal's `_mtlValidateStrideTextureParameters` assertion and Xbox `_X`/`_T` tiled textures require detiling/blits via `BAREMETAL_TEXTURE_UPLOAD_RING`)*
- [#537](../../../issues/537) About 40k plain-store descriptor writes a frame *(`BAREMETAL_DESC_SITES` `#536`, `ENTRIES_PAGE_LIVE`, `POOL_MAP_SIGNATURE`, `NOTE_WRITTEN_MEMO`, `QUICK_BUFFER_CLEANUP`, `DESCRIPTOR_BATCH_SYNC`, `RAW_HEAP_PUBLISH` landed; `MIRROR_CACHE` bounded 2-way `named_cache` & fused span eviction landed)*
- [#745](../../../issues/745) Performance backlog tracks newly measured on M5 Pro *(landed `A4.1` `BAREMETAL_PACKET_PREP`, `A5.1` `BAREMETAL_FRAME_GENERATION_OVERLAP`, `C1.2` `BAREMETAL_MERGE_SAME_TARGETS`, `C3.1` `BAREMETAL_WAVE32_SAFE`, `C4.1` `BAREMETAL_PRIVATE_TARGETS`, `C5.1` `BAREMETAL_SIDE_QUEUE`, `#896` `BAREMETAL_DEPTH_CLEAR_SKIP_UNUSED_PLANE`, `#830` `BAREMETAL_PRESENT_PACING`, `#890` `pass_trace`, `#918`/`#919`/`#925`, and 36 baked-in safe Rust defaults)*

Candidate levers, closed into #23 until the frame budget shows their phase in the top five: #493, #494, #498, #502.

Order: a per-phase frame budget from the harness first; then the largest phase each week; #283 (MetalFX) last, since it hides cost instead of removing it.

Exit (proposal): world scene median 15 fps at native output without an upscaler and 30 fps with one, on the baseline Mac; cold start to world under 90 s, warm under 30 s; no M1 to M3 exit number regresses.

## M5. arm64 without Rosetta

Owner: unowned, wanted.

- [#196](../../../issues/196) Tracker: arm64 (no Rosetta), stability and memory *(L1 + per-site indirect inline cache `RT_IC`, extended stack-frame TSO cuts, `L2` `BAREMETAL_LIFT_HOST_LIB`, `L3` `BAREMETAL_LIFT_ABI_SPILL`, `L5` `BAREMETAL_LIFT_FPCR_AH`, `L7` `BAREMETAL_LIFT_FIXED_BASE`/`PGO`/`ORDER_FILE`, `#894` `BAREMETAL_LIFT_NEON_HELPERS`, `BAREMETAL_LIFT_HOST_CPU`, `D1.1` `BAREMETAL_LIFT_TSO`, lift store `#832`/`#895`, and `BAREMETAL_MEMWATCH` landed; existing lift directories need `tools/macos/lift-all.sh` rebuild; shared mutable `ldapr`/`stlr` stays ordered under `RT_TSO`)*
- [#543](../../../issues/543) arm64 recompiled path: open risks

No other issue yet; issues open when the harness runs on it.

Exit: on the recompiled path the harness matches the Rosetta path on picture score, passes the M2 exit, and fps is equal or better; then it becomes the default.

This work is in loader, recomp and rt, away from the GPU hot files, so one person can carry it beside M1 without conflicts.

## Not on the critical path

- [#26](../../../issues/26) Audio: reverb and convolution effects are silent
- [#314](../../../issues/314) macOS: give the running app a recognizable Dock icon (PR #448)
