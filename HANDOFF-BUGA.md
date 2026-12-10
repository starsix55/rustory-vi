# Handoff: Bug A (visual cliffs) + FPS state — 2026-12-10

Read this first. Everything below was verified by running things, not assumed.
Repo: `/Users/Shared/leonida/experiments/native-victory` (Rustory VI, branch `main`).
Remote `rustory-vi` = github.com/starsix55/rustory-vi (user's fork). Latest push: see git log.
The `.git` dir is root-owned with sticky bit: normal `git add/commit` FAILS ("unable to write
new index file"). Workaround used successfully:
`GIT_INDEX_FILE=/Users/molly/native-victory-index git -c safe.directory=<repo> -C <repo> add/write-tree/commit-tree`, then `git push rustory-vi <sha>:main`.
Permanent fix (user must run): `sudo chown -R molly <repo>/.git`, then fetch + `reset --hard rustory-vi/main` (safe: everything is pushed).

## The two open issues (user priority: visuals first, then FPS)

### Bug A — hard light/dark cliffs + black craters in diffuse lighting
- Visible on Lucia's face/jaw/neck/hoodie and walls in world gameplay. Confirmed in captures:
  - Dec 6 `snap_flow_114` (scratch): diffuse irradiance target (mrt1 f10/f42 family) drops 20-100x
    at crater pixels across ALL deferred materials (d68f face 0x15, 2ee4 hoodie 0x13, 50ff walls 0x02),
    mrt0 drops with it. All G-buffer/GI inputs smooth at those pixels (previous agent verified).
  - Dec 8 `targets_154` (y8LX6o run): MRT0 (71125d f10) cliff at cheek x~465/y235, albedo+normals
    (incl. alpha-decoded oct normals) smooth across it. Lighting ratio drops ~40% in one pixel.
  - Screenshots: `scratch/bug_a_id_155.png` (ID mode: horizontal black cut at jaw y~770),
    `bug_a_normal_155.png`, `targets_154/t50_155_71125d0000_f10.ppm` (HDR lighting buffer).
- Bugs B/C/8x8 were claimed fixed Dec 6 (in tree, screenshot-verified then by previous agent):
  `docs/status.md`, previous agent's compaction summary in the Antigravity export
  (`/Users/molly/Desktop/Antigravity-Export-20261209-230707/conversation.md`, search "RESUMING MY OWN TASK").

### FPS — measured 2026-12-10 (`runs/20261210-003943-j2QGmF`, recorded in docs/status.md)
- World steady 9.0-9.6 fps blocks (from-boot intro scene, NOT post-diner save; don't compare to Dec 2 rows).
- wall median 93.7ms, cpu_union 73.4ms, gpu_union 31.6ms, lock_held 72.7ms.
- execute 51.2ms = prep_sync_tables 23.1 + remirror 22.7 + refresh_spans 8.6.
  hold_submit 40.9, texture_bake 24.2, hold_sync 11.3. GPU has ~30fps headroom; CPU-bound.
- Next FPS fix (after visuals): descriptor rescan in packet_prep/mirror path; MacBox has
  `sync_fast`/`census_fast` equivalents in `/Users/molly/Downloads/macbox-gdk/crates/gdk-gpu/src/descriptor/host/`.

## Proven / eliminated (do not re-investigate)

- Normal decode (octahedral unpack + fold + normalize in d68f): FINE.
  Peeled via DEBUG_PS peeks in probe rig: len^2/rsq/nz finite and correct at bad pixels.
  Real-frame decoded normals (incl. alpha) smooth across cliff (verified in python from t46 dumps).
- `v_cmp_class_f32` lowering: correct (semantics_tests model + code read).
- `s_bfe_u32` loop-bound extract: correct (width bits 16-22, offset bits 0-4).
- Light buffers / cluster texture / sun texture feeding rig: NaN count INVARIANT to zeroing
  each one (21909 px every time). They are not the NaN source in rig.
- Rig NaN is an ARTIFACT: with same-frame real G-buffers the rig still NaNs 21909 px where the
  real MRT0 is smooth mid-tones. Rig GI textures (tex_gi0/1/2, tex_gi_arr slot72) are ZERO-filled
  and bent/GI inputs are mismatched frames. Do not trust rig NaN/cliff locations from mixed-frame feeds.
- The "t56 shadow mask" from Dec 8 analysis is WRONG: that target (f42) is MRT1 diffuse
  irradiance packed RGB9E5; its dump grey is float-reinterpretation of packed bits. Ignore mask theories.
- MacBox (`/Users/molly/Downloads/macbox-gdk`, may be deleted by then) has the same bug OPEN
  (their Issue #38, per Dec 8 research). No upstream fix to copy. Their translator REFUSES d68f
  under run.sh defaults in `translate --cache` (reason not captured).

## Infrastructure built (all pushed, temp/probe code marked TEMP)

- `BAREMETAL_DUMP_BUFFERS=<dir>` hook in glue.rs `dump_targets` + host.rs accessors
  (`buffer_ranges`, `descriptor_map`, `last_d68f_tables`, trace_draw/DayDraw recording for
  pipeline name containing `d68f20375c91c971`): dumps registered SRV buffers (buf_<key>_<addr>_<len>.bin),
  descriptor_map.txt (heap_start entry key memory record12), d68f_tables.txt (root bases),
  inline-view windows (view_s<slot>_<entry>_<addr>_<len>.bin, CONSTANT exact / PLACED mapped_len<=4MiB
  via read_mapped_direct), s1 textures (tex_s1_<slot>_<key>_<w>x<h>x<layers>.bin).
  WARNING: s0 texture dump loop was REMOVED (segfaulted at slot 50: texture_info derefs
  unchecked This; guard with `crate::resource::is_resource` still crashed via read_texture on
  GI array/others). GI textures (s0 slots 50/57/72/126) are NOT dumped yet.
- `crates/baremetal-gpu/src/native/bug_a_probe.rs`: offline GPU replay rig (Rig + tests
  `bug_a_sweep_all`, `bug_a_debug_nan`, `bug_a_real_buffers`). Preliminarily useful only with
  SAME-FRAME inputs; snap_flow_114-consistent config reproduced cliffs Dec 7 (previous agent).
- DEBUG_PS peek/force/list probe in lower.rs (pre-existing from previous agent): env
  `BAREMETAL_DEBUG_PS="len=<code_len>;peek:<slots>@r|w:<hexoff>:v<reg>"`. Peeks inside the
  light-loop block (0x5edc/0x5ec4) CRASH the Metal compiler (XPC) — use straight-line peeks.
- Offline container extractor: `/private/var/folders/q8/vh18z1h10cgd1j5lr_y2m43w0000gn/T/opencode/extract/`
  (path deps on baremetal-game/shader): rebuilds FSPG containers from shaders.rpf pack
  (variant: container_with_inputs with ps_input/ps_user_sgprs from Graphics.packet) matching
  blake3 hash. Extracted d68f/ba66/2ee4/524e containers there (*.bin). Needed after cache purges.

## Captured data on disk (may be purged — regenerate with hook if gone)

- `.../opencode/bufcap6/`: full same-frame set at 140s dump (targets + buffers/ + descriptor_map).
  mrt0 = t82_140_71125d0000_f10.ppm; G0 = t63_140_843b9e0000.ppm+alpha; G1 t14_140, G2 t26_140,
  albedo t13_140 (addrs stable across dump times); bent candidate t36_140_8465c60000_f24.ppm;
  cluster tex_s1_10_20082395140_107x60_13.bin; sun tex_s1_9_2009ace9ba0_427x240_1.bin.
  d68f tables that run: slot0 heap 7876590000 idx 0x50190, slot1 idx 0x10b5fb.
- `.../opencode/bufcap3/`: diner scene targets 90-120s (mrt0 t80_120_71125d0000_f10.ppm).
- Scratch (previous agent): `~/.gemini/antigravity/brain/ab64b87f.../scratch/snap_flow_114/`
  (KEPT — Dec 6 frame, rig's original matched inputs), `scratch/bug_a/` (*.sp3 disassemblies,
  d68f .dxil/.ll/.air.ll), `scratch/targets_154/` was DELETED in cleanup (regenerable via
  BAREMETAL_DUMP_TARGETS run like y8LX6o).
- Sentinel-filled buffers found in dumps: 48B views all canonical NaN (0x7fc00000),
  one 64KB buffer all 0xFF (slots 9706/9707 in bufcap3 run) — game's empty-entry fill.

## Environment gotchas (learned the hard way)

- macOS PURGES ~/.cache/baremetal/cache under disk pressure (happened twice at ~98% full).
  Shader containers/translations/Metal archives all regenerate: containers via extractor or a
  run; translations ~2min; Metal pipeline archives ~21min cold (compute-before-title).
  Keep disk >10% free. Free space was cleaned to ~76GB on 2026-12-10.
- `--lifted lifted-opt-pgo` fails ~50% of spawns (fixed-base ASLR collision, exit 1
  "cannot attach ... relift without FIXED_BASE"). Just retry the run.
- Shader cache key = blake3(translator SOURCE_HASH + switches env). ANY translator edit or
  cache-key switch (e.g. NATIVE_F16) cold-starts everything. NATIVE_F16 was removed from
  --max-fps preset for this reason (no measured gain). FG (MetalFX frame interpolation) is
  scaffolding-only in ours (FrameInterpolator never wired into present) and user does NOT want it.
- Build: `CARGO_TARGET_DIR=$HOME/leonida-local/build/nv-target` (repo target/ is root-owned,
  link fails there). Toolchain PATH via rustup 1.98.1 sysroot (see AGENTS.md).
- MSC dylib: `/Users/molly/leonida-local/runtime/msc4-apple/.../libmetalirconverter.dylib`
  (env BAREMETAL_MSC_DYLIB; run-native auto-discovers under ~/leonida-local).
- Game runs: one at a time under `/usr/bin/lockf -k /tmp/baremetal-game.lock`, nice -n 5,
  caffeinate -dims, BAREMETAL_SWAP_GROWTH_MB=8192. Bench: `tools/macos/bench-local.sh`
  (refuses if another >100% CPU process or swap >6GiB; --force overrides).
  Benchmarks while UTM VM/Fortnite active lie ~2x. Swap >6GiB also depresses ~2x.
- Dump timing: dump_targets clock starts at first present; scripted keys (default
  BAREMETAL_KEYS Enter seq in run-native) change intro pacing vs natural. For Lucia closeup
  reproducibility either disable keys (BAREMETAL_KEYS= empty) or accept scene drift.

## Exact next steps (in order)

1. Dump GI textures (s0 slots 50/57/126 Rgb9e5 2D + slot72 array) safely:
   hook must NOT use texture_info/read_texture unchecked (segfaults at slot50).
   Safer: read via texture's title memory (info.memory) is tiled — needs detile;
   or guard read_texture by format-support check + single dump only (not every-10s)
   to avoid pool-unmap races. Alternative: dump_targets already writes GI textures
   IF they appear in stats (compute-written SRVs don't) — check _f67 dumps first.
2. Rig replay with EVERYTHING from one frame (snap_flow_114-consistent rig config from
   previous agent, or bufcap6-consistent: G-buffers+bent+GI+cluster+light buffers from
   the same dump), compare rig c0 vs real MRT0 (tonemap-inverted) per-pixel;
   bisect loop registers with peeks that don't crash MSC (straight-line points worked:
   0x219 v37 rsq path, 0x6394/63a0/63ac/63b0 GI accumulators, 0x5f98 v30, 0x657c v24 —
   all finite in probe; loop-internal peeks at 0x5edc crash MSC).
3. Fix pinpointed instruction in baremetal-shader lower.rs (or host mirroring if data
   is corrupted host-side), add regression test (rig test asserting no NaN/cliff at
   known bad pixels with same-frame inputs), verify with a capture screenshot run.
4. Cleanup ALL temp probes: bug_a_probe.rs (+mod decl), DEBUG_PS peek/force/list edits
   in lower.rs (5 spots, see previous agent summary in export), DUMP_BUFFERS hook +
   accessors in glue.rs/host.rs, shader_cache/archive temp shortcuts from Dec 8.
   Rebuild + full relevant tests (`tools/macos/verify.sh full` or per-crate).
5. FPS: descriptor rescan (prep_sync_tables/remirror ~46ms) — port macbox sync_fast
   ideas into packet_prep_remirror/mirror_cache path; bench after each change.

## Git state

- Remote main latest = the commit that added this file (check `git log` via
  `git -c safe.directory=<repo> -C <repo> log --oneline -5` with alternate index if needed).
- Working tree has the temp probe code committed in several "temp bug_a probe:" commits.
- docs/status.md has FPS bench rows; docs/ROADMAP.md has ranked issues.

## Addendum 2026-12-10 (later): MSC sample-NaN-to-zero landed, test inconclusive

- Pushed `222f0c53` + `6391a614`: `CompatMode` now always sets `SAMPLE_NAN_TO_ZERO`
  (bit 32, `1<<5`) in Legacy/GraphicsSafe/Extended (was: never in Legacy, only
  pre-Apple10 in gfx/extended). Cache keys bumped: library `msc-*-nan0-v2`,
  archive `legacy-nan0-v2`/`gfx-nan0-v2`/`1-nan0-v2`. Also fixed
  `archive_switch_value` to contribute the MSC_COMPAT key even when unset
  (absent == explicit "off", both != pre-fix archives). Tests:
  `extended_compat_flags_exclude_force_texture_array_and_change_cache_keys`,
  `archive_prefix_isolates_shader_variants_and_archive_files_separates_them` pass.
  This ports MacBox GDK PR #110's core change. PR #110's bias-as-gradients half
  is already off on native here (`bias_as_gradients()` = under_wine only).
- MacBox PR #106 (bounds checks for irradiance compute shaders): already covered —
  `Binding::layout()` sets `bounds_checked: true` whenever a shader has views/memory,
  which irradiance shaders do. Only no-argument shaders get `layout=None`/no BOUNDS_CHECK.
- MacBox PR #41 (RTAS descriptors): not applicable — our translator has no
  ray-tracing intrinsics; none of the 22 dumped `*.sp3` shaders use
  TraceRay/RayQuery/AccelerationStructure. MacBox's HW-RT path does not exist here.
- Real-capture A/B of bit 32 was INCONCLUSIVE due to scene non-determinism:
  scripted Enter keys are wall-clock from input start (`gameinput.rs` SCRIPT
  Instant) and the cutscene advances per present, so warm/cold runs traverse
  different scenes. `tools/macos` capture script used:
  `.../T/opencode/bug_a_capture.sh <out> <dump_spec e.g. 140 or 60,10> <total_secs>`
  (success = `*125d0000_f10.ppm` exists; lifted base changes per run).
  - `bufcap10` (bit32 on): MRT0 cliff4x=163 vs baseline 128, but scene differs
    (72% pixels differ; 2074 presents by dump vs ~1400 baseline).
  - `bufcap11` burst (bit32 on): best scene match to bufcap6 t82 still diff=39/255.
    Final-frame (1280x720 `t32_90_168690000.ppm`) Lucia orange-jumpsuit closeup
    shows a bright hard halo along jaw/cheek/neck with face dark vs lit suit —
    possibly still Bug A, possibly legit rim. No pre-fix frame of the same shot
    exists in bufcap6 (its 90-140s dumps are the diner). PNGs viewed via read tool.
  - `bufcap9` deleted (all-zero dump: fired after a 152s compile stall on an
    incomplete frame). Cold-cache runs exit code 3 (run guard) during long
    mid-frame shader translations; cache persists across retries.
- Cliff metric script (reusable): `.../T/opencode/analyze_cliffs.py file.ppm...`
  (cliff4x/cliff1.8x neighbour-ratio counts on tonemapped MRT0; baseline
  bufcap6 t82_140 = 128 / 13925).
- Next: either (a) present-count-based dumps + KEYS_FILE live keys for a true
  same-scene A/B, or (b) safe GI texture capture (step 1 above) + same-frame rig.
  The uncommitted glue.rs s0 loop (58 lines, in working tree only) still segfaults
  captures when BAREMETAL_DUMP_BUFFERS is set; without that env var it never runs.

## Addendum 2026-12-10 (later 2): GI textures captured; rig still unfaithful; in-game peeks smooth

- s0 dump loop rewritten safe (working tree only, uncommitted at write time):
  info from host registry (`info_of`) or `title_desc`, never `texture_info` on the
  stamp key. Slots 50/57/126 are PLACED views (hash keys, PLACED records):
  resolved host textures by PLACED-record address via `at_memory`/`copies_of`.
  All three are console fmt42 = R32Uint 853x480 (packed Rgb9e5-in-u32, MRT1-style),
  NOT Rgb9e5Float textures. Contents finite, NO NaN texels, no 0x7fc00000 sentinels
  (slot126 ~const 0.56 irradiance-like with face detail, slot57 sparse window light,
  slot50 96% zero). Sampled-NaN bit32 is therefore NOT Bug A's cause for these.
- Slot 72 (real key): dxgi10 128x128x7 (rig previously guessed 64x64). Readback as
  Ring16Float gives huge structured values (~±1000, per-slice sign patterns) - likely
  SH coefficients in HDR units or a different interpretation; rig now uses 128x128.
- Depth slots 54/110 (dxgi19, shared key): host D32FloatS8 readback needs 8 B/texel
  (transfer_fits rejects 4 B/texel, left zeros); dump now reads 8 B/texel and compacts
  to packed f32 depth (bufcap17: range 0..1, mean 0.044, sky=0). Cluster s1.10 dump
  bpp was size-derived (5 B/texel garbage); now format-derived (4 B/texel) but content
  reads all-zero at dump time in bufcap17.
- Rig (`bug_a_same_frame`, bufcap15/16/17 same-frame): NaN/inf gated by slot158
  texture only (zeroing it -> 0 bad px; every other zeroing invariant). Real depth
  made it worse (3413 -> 68523 NaN px; zero depth 4401; constant 0.5 depth 3413).
  CBVs fed real (per-slot pool blocks; c173/c176 have no view dumps) - no change.
  Rig formats fixed: GI array 128x128, GI tex R32Uint/fmt42. Still NOT faithful -
  some other input (depth reconstruction path / CBV layout / root constants) wrong.
- In-game DEBUG_PS peek run (bufcap18, burst 60..390s, warm cache):
  `peek:0@r:1f54:v41,1@r:673c:v74,2@r:6740:v60,3@r:6744:v139` (d68f len=27456 default).
  90s frame = Lucia prison-yard close-up (same as bufcap11) with bright jaw/neck
  halo. Peeked v41/v74/v60 at jaw pixels are smooth (no discontinuity at 10px steps;
  spikes only at silhouette edges). Halo spikes in ALL accumulators (rim-like).
  Dec6 snap_flow craters (dark drops at face y190 x564-565, hoodie y340) with all
  inputs smooth remain the best target - reproduce diner close-up in-game and peek
  v41 + accumulators at crater coords; also previous agent's leads: branch at
  0x1f58 (`v_cmpx_lt 0,v41; s_cbranch_execz`), GBuffer writer compute 4359f972
  (84956b.r 63/64 + 127/128 bit patterns), force:1f58=0 brightened rig pixels 5.5x.
  Full Dec6 analysis: Antigravity export conversation.md ~line 1314500 ("RESUMING MY OWN TASK").
