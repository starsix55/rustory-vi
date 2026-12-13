# Status (numbers only)

Rows come from `tools/macos/bench.sh --rows`, which reads `tools/macos/run-summary.sh` output for each run log. Scene: the house scene, a saved profile copied fresh for every run and driven by a fixed key script (Enter at 35 s and 100 s). Each run is headless with the host's default switches, 280 seconds, 3 runs, console model series-s (the launcher fixes it). Machine: Mac17,8 (MacBook Pro, Apple M5 Pro), 48 GB. The runs went through the shared queue one at a time; the queue's launcher normally sets six non-default switches, so each was set back to its built-in default (empty or the equivalent value; the output size and upscaler switches log a harmless "expected" line when empty). Peak memory is the largest process footprint on the draw-count lines, sampled every 64 frames. The fps columns count only from the start of the world: the first draw-count report (one per 64 frames) whose draw count grew by at least 1000 since the previous report. Menus and loading draw 64 to 704 per report in these logs; the world draws tens of thousands. Median and p10 fps are taken from the run summary's frame-rate rows from that report on, and seconds to world is the time of that report since the first log line. A run that never gets there shows `no world`. The 1000 threshold was read off these three runs only. Date of the runs: 2026-11-30.

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 76c23fa63 | house | headless | no world | no world | no world | 27 | 0 (0.0%) | 0 | time limit | 12298 MB |
| 76c23fa63 | house | headless | 2.5 | 1.8 | 224.6 | 90 | 27912 (2.0%) | 0 | time limit | 15676 MB |
| 76c23fa63 | house | headless | 4.7 | 3.5 | 168.8 | 88 | 23790 (1.8%) | 0 | watchdog/kill line | 15790 MB |

spread: median fps 2.5-4.7

Run 3 ended on a watchdog/kill line: it is a failed run, not only a column value. Run 1 took a different path: it never reached the world (its draw count stayed at menu level, 64 to 704 per report, to the end), so its fps columns are `no world`. With three runs that disagree this much (one without a world, two with 2.5 and 4.7 median fps, one of them failed), this baseline is a first reading, not yet a stable reference to compare pull requests against.

## Native ARM64 (`--lifted`) + `--max-fps` Comparison (2026-12-02 / 2026-12-03)

Rows below come from `tools/macos/bench.sh --rows world headless ...` on the same machine (`MacBook Pro, Apple M5 Pro, 24 GB`, `macOS 27.3`), `--console series-s`, `--seconds 180`, warm shader/Metal archives, `BAREMETAL_UPSCALER=8`, `BAREMETAL_DESC_SITES=1`, and clean post-reboot memory (`1.3–4.8 GB` system swap; pre-reboot runs under `19–21 GB` swap ran ~45% slower at `5.5–5.7` median FPS).

Configs in order below:
1. Base `--lifted --max-fps` (`20261202-223346-Vc5PmJ`, `BAREMETAL_TRACE_FRAME_TIME` unset)
2. `--lifted` + all 6 static `BAREMETAL_LIFT_*` flags (`FIXED_BASE`, `HOST_CPU`, `FPCR_AH`, `NEON_HELPERS`, `ABI_SPILL`, `HOST_LIB`, `20261202-224001-Vwrc6t`, raw)
3. Same 6 static `BAREMETAL_LIFT_*` control run (`20261203-001745-wkqUp0`, `1.4 GB` swap, raw)
4. **Best raw:** `lifted-opt` + `BAREMETAL_LIFT_PGO` (`world.profdata` from 420s world capture) + `BAREMETAL_LIFT_ORDER_FILE` (top 50 hot symbols / 25 units, `20261203-001337-ZALWFk`, raw)
5. Same `lifted-opt-pgo` with `BAREMETAL_TRACE_FRAME_TIME=1` (`20261203-002047-Oc2Mh6`: `cpu_union=81.95 ms`, `gpu_union=42.7 ms`, `lock_held=80.05 ms`)

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| f58cdb57 | world | headless | 9.1 | 4.0 | 83.0 | 12 | 6203 (0.3%) | 0 | time limit | 13929 MB |
| f58cdb57 | world | headless | 10.4 | 6.6 | 71.2 | 12 | 7686 (0.3%) | 0 | time limit | 14187 MB |
| f58cdb57 | world | headless | 11.6 | 9.1 | 74.2 | 14 | 9353 (0.3%) | 0 | time limit | 14311 MB |
| f58cdb57 | world | headless | 12.3 | 8.4 | 80.6 | 12 | 9098 (0.3%) | 0 | time limit | 14402 MB |
| f58cdb57 | world | headless | 11.5 | 7.5 | 72.5 | 12 | 9283 (0.3%) | 0 | time limit | 14352 MB |

spread: median fps 9.1-12.3

*Traced runs (`BAREMETAL_TRACE_FRAME_TIME=1`): base `--lifted` (`20261202-223034-lXzXsP`) scored `7.4` median / `6.0` p10 (`cpu_union=114.0 ms`, `gpu_union=48.0 ms`); static `lifted-opt` (`20261202-223649-zzHcW4`) scored `8.1` / `4.8` (`cpu_union=108.7 ms`, `gpu_union=47.9 ms`); warm `BAREMETAL_WAVE32_SAFE=proved` on base under heavy swap (`20261202-212331-1iHTHR`) scored `6.5` / `5.5` (`cpu_union=134.4 ms`, `gpu_union=55.9 ms` vs `5.5` / `72.7 ms` baseline in the same swap state). Caveat: `BAREMETAL_LIFT_FIXED_BASE=1` hit intermittent macOS ASLR collisions at `0x140000000` (`exit code 1`) on ~half of cold spawns; omitting `FIXED_BASE` keeps 100% single-try boots.*

## GPU/Host Lock Shrinking, Compute Budget, and Memory Guard Fixes (2026-12-03)

Follow-up fixes on `--lifted` (`lifted-opt-pgo`, `--console series-s`, `--max-fps`, no `--low-memory`, `BAREMETAL_TRACE_FRAME_TIME=1`):

- **Safe memory without `--low-memory` (`BAREMETAL_COLD_HEAP_EVICT=auto`):** Pressure-gating cold heap eviction off Metal's working-set ratio keeps post-diner streaming peak `alloc_mib` at `12,386–13,070 MiB` cleanly below the `13,639 MiB` guard ceiling (`exit code 143`, zero OOM kills).
- **Compute pipeline compile stalls (`--max-fps`):** `BAREMETAL_COMPUTE_BUDGET_MS=25` now caps post-frame-300 compute pipeline compile waits on the first timeout and publishes `PutOff` pipelines per frame to avoid `HoldList` re-materialization loops (`hold_list: 244.7 -> 0.0 ms`).
- **Host descriptor & lock shrinking (`CACHE_LIMIT = 32768`, lock-free `descriptor::with_record` / `is_resource_view_record`, unified single-pass `descriptors::classify_view`, lock/clone reduction in `textures/bake`):**
  - On the live post-diner save (`~/.cache/baremetal/data`, 150s headless), median performance improved from `2.49 FPS` (`1.42 p10`, `wall=401.5 ms`, `lock_held=371.4 ms`, `BbtSlE`) -> `5.76 FPS` (`wall=173.6 ms`, `c6Fu6j`) -> **`9.12 FPS` (`5.66 p10`, `wall=109.7 ms`, `lock_held=97.1 ms`, `remirror=19.9 ms`, `drain_deferred=9.0 ms`, `562` world frames, `d7D9gz`)** — and `-43.0 ms/frame` (`173.6 -> 130.6 ms`) in the matched first 103 world frames vs `c6Fu6j`.
  - On the `1280x720` world benchmark (`43AMjD`), matched 504-frame `hold_refresh_due` dropped `11.4 -> 3.65 ms`, `total_evictions` dropped `31,325 -> 19,255` (`texture_reuploads` median `3 -> 0`), and `max wall` dropped `916.8 -> 555.8 ms` (`10.71 FPS` traced). Adding `FRAME_GENERATION_OVERLAP=1`, `MERGE_SAME_TARGETS=1`, `PRIVATE_TARGETS=256`, and `BAKE_RESCAN_AGE=4` (`OlxDjX`, `10.67 FPS`, `wall=93.7 vs 93.25 ms`) showed zero net gain (`cpu_union=84.2 vs 84.5 ms`), so those switches remain opt-in.

## Local from-boot bench after pipeline-archive warm-up (2026-12-10)

`tools/macos/bench-local.sh --seconds 420` (`20261210-003943-j2QGmF`): `--lifted` (`lifted-opt-pgo`, one ASLR fixed-base retry), `--console series-s`, `--max-fps --low-memory`, `BAREMETAL_TRACE_FRAME_TIME=1`, clean memory (3 GiB swap, no VM). First frame at +7.3 s (archives hit 1130/1130); intro/menus at the 30 fps cap to +77 s; world-entry stall to +112 s (1,820 first binds at frame 1928); steady world blocks 8.1–9.6 fps, last blocks 10.4–10.8 fps; ended by `--seconds` (`exit 143`, no GPU errors, peak `alloc_mib=12173`). Last-300-traced-frame medians (world): `wall=93.7 ms`, `cpu_union=73.4 ms`, `gpu_union=31.6 ms`, `lock_held=72.7 ms`, `execute=51.2 ms` (`prep_sync_tables=23.1`, `remirror=22.7`, `refresh_spans=8.6`), `hold_submit=40.9 ms`, `texture_bake=24.2 ms`, `hold_sync=11.3 ms`. Scene is the from-boot intro world, not the post-diner save, so do not compare directly with the 2026-12-02 rows above. Same-session notes: a translator change cold-starts every Metal pipeline archive (~21 min of `compute before title` at 2–3 compile workers on this 5-performance-core Mac); `BAREMETAL_NATIVE_F16=1` in `--max-fps` caused the same cold start with no measured gain, so it stays opt-in.

## Local bench-local (lifted) baseline refresh (2026-12-12)

`tools/macos/bench-local.sh --force --seconds 280` (log `20261212-202946-nWxUdf`): `--lifted` (`lifted-opt-pgo`), `--console series-s`, `--max-fps --low-memory`, `BAREMETAL_TRACE_FRAME_TIME=1`, cold pipeline archives after a day of rebuilds (first frame at +113.3 s; system swap ~6 GiB at start). Row via `bench.sh --rows house headless` on the same log (commit reads `unknown`: the log header's commit stamp does not know the fork commit; code is fork tip `2bb86bfb` + TEMP-removal `1c433edd`):

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| unknown | house | headless | 4.9 | 4.5 | 213.5 | 86 | 14303 (1.8%) | 0 | time limit | 15822 MB |

Last-300-traced-frame medians: `wall=178.65 ms`, `cpu_union=151.50 ms`, `gpu_union=61.00 ms`, `lock_held=147.60 ms`, `execute=87.15 ms`, `prep_sync_tables=34.75 ms`, `remirror=34.30 ms`, `texture_bake=28.65 ms`, `hold_submit=59.60 ms`. Slower than the 2026-12-10 warm-archive section above, consistent with cold archives + swap pressure rather than a code regression; re-run warm before comparing. Rosetta `bench.sh house` on the same day never presented (cold x86 archives, 0 frames in 280 s x3) - the lifted bench-local path is the practical harness on this machine.

## Warm baseline refresh, three scenes (2026-12-12 evening)

House/prologue rows via `bench.sh --rows` on lifted logs (commit `3fd3d4b5` in both logs' headers; the earlier cold row above read `unknown` because that binary predated the commit stamp):

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 3fd3d4b5 | house | headless | 4.5 | 4.0 | 97.5 | 87 | 24320 (2.1%) | 0 | watchdog/kill line | 15652 MB |
| 3fd3d4b5 | prologue | headless | 30.0 | 29.7 | 212.6 | 0 | 0 (0.0%) | 0 | time limit | 7478 MB |

House: `bench-local.sh --force --seconds 280` attempt 2 (attempt 1 died on the lifted ASLR attach flake, 0 frames). Warm archives this time: world at 97.5 s vs 213.5 s cold above. Traced medians: `wall=164.00 ms`, `cpu_union=141.10 ms`, `gpu_union=46.50 ms`, `lock_held=141.00 ms`, `execute=88.45 ms`. Still well below the 2026-12-10 warm section (8-10 fps world blocks, wall 93.7 ms): swap was ~7 GiB used at start (forced run), so treat as a lower bound, not a regression signal. Refused count (87) is in the same range as every baseline since Nov (86-90).

Prologue: fresh-save profile (`~/leonida-local/bench-profiles/prologue`, storage only + empty saves), lifted capture 300 s. Caveat: the 30.0 fps median is the menu/title 30 fps cap, not world fps - the draw-count "world" threshold crossed at 212.6 s during the title/loading sequence, so this row measures boot-to-title throughput (0 refused, peak 7478 MB), not world performance. A prologue *interior* world row needs a longer timeline or a later save checkpoint.

Character close-up picture score: no comparable frame in the 2026-12-12 evening capture (bufcap117 timeline reached only title cards by 183 s under dump overhead; best skin-score frames are title art). Reference frame stays at `bench-profiles/closeup/reference.ppm` (bufcap114 t72_134); score future close-up frames with `picture-score.py --mask skin` when the timeline lands one.

## Warm house re-run (2026-12-13, retry of the cold row above)

Same `bench-local.sh --force --seconds 280` (attempt 2; attempt 1 died on the lifted ASLR attach flake, 0 frames - wrap bench-local in retries on this machine). Archives warm this time: world threshold at 97.5 s (vs 213.5 s cold above).

| commit | scene | mode | median fps | p10 fps | seconds to world | refused programs | draws without a pipeline | GPU errors | ended | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 3fd3d4b5 | house | headless | 4.5 | 4.0 | 97.5 | 87 | 24320 (2.1%) | 0 | watchdog/kill line | 15652 MB |

Traced medians (last 300 frames): `wall=164.00 ms`, `cpu_union=141.10 ms`, `gpu_union=46.50 ms`, `lock_held=141.00 ms`, `execute=88.45 ms`, `prep_sync_tables=33.85 ms`, `remirror=33.55 ms`. Still below the 2026-12-10 warm section (wall 93.7 ms): that run had clean post-reboot memory; this session ran days of shader rebuilds and captures, swap was ~7 GiB at start (forced). Treat the pair (213.5 s cold / 97.5 s warm world-entry) as the archive-warmth spread on this machine, not a code delta.
