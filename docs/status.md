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
