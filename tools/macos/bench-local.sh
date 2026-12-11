#!/bin/bash
# One-command local benchmark: builds the arm64 host, runs one locked headless
# world run with frame-time tracing, and prints fps + cpu/gpu medians.
# Refuses to run while another big CPU user (VM, another game) is active,
# because those runs lie by ~2x (measured 2026-12-02). Pass --force to run anyway.
# Usage: tools/macos/bench-local.sh [--force] [--seconds N] [baseline.log]
set -uo pipefail
cd "$(dirname "$0")/../.."

force=0; seconds=180; baseline=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) force=1; shift ;;
    --seconds) seconds="$2"; shift 2 ;;
    --help|-h) sed -n '2,9p' "$0"; exit 0 ;;
    *) baseline="$1"; shift ;;
  esac
done

if (( force == 0 )); then
  busy=$(ps aux | awk '$3 > 100 && $11 !~ /baremetal/ {print $3, $11}' | head -n 3)
  if [[ -n "$busy" ]]; then
    echo "bench-local: another process is using >100% CPU, numbers would lie:" >&2
    echo "$busy" >&2
    echo "Quit it first, or pass --force." >&2
    exit 2
  fi
  swap_used=$(sysctl -n vm.swapusage | awk '{print $6}' | tr -d M)
  if [[ "${swap_used%.*}" -gt 6144 ]]; then
    echo "bench-local: system swap is ${swap_used} MiB (>6 GiB); reboot or free memory first, or pass --force." >&2
    exit 2
  fi
fi

export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
# The repo target/ is root-owned on this machine; build in the home build dir
# (run-native.sh resolves the binary through cargo metadata, which honours it).
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/leonida-local/build/nv-target}"
mkdir -p "$CARGO_TARGET_DIR"
nice -n 10 cargo build --release --offline -p baremetal -j 6 || exit 1

game="${BAREMETAL_GAME_DIR:-/Users/Shared/leonida/GTA6.Xbox.v1.0.2.1-CYBERLEEK}"
lifted="${BAREMETAL_LIFTED:-$HOME/leonida-local/lifted-opt-pgo}"
[[ -d "$lifted" ]] || { echo "bench-local: no lifted title at $lifted (run tools/macos/lift-all.sh first)" >&2; exit 2; }

export BAREMETAL_TRACE_FRAME_TIME=1
export BAREMETAL_SWAP_GROWTH_MB=8192
before=$(ls -dt runs/*/ 2>/dev/null | head -n 1)
/usr/bin/lockf -k /tmp/baremetal-game.lock nice -n 5 caffeinate -dims /bin/bash tools/macos/run-native.sh \
  --lifted "$lifted" --max-fps --low-memory --headless --mute --seconds "$seconds" "$game" | tail -n 5
log=$(ls -dt runs/*/ | head -n 1)
[[ "$log" != "$before" || -n "$before" ]] || true
log="${log}baremetal.log"
echo "bench-local: log $log"
tools/macos/run-summary.sh "$log" | sed -n '1,30p'
if [[ -n "$baseline" ]]; then
  echo "--- compare vs $baseline ---"
  tools/macos/run-summary.sh --compare "$baseline" "$log"
fi
python3 - "$log" <<'PY'
import re, statistics, sys, collections
txt = re.sub(r'\x1b\[[0-9;]*m', '', open(sys.argv[1], errors='ignore').read())
lines = [l for l in txt.splitlines() if 'frame time:' in l]
vals = collections.defaultdict(list)
for l in lines[-300:]:
    for k, v in re.findall(r'([a-z_]+)=([0-9.]+)', l):
        vals[k].append(float(v))
for k in ['wall', 'cpu_union', 'gpu_union', 'lock_held', 'hold_sync', 'hold_bake_scan',
          'hold_submit', 'execute', 'prep_sync_tables', 'remirror', 'refresh_spans',
          'texture_bake', 'hold_refresh_due', 'sync_named', 'drain_deferred']:
    if k in vals:
        print(f"{k}: median {statistics.median(vals[k]):.2f} ms (last {len(vals[k])} traced frames)")
PY
