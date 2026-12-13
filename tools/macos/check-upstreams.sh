#!/bin/bash
# Reports each upstream's tip and any translator/gpu files a local sister
# clone has that this tree lacks (port candidates), without fetching into
# this repo. Sister clones are looked for in ~/Games/GTA6-Ports.
set -uo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
ports="${GTA6_PORTS:-$HOME/Games/GTA6-Ports}"

tip() { git ls-remote "$1" HEAD 2>/dev/null | cut -f1; }

for pair in \
  "baremetal https://github.com/BareMetalVI/BareMetalVI.git" \
  "origin https://github.com/LakshanSivakumar/Native-Victory-macOS.git" \
  "WinMac https://github.com/sahib453/WinMac.git" \
  "MacBox https://github.com/srt54558/macbox-gdk.git" \
  "larp https://github.com/zzoko/larp-macos.git"
do
  set -- $pair
  echo "$1 $2 $(tip "$2")"
done

for d in WinMac macbox-gdk; do
  clone="$ports/$d"
  [ -d "$clone" ] || continue
  case "$d" in
    WinMac) theirs="$clone/crates/winmac-shader/src/emit" ;;
    *) theirs="$clone/crates/gdk-shader/src/emit" ;;
  esac
  [ -d "$theirs" ] || continue
  echo "== $d local $(git -C "$clone" rev-parse --short HEAD 2>/dev/null) (remote $(tip "$(git -C "$clone" remote get-url origin 2>/dev/null)")"
  echo "   emit files only upstream has:"
  comm -13 <(ls "$repo/crates/baremetal-shader/src/emit" | sed 's/_tests\.rs$//;s/\.rs$//' | sort -u) \
           <(ls "$theirs" | sed 's/_tests\.rs$//;s/\.rs$//' | sort -u) | sed 's/^/   /'
done
