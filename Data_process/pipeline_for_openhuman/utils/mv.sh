#!/usr/bin/env bash
set -euo pipefail

SRC="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid-final"
DST="/mnt/cfs/shanhai/lihaoran/data/OpenHumanVid/OpenHumanVid/clips"

mkdir -p "$DST"

export DST
# -P 16 可调：并发度
find "$SRC" -type f -print0 | xargs -0 -n1 -P 64 -I{} bash -c '
  src="$1"
  base="$(basename -- "$src")"
  if [ -e "$DST/$base" ]; then
    hash="$(printf "%s" "$src" | sha1sum | cut -c1-8)"
    target="$DST/${hash}_${base}"
  else
    target="$DST/$base"
  fi
  mv "$src" "$target"
' _ {}

# 可选：把搬空后的空目录清理掉
find "$SRC" -type d -empty -delete
