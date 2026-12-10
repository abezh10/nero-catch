#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"   # project root (override with NERO_ROOT)
# GPU memory in use, running training processes, and the last eval of every run whose log changed in the last 24 h.
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
pgrep -af 'python.*train' || echo "no training processes"
for f in $(find runs/rl -mindepth 2 -maxdepth 2 -name train.log -mmin -1440 | sort); do
  run=$(basename "$(dirname "$f")")
  printf '%-22s %s\n' "$run" "$(grep EVAL "$f" | tail -1 | sed 's/^\[[^]]*\] *//')"
done
