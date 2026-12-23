#!/bin/bash
# Catch clips for the gallery (scripts/viz/record_gallery.py): the first 64 benchmark throws of the current best policy,
# 8 of the same policy with the real loop's timing, and 3 throws the waiting-pose policy loses. CPU, ~10 min with 10 jobs.
# Needs the records in runs/catch_records/ (Hugging Face mirror).
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
O=docs/gallery/media/catches R=runs/catch_records
mkdir -p $O; rm -f $O/clips.json
for k in 0 1 2 3 4 5 6 7; do
  nice -n 10 python scripts/viz/record_gallery.py $R/star_live_s_r3_exact.npz --throws $((k * 8))-$((k * 8 + 7)) --out $O &
done
nice -n 10 python scripts/viz/record_gallery.py $R/star_live_s_r3_live.npz --throws 0-7 --out $O --prefix live_ --label "real-loop timing, " &
nice -n 10 python scripts/viz/record_gallery.py $R/star_ready_long_s_r3_exact.npz --throws 5,9,16 --out $O --prefix ready_ --label "waiting-pose policy, " &
wait
# the page reads the clip list as a script, so it also works opened straight from disk
python -c "import json; open('$O/clips.js', 'w').write('window.CLIPS = ' + json.dumps(json.load(open('$O/clips.json'))) + ';\n')"
