#!/bin/bash
# Catch clips for the gallery (scripts/viz/record_gallery.py): the first 64 benchmark throws of the current best system
# (star_live8a_s on the thin-walled r8a cup), 8 of it with the real loop's timing, 4 throws the r3 cup with star_live_s
# bounces out (r8a holds them), and 3 throws the waiting-pose policy loses on r3. CPU, ~15 min with 11 jobs.
# Needs the records in runs/catch_records/ (Hugging Face mirror).
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
O=docs/gallery/media/catches R=runs/catch_records D=design/star/designs
mkdir -p $O; rm -f $O/clips.json
for k in 0 1 2 3 4 5 6 7; do
  nice -n 10 python scripts/viz/record_gallery.py $R/star_live8a_s_r8a_exact.npz --design $D/r8a_best.json --thin \
    --throws $((k * 8))-$((k * 8 + 7)) --out $O &
done
nice -n 10 python scripts/viz/record_gallery.py $R/star_live8a_s_r8a_live.npz --design $D/r8a_best.json --thin --throws 0-7 \
  --out $O --prefix live_ --label "real-loop timing, " &
nice -n 10 python scripts/viz/record_gallery.py $R/star_live_s_r3_exact.npz --throws 8,14,32,40 --out $O --prefix r3_ \
  --label "r3 cup, " &
nice -n 10 python scripts/viz/record_gallery.py $R/star_ready_long_s_r3_exact.npz --throws 5,9,16 --out $O --prefix ready_ --label "waiting-pose policy, " &
wait
# the page reads the clip list as a script, so it also works opened straight from disk
python -c "import json; open('$O/clips.js', 'w').write('window.CLIPS = ' + json.dumps(json.load(open('$O/clips.json'))) + ';\n')"
