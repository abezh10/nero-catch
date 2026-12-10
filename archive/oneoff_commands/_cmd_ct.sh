ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
for c in v2t v3; do echo "== $c"; python scripts/physics/catcher_test.py --scene models/scene_$c.xml --n 60 --tilt 0 20 40 60 --aim -20 0 20 --err 0 2 & done; wait
