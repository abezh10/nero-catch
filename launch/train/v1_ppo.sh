#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v1_ppo}   # RUN=<new name> bash launch/train/v1_ppo.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
mkdir -p runs/rl/$RUN
python -u -m catch.legacy.train --catcher v1 --envs 6 --hours 8.25 --name $RUN 2>&1 | grep --line-buffered -v -i warn > runs/rl/$RUN/train.log
echo "EXIT $?" >> runs/rl/$RUN/train.log
