#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
mkdir -p runs/rl/v1_ppo
python -u -m catch.legacy.train --catcher v1 --envs 6 --hours 8.25 --name v1_ppo 2>&1 | grep --line-buffered -v -i warn > runs/rl/v1_ppo/train.log
echo "EXIT $?" >> runs/rl/v1_ppo/train.log
