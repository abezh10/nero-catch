ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
until grep -q "done in" $ROOT/runs/rl/v1_gpu/train.log; do sleep 30; done
bash $ROOT/launch/eval/make_videos.sh v1_gpu
