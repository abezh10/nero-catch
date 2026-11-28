ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
until grep -q "done in" $ROOT/runs/rl/v2t_gpu/train.log; do sleep 30; done
bash $ROOT/launch/eval/make_videos.sh v2t_gpu
