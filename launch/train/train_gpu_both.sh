ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# hooded catcher first, then the original cup, one at a time (two at once thrash the GPU on Windows)
bash $ROOT/launch/train/train_gpu_v2t.sh
bash $ROOT/launch/train/train_gpu_v1.sh
