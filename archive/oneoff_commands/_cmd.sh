ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate
cd $ROOT
echo "== default flags (scan unrolled)"
python scripts/checks/mjx_batch.py v1 2>&1 | grep -E "batch (2048|4096)"
echo "== command buffers incl. WHILE/CONDITIONAL"
XLA_FLAGS="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUSTOM_CALL,WHILE,CONDITIONAL" python scripts/checks/mjx_batch.py v1 2>&1 | grep -E "batch|rror" | head -6
