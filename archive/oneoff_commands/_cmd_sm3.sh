ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; python runs/_smoke_v3.py
