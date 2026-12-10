ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; B=$(python -c "import brax,os;print(os.path.dirname(brax.__file__))" 2>/dev/null)
grep -n "class RunningStatisticsState" -A8 $B/training/acme/running_statistics.py; grep -n "def init_state" -A20 $B/training/acme/running_statistics.py | head -30; grep -n "std = \|std_min\|def normalize" $B/training/acme/running_statistics.py
sed -n 700,745p $B/training/agents/ppo/train.py
