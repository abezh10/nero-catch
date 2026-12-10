ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; B=$(python -c "import brax,os;print(os.path.dirname(brax.__file__))" 2>/dev/null)
echo $B
grep -n "restore_params\|restore_value_fn\|obs_key\|privileged\|observation_size\|normalizer_params\|running_statistics.init" $B/training/agents/ppo/train.py | head -60
echo ----; grep -n "obs_key\|def make_ppo_networks\|observation_size" $B/training/agents/ppo/networks.py $B/training/networks.py | head -40
