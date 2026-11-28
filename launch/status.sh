#!/usr/bin/env bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"   # project root (override with NERO_ROOT)
# Overnight status: processes, throughput, latest eval per run.
cd $ROOT
echo "time: $(date '+%H:%M')   python procs: $(pgrep -fc 'catch.train|multiprocessing')   load: $(cut -d' ' -f1-3 /proc/loadavg)"
for r in v1_ppo v2_ppo; do
  f=runs/rl/$r/progress.csv
  steps=$(tail -n1 $f 2>/dev/null | python3 -c "import sys,csv; h=open('$f').readline().strip().split(','); v=sys.stdin.read().strip().split(','); d=dict(zip(h,v)); print(d.get('time/total_timesteps','?'), 'steps, fps', d.get('time/fps','?'), ', train success', d.get('rollout/success_rate','?'), ', ep_rew', d.get('rollout/ep_rew_mean','?'))" 2>/dev/null)
  echo "[$r] $steps"
  [ -f runs/rl/$r/eval_log.csv ] && tail -n 3 runs/rl/$r/eval_log.csv | sed 's/^/    eval: /'
  grep -E "Traceback|Error|EXIT|deadline|done" runs/rl/$r/train.log 2>/dev/null | tail -3 | sed 's/^/    log: /'
done
