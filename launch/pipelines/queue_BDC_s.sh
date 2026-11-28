#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# RERUN with realistic ball contact (all three runs use --contact stiff).
# Overnight queue 2026-11-23: B (v3 fine-tune 300M) -> D (v3 + privileged critic, only if runs/rl/.pc_ready exists) -> C (v2t control 150M)
cd $ROOT
Q=runs/rl/queue_BDC_s.log
echo "$(date) B start" >> $Q; bash launch/train/train_gpu_v3_ft_s.sh; echo "$(date) B end" >> $Q
if [ -f runs/rl/.pc_ready ] && [ -f launch/train/train_gpu_v3_pc_s.sh ]; then
  echo "$(date) D start" >> $Q; bash launch/train/train_gpu_v3_pc_s.sh; echo "$(date) D end" >> $Q
else
  echo "$(date) D skipped (not ready)" >> $Q
fi
echo "$(date) C start" >> $Q; bash launch/train/train_gpu_v2t_control_s.sh; echo "$(date) C end" >> $Q
echo "QUEUE DONE" >> $Q
