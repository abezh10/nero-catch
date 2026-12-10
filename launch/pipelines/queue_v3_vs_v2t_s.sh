#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# RERUN with realistic ball contact (all three runs use --contact stiff).
# Overnight queue 2026-11-23, printed v3 cup vs the v2t hooded catcher: B (v3 fine-tune 300M) -> D (v3 + privileged critic, only if runs/pipelines/.pc_ready exists) -> C (v2t control 150M)
cd $ROOT
unset RUN   # each launcher this calls writes its own run
Q=runs/pipelines/queue_v3_vs_v2t_s.log
echo "$(date) B start" >> $Q; bash launch/train/v3_stereo_ft_s.sh; echo "$(date) B end" >> $Q
if [ -f runs/pipelines/.pc_ready ] && [ -f launch/train/v3_stereo_pc_s.sh ]; then
  echo "$(date) D start" >> $Q; bash launch/train/v3_stereo_pc_s.sh; echo "$(date) D end" >> $Q
else
  echo "$(date) D skipped (not ready)" >> $Q
fi
echo "$(date) C start" >> $Q; bash launch/train/v2t_stereo_v2c_s.sh; echo "$(date) C end" >> $Q
echo "QUEUE DONE" >> $Q
