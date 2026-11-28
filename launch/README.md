# launch/

Shell launchers for long jobs (run inside WSL: `bash launch/...`). Each finds the repo root from its own location
(override with `NERO_ROOT=/path/to/nero-catch`) and expects the venv at `~/venvs/catch`.

| Path | What |
|---|---|
| `train/train_gpu_<run>.sh` | One per training run; output goes to `runs/rl/<run>/`. Current best: `train_gpu_star_spec3_s.sh` |
| `pipelines/` | Chains and queues of several runs (`chain_r3.sh` = round-3 search + specialist, etc.); logs in `runs/` |
| `eval/` | CPU sweeps (`sense_sweep.sh`, `baseline_sweep.sh`; results in `design_opt/logs/`) and `make_videos.sh` |
| `status.sh` | Quick status of running jobs |
| `keep_awake.ps1` | Windows (PowerShell): stops the laptop idling into standby during long runs |

Names ending in `_s` use the realistic "stiff" ball contact; runs without it predate the contact fix and are kept for the record.
