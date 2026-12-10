# launch/

Shell launchers for long jobs (run inside WSL: `bash launch/...`). Each finds the repo root from its own location
(override with `NERO_ROOT=/path/to/nero-catch`) and activates the project environment `.venv/` (made by `bash env/setup.sh`).

| Path | What |
|---|---|
| `train/<run>.sh` | One per training run, named after the run; it writes `runs/rl/<run>/`. To train it again without touching the old run: `RUN=<new name> bash launch/train/<run>.sh`. It refuses to overwrite a finished run unless `OVERWRITE=1`. Current best: `train/star_spec3_s.sh`. Which runs are current, superseded or stopped: [`runs/rl/README.md`](../runs/rl/README.md) |
| `train/v1_ppo.sh`, `train/v2_ppo.sh` | The first CPU runs (Stable-Baselines3, `catch/legacy/train.py`); every other training launcher is GPU (MJX, `catch/train_mjx.py`) |
| `train/v1_gpu_and_v2t_gpu.sh` | Runs `v2t_gpu.sh` then `v1_gpu.sh`, one after the other |
| `pipelines/` | Chains and queues of several runs; logs in `runs/pipelines/<pipeline>.log` |
| `eval/` | CPU sweeps (`sense_sweep.sh`, `baseline_sweep.sh`; results in `runs/eval/`) and `make_videos.sh <run>` (videos into `runs/rl/<run>/`) |
| `design/` | Launchers for the earlier CPU cup optimizers and validations in `design/legacy/` (see [`design/legacy/README.md`](../design/legacy/README.md)) |
| `status.sh` | GPU memory in use, running training processes, last eval of each run active in the last 24 h |
| `keep_awake.ps1` | Windows (PowerShell): stops the laptop idling into standby during long runs |

Pipelines:

| Pipeline | What |
|---|---|
| `chain_r2_distill.sh` | After round 2 (`star_sc2_s`): round-2 cup search, specialist `star_spec_s`, teacher `star_teacher_s`, distillation `star_student_s`, student fine-tune `star_studentft_s` |
| `chain_round.sh N` | **Use this for new rounds.** Round N on the star cup: shape-conditioned policy near a start design (default r3), cup search, specialist on the winner, head-to-head with the current best. Refuses to overwrite anything |
| `chain_r3.sh`, `chain_r4.sh`, `chain_r5.sh` | The rounds as they were run (r4, r5: plus a head-to-head with r3). Kept for the record; their runs exist, so the launchers they call now stop instead of overwriting them |
| `queue_v3_vs_v2t.sh` | Printed v3 cup vs the v2t hooded catcher: v3 fine-tune ("B"), v3 + privileged critic ("D"), v2t control ("C"). Soft contact; aborted during B for the contact fix |
| `queue_v3_vs_v2t_s.sh` | The same three runs with realistic contact (`v3_stereo_ft_s`, `v3_stereo_pc_s`, `v2t_stereo_v2c_s`) |

Star-cup launchers read the round winners from `design/star/designs/`. The round pipelines copy each new search winner
there before training on it.

Names ending in `_s` use the realistic "stiff" ball contact; runs without it predate the contact fix and are kept for the record.

## GPU memory

JAX reserves a fixed share of GPU memory at start-up. The launchers ask for 60% (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.6`,
7.2 GB of the laptop's 12 GB RTX 5070 Ti): Windows keeps ~2.5 GB of it, and every run used under 6.8 GB on the old
8 GB card. Override it per job, e.g. `XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 bash launch/train/star_spec3_s.sh`; a
pipeline passes its value on to the launchers it calls.

## Keeping Windows awake

`keep_awake.ps1` exits once every log in `-Logs` has a line starting with `EXIT` (end of a training launcher) or
`QUEUE DONE` (end of a queue), or after `-Hours` (default 12). From Windows PowerShell, with WSL paths written as
`\\wsl.localhost\Ubuntu-24.04\...`:

```powershell
$repo = '\\wsl.localhost\Ubuntu-24.04\home\abzhong\projects\nero-catch'
powershell -ExecutionPolicy Bypass -File "$repo\launch\keep_awake.ps1" -Logs "$repo\runs\rl\<run>\train.log"
```

To watch several logs, call it inside PowerShell instead: `& "$repo\launch\keep_awake.ps1" -Logs "<log 1>", "<log 2>"`
(after `Set-ExecutionPolicy -Scope Process Bypass`).
