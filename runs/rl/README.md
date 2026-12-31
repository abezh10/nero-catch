# runs/rl/

One folder per training run. Each holds:

| File | What |
|---|---|
| `config.json` | Every argument the run was started with (`catch/train_mjx.py`) |
| `metrics.csv` | Training and eval curves |
| `train.log` | Console log; runs stopped by hand often end with a `STOPPED ...` note |
| `params_best.pkl` | The checkpoint with the best eval |

Intermediate checkpoints (`params_<step>.pkl`) and videos are only on Hugging Face. Some runs start from one of
them (e.g. `star_sc2_s` from `star_sc1_s/params_000026214400.pkl`).

- Names ending in `_s` use the realistic "stiff" ball contact. Runs without it predate the contact fix: soft contact
  let the ball pass through thin walls.
- Runs start from each other's checkpoints by path (`config.json` -> `restore`), so keep every folder where it is.
- Retrain a run with `bash launch/train/<run>.sh` (WSL; GPU except the CPU runs `v1_ppo` and `v2_ppo`). This
  overwrites the run's folder. A few runs have no launcher of their own: see the end of this file.
- Star design codes `r1`...`r4` are the cup-search winners of each round, in `design/star/designs/rN_best.json`.
  The configs still give the path they had at training time, `runs/star_search/rN_best.json`.

**Best eval** is the highest `EVAL catch` in `train.log`: 2048 throws at full realism, every few million steps. It
matches the highest `eval/episode_caught` in `metrics.csv`. When comparing runs, keep in mind:
- Shape-conditioned rounds (`star_scN_s`) are scored on random designs from their prior, so compare them only with
  each other.
- `star_teacher_s` sees the true ball state. `v1_gpu` and `v2t_gpu` use the base env: a delayed, noisy true ball
  state and no cameras.
- "(step 0)" means training never beat the policy it started from.
- To compare systems on the same throws, see `runs/eval/` (`final_headtohead.out`: r3 cup + `star_spec3_s` 86.3% vs
  e2 68.4% on 2048 throws).

The current best policy comes from a single chain of runs that started from scratch:
`v2t_stereo_v2` -> `v2t_stereo_v2b` -> `v2t_stereo_v2c_s` -> `v2t_stereo_v2c_s_r` -> `e2_stereo_ft_s` -> `e2_60m_s`
-> `star_sc1_s` -> `star_sc2_s` -> `star_spec_s` -> `star_sc3_s` -> `star_spec3_s` -> `star_aim_s` -> `star_caps_s`
-> `star_caps_strong_s` -> `star_caps_still_s` -> `star_sc6_s` -> `star_sc8_s` -> `star_spec8a_s` -> `star_calm8a_s`
-> `star_live8a_s` (the round-8 cup, thin wall). The table below covers the star-cup part up to round 3; the later
steps are in the calm-policy and round tables further down.

## Current best line

| Run | Cup | What it tested | Starts from | Best eval | Status |
|---|---|---|---|---|---|
| `star_sc1_s` | `star`, random designs (spread 0.25) | Round 1: one policy for the whole star-cup family; it sees the 57-number design code | `e2_60m_s` | 18.8% | Stopped at 26M for the round-1 cup search (note in log) |
| `star_sc2_s` | `star` near r1 (spread 0.08) | Round 2: designs near the round-1 winner, plus the soft-catch (cushion) reward | `star_sc1_s` (26.2M checkpoint) | 69.8% | Finished |
| `star_spec_s` | `star` r2 | Specialist: one policy for the round-2 winner only | `star_sc2_s` | 85.6% | Finished |
| `star_sc3_s` | `star` near r2 (spread 0.05) | Round 3: designs near the round-2 winner | `star_spec_s` | 84.4% | Finished |
| `star_spec3_s` | `star` r3 | Specialist for the round-3 winner | `star_sc3_s` | 86.6% | Best policy until the calm work. Stopped at 29.5M on a plateau (`EXIT 143`; no note in the log, reason in commit 2e8199d) |

## Calm-policy line (`docs/plans/calm_policy.md`)

All on throws aimed at the target box (`--aim exact`) with the drag-aware inputs (`--obs v3`). Best eval is the
training eval; the 2048-throw scores and calmness are in `runs/eval/changes.md`.

| Run | Cup | What it tested | Starts from | Best eval | Status |
|---|---|---|---|---|---|
| `star_calm1_s` | `star` r3 | Reward shaped against the true (drag + spin) path, less exploration noise | `star_spec3_s` | 87.6% | Finished |
| `star_aim_s` | `star` r3 | Control for `star_calm1_s`: new throws and inputs only, old reward | `star_spec3_s` | 88.1% | Finished |
| `star_calm_w2_s` | `star` r3 | Motion costs, weight 2 (cup travel, cup turning, staying still once caught) | `star_calm1_s` | 87.9% | Finished |
| `star_calm_w5_s` | `star` r3 | Motion costs, weight 5 | `star_calm1_s` | 88.8% | Finished |
| `star_calm_w10_s` | `star` r3 | Motion costs, weight 10 | `star_calm1_s` | 88.9% | Finished |
| `star_caps_s` | `star` r3 | CAPS smoothness loss on the policy mean (`--caps 0.1,0.05`) | `star_aim_s` | 89.0% | Stopped at 18M of 30M when memory ran low (no `EXIT` line) |
| `star_caps_strong_s` | `star` r3 | CAPS at ten times the weight (`--caps 1.0,0.5`) | `star_caps_s` | 87.9% (step 0) | Finished; evals dipped to 83% early, then 83-88% (best trained checkpoint: 13.1M, 87.7%) |
| `star_caps_lam3_s` | `star` r3 | CAPS at three times again (`--caps 3.0,1.5`) | `star_caps_strong_s` 13.1M | 85.6% (step 0) | Finished; evals 80-85% throughout (best trained checkpoint: 16.4M, 84.9%; 84.0% on the 2048 exact throws) |
| `star_caps_still_s` | `star` r3 | CAPS 1.0/0.5 plus a hold-still cost (`--still 20`, ramped in over 6M steps) | `star_caps_strong_s` 13.1M | 88.8% (26.2M) | Finished; evals 85-89%. 88.0% on the 2048 exact throws, cup nearly still after the catch. Replaced by `star_live_s` |
| `star_plan_s` | `star` r3 | Residual policy on the catch planner (`--control planner --residual_scale 0.25 --residual_penalty 0.05`), fresh | none (planner + zero residual) | 27.1% (step 0) | Stopped at 9.8M of 30M (flat at 24-25%; ~18 min per 3.3M steps): a small learned correction can't fix a planner that commits too early |
| `star_live_s` | `star` r3 | The calm policy fine-tuned with `--live_gaps` (wait before release, no ball inputs before the first detection, never-seen and lost throws, 8-12 ms steps, old joint feedback, 0-3 step command delay) | `star_caps_still_s` | 79.9% (15.7M, live gaps) | Finished (24M). 79.5% vs 36.6% zero-shot on the same 2048 live-gap throws (81.2% after the camera-timing fix of 2026-12-17; trained before it): it learned to wait in one pose instead of drifting. Without the gaps: 87.6% (p = 0.70 vs 88.0%) and calmer (peak cup speed 0.63 vs 0.75 m/s): the current calm policy |
| `star_lowpass_s` | `star` r3 | `star_live_s` with a 50 ms low-pass on its velocity command (`--act_tau 0.05`), live gaps (timing fixed) | `star_live_s` | 77.5% (10.5M, live gaps) | Finished (16M). 82.1% vs 87.6% on the 2048 exact throws (p = 4e-12): 4 speed peaks instead of 5, but the filter delays the late corrections. Not kept |
| `star_lowpass_slow_s` | `star` r3 | As `star_lowpass_s` with a 100 ms low-pass (`ACT_TAU=0.1`) | `star_live_s` | 68.0% (15.7M, live gaps) | Finished (16M). 77.9% vs 87.6% on the exact throws (p = 2e-24), 3 speed peaks. Not kept |
| `star_jointcost_s` | `star` r3 | `star_live_s` with a 10x joint-speed cost (`--joint_vel_cost 0.005`), live gaps (timing fixed) | `star_live_s` | 82.9% (10.5M, live gaps) | Finished (16M). 86.2% vs 87.6% on the exact throws (p = 0.07), 5 speed peaks, joint travel unchanged. Not kept |
| `star_jointcost_high_s` | `star` r3 | As `star_jointcost_s` at 40x (`JOINT_COST=0.02`) | `star_live_s` | 82.7% (10.5M, live gaps) | Finished (16M). 84.2% (p = 6e-5), 5 speed peaks, joint travel -9%. Not kept |
| `star_ready_s` | `star` r3 | `star_live_s` starting and waiting in the median catch pose (`--ready_pose models/catch_ready_pose.json`), live gaps (timing fixed) | `star_live_s` | 79.3% (10.5M, live gaps) | Finished (16M). 82.8% vs 87.6% on the exact throws (p = 3e-8), 2 distinct moves instead of 3, joint travel -26%, peak cup speed 0.57 m/s. Continued in `star_ready_long_s` |
| `star_livefix_s` | `star` r3 | Control for `star_ready_s`: the same fine-tune from the old ready pose | `star_live_s` | 83.7% (10.5M, live gaps) | Finished (16M). 87.7% vs 87.6% on the exact throws (p = 0.95) |
| `star_ready_long_s` | `star` r3 | `star_ready_s` continued 24M steps (`RESTORE`, `STEPS`) | `star_ready_s` | 79.7% (15.7M, live gaps) | Finished (24M). 82.4% on the exact throws: reaches the ball as often as `star_live_s` but twice the bounce-outs (10.3% vs 5.0%); the cup no longer moves with the ball at contact |
| `star_ready_give_s` | `star` r3 | `star_ready_long_s` with the give-and-cradle cushion reward (`EXTRA="--cushion_mode give"`) | `star_ready_long_s` | 78.2% (10.5M, live gaps) | Finished (16M). 82.5%, bounce-outs unchanged (10.4%): it didn't learn to move with the ball. Not kept |

## Other star-cup experiments

| Run | Cup | What it tested | Starts from | Best eval | Status |
|---|---|---|---|---|---|
| `star_spec_priv_s` | `star` r2 | Privileged critic: the value network also sees the true ball state | `star_spec_s` | 83.1% (step 0) | Stopped by hand at ~6M: dropped to 68.5% |
| `star_teacher_s` | `star` r2 | Distillation teacher: the policy sees the true ball state (not deployable) | `star_spec_s` | 97.7% | Finished. Ceiling with perfect sensing |
| `star_student_s_v1bad` | `star` r2 | Distillation v1 (`scripts/train/distill.py`): teacher actions mixed into rollouts | `star_spec_s` (student), `star_teacher_s` (teacher) | 52.1% | Collapsed from 83.1% to 24.9% in 2 iterations. Distill log format, no `metrics.csv`. Run by `launch/pipelines/chain_r2_distill.sh` as `star_student_s` and renamed afterwards |
| `star_student_s_v2` | `star` r2 | Distillation v2: on-policy DAgger | same as v1 | 80.4% | Declined slowly from 83.1% over 4 iterations (imitation gap). Same format and origin as v1 |
| `star_studentft_s` | `star` r2 | PPO fine-tune of the distilled student | `star_student_s` (missing) | — | Never ran: empty `train.log`, no config or checkpoint. Its launcher restores `runs/rl/star_student_s/params_best.pkl`, which does not exist |
| `star_spec3_cal_s` | `star` r3 | What-if: 3x more accurate camera calibration (`calib 0.33`) | `star_spec3_s` | 88.5% (step 0) | Stopped by hand at 13M: the gain is immediate, retraining adds nothing |
| `star_give_s` | `star` r3 | "Give" cushioning reward: move with the ball just before it enters | `star_spec3_s` | 85.2% (step 0) | Stopped at ~6M (`EXIT 143`, no note in log): policy unchanged (commit 815ad66) |
| `star_give2_s` | `star` r3 | Same, with the give reward over the last 0.25 s before arrival | `star_spec3_s` | 84.8% (step 0) | Stopped by hand at ~6M: the arm cannot give (0.41 m/s max cup speed along the path vs a 6.4 m/s ball) |
| `star_sc4_s` | `star_rib` near r3 (spread 0.05) | Round 4: r3-like walls plus random internal ribs (69-number code); no cushion reward | `star_spec3_s` | 75.8% (step 0) | Finished |
| `star_spec4_s` | `star_rib` r4 | Specialist for the round-4 (rib) winner | `star_sc4_s` | 88.0% | Finished. 88.0% is a single high eval: on the same 2048 throws it scores 85.6% vs `star_spec3_s` 86.6% (`runs/eval/r3_vs_r4.out`), so ribs were dropped |
| `star_sc5_s` | `star` near smoothed r3 (spread 0.15) | Round 5: smoother walls | `star_spec3_s` | 7.3% (step 0) | Stopped by hand at step 0: smoothing erased r3's real features (`runs/pipelines/chain_r5.log`). No `params_best.pkl` |
| `star_sc6_s` | `star` loft near r3 (spread 0.05) | Round 6: leaning rings and free ring heights (68-number loft code), calm policy settings (`--obs v3 --aim exact --caps 1.0,0.5 --still 20`) | `star_caps_still_s` | 82.7% (step 0) | Stopped at 28.8M of 40M by Claude Code's low-memory reaper (a Blender render ran beside it; no `EXIT` line). Evals 80-81% after step 0. The round resumed from the 29.5M checkpoint (`SC_PARAMS`), so `params_best.pkl` (step 0) is not the one used |
| `star_spec6_s` | `star` loft r6 | Specialist for the round-6 winner | `star_sc6_s` 29.5M | 88.1% (5.9M) | Finished (65M). On the same 2048 throws: 88.8% vs the calm policy on r3 88.1% (p = 0.38, `runs/eval/r6_vs_r3.out`; first reported as 87.4% before an input fix), less calm (peak cup speed 0.90 vs 0.77 m/s). r3 kept |
| `star_sc7_s` | `star` loft near r3 (spread 0.12) | Round 7 (`launch/pipelines/wide_round.sh 7`): a judge for a wider search, cup mass as printed with the normal wall (`--star_print normal`), `--caps 1.0,0.5` | `star_sc6_s` | 61.2% (29.5M) | Finished (41M). Random cups this far from r3 are mostly poor, so the judge's own catch rate is low |
| `star_spec7d_s` | `star` loft r7d | Specialist for round 7's best search (d, from a random printable start) | `star_sc7_s` | 91.7% (13.8M) | Finished (23M). On the same 2048 throws: 92.1% vs 86.9% for the r3 control (p = 4e-13, `runs/eval/r7_wide.out`) |
| `star_spec7a_s` | `star` loft r7a | Specialist for round 7's search from r3 | `star_sc7_s` | 90.7% (9.2M) | Finished (23M). 91.6% vs 86.9% (p = 6e-12) |
| `star_spec7_start_s` | `star` loft r3 | Round 7's control: r3 trained exactly like the winners | `star_sc7_s` | 86.6% (22.9M) | Finished (23M). 86.9% on the 2048 throws |
| `star_sc8_s` | `star` loft near r3 (spread 0.12) | Round 8: round 7 with the thin wall's printed mass (`--star_print thin`) | `star_sc6_s` | 63.3% (29.5M) | Finished (41M) |
| `star_spec8a_s` | `star` loft r8a | Specialist for round 8's search from r3 | `star_sc8_s` | 92.1% (9.2M) | Finished (23M). 92.9% vs 87.8% for the r3 control (p = 6e-15, `runs/eval/r8_wide.out`) |
| `star_spec8d_s` | `star` loft r8d | Specialist for round 8's search d | `star_sc8_s` | 91.2% (18.4M) | Finished (23M). 91.1% vs 87.8% (p = 1e-7) |
| `star_spec8_start_s` | `star` loft r3 | Round 8's control: r3 trained exactly like the winners | `star_sc8_s` | 86.9% (22.9M) | Finished (23M). 87.8% on the 2048 throws |
| `star_calm8a_s` | `star` loft r8a, thin wall | Calm step 1 on the round-8 cup: hold-still cost (`--still 20`, ramped in over 6M steps), as `star_caps_still_s` on r3 | `star_spec8a_s` | 93.3% (19.7M) | Finished (24M) |
| `star_live8a_s` | `star` loft r8a, thin wall | Calm step 2: the real loop's timing and dropouts (`--live_gaps`), as `star_live_s` on r3. **Current best** | `star_calm8a_s` | 87.9% (15.7M, live gaps) | Finished (24M). On the same 2048 throws: 94.2% vs 87.6% for `star_live_s` on r3 (p = 6e-23); 87.2% vs 81.2% with the live gaps, 91.3% vs 84.9% with the learned detector's model |
| `star_bounce8a_s` | `star` loft r8a, thin wall | `star_live8a_s` with the ball's bounce drawn from drop-test COR 0.65-0.85 (`--ball_damp 0.46,1.92`) instead of 0.74-0.78. Not adopted | `star_live8a_s` | 84.1% (27.5M, wide bounce + live gaps) | Finished (24M). On the same 2048 throws: 92.4% vs 94.2% at the nominal bounce (p = 0.001), 86.5% vs 87.1% at COR 0.79 (p = 0.55), 64.1% vs 62.7% at COR 0.87 (p = 0.35): no gain on lively balls |

## Before the star cup

| Run | Cup | What it tested | Starts from | Best eval | Status |
|---|---|---|---|---|---|
| `v1_gpu` | `v1` | First MJX run, base env | scratch | 24.2% | Finished |
| `v2t_gpu` | `v2t` | Same on the hooded catcher | scratch | 67.6% | Finished |
| `v2t_cam` | `v2t` | First webcam env: 1 camera + tracker, heavy randomization | `v2t_gpu` (112M) | 3.9% | Killed at ~33M (`EXIT 143`, no note) |
| `v2t_cam_mix` | `v2t` | Same, with training throws of mixed difficulty | `v2t_cam` (32.8M) | 4.6% | Killed at ~55M (`EXIT 143`, no note) |
| `v2t_stereo` | `v2t` | Two webcams (stereo), mixed difficulty | `v2t_gpu` (112M) | 6.9% | Killed at ~37M (`EXIT 143`, no note) |
| `v2t_stereo_scratch` | `v2t` | Stereo, from scratch | scratch | 14.1% | Finished |
| `v2t_stereo_v2` | `v2t` | Stereo from scratch with the measured arm response, v2 observations, difficulty skewed toward full realism | scratch | 14.9% | Stopped at ~76M to disconnect the eGPU; resumed as `v2t_stereo_v2b` |
| `v2t_stereo_v2b` | `v2t` | Resume of `v2t_stereo_v2` | `v2t_stereo_v2` (72.1M) | 25.0% | Finished. Best soft-contact policy |
| `v3_stereo_ft` | `v3` | Fine-tune on the printed v3 cup | `v2t_stereo_v2b` | 13.8% | Aborted at ~47M (no `EXIT` line): soft contact let the ball through the roof. Rerun as `v3_stereo_ft_s` (`runs/pipelines/queue_v3_vs_v2t.log`) |
| `v3_stereo_ft_s` | `v3` | Same with realistic contact ("run B") | `v2t_stereo_v2b` | 1.4% | Finished. v3 cannot catch with realistic contact |
| `v3_stereo_pc_s` | `v3` | Privileged critic ("run D") | `v3_stereo_ft_s` | 1.4% (step 0) | Killed at ~84M (`EXIT 143`, no note) |
| `v2t_stereo_v2c_s` | `v2t` | Control for the v3 comparison, realistic contact ("run C") | `v2t_stereo_v2b` | 23.6% | Crashed at 10.5M (no `EXIT` line); resumed as `v2t_stereo_v2c_s_r` |
| `v2t_stereo_v2c_s_r` | `v2t` | Resume of run C | `v2t_stereo_v2c_s` (6.55M) | 31.4% | Finished. Add 6,553,600 to its steps to line it up with run C |
| `h1_stereo_ft_s` | `h1` | Hood-optimizer winner hoodB_2, 18 x 24 collision grid | `v2t_stereo_v2c_s_r` | 15.8% (step 0) | Restarted as `h1c_stereo_ft_s` after one eval (too slow; commit d79d529). Only `config.json` and `metrics.csv`: no `train.log`, no `params_best.pkl` |
| `h1c_stereo_ft_s` | `h1c` | Same part, 12 x 16 grid (~2x faster) | `v2t_stereo_v2c_s_r` | 24.9% | Stopped by hand at ~76M (no `EXIT` or note in log): the hood relied on a dome lid that the window cut detaches (commit 31ebcf7) |
| `e2_stereo_ft_s` | `e2` | Round-2 rigid winner rigidE2_2 | `v2t_stereo_v2c_s_r` | 43.0% | Stopped at 78.6M on a plateau (note in log). Also holds `diagnose*.json/.out` (`scripts/eval/diagnose.py`) |
| `e2_stereo_pc_s` | `e2` | Privileged critic on a catcher that works | `e2_stereo_ft_s` | 43.1% (step 0) | Stopped at ~26M: fell to 38-39% (note in log) |
| `e2_60m_s` | `e2` | Target hardware: 60 fps webcams, Magnus spin, spin-aware tracker | `e2_stereo_ft_s` (52.4M = its best) | 68.2% | Stopped at 26M on a plateau (note in log) |

## CPU era (Stable-Baselines3)

`catch/legacy/train.py`, 6 CPU envs for 8.25 h. "Best eval" here is the SB3 eval success rate (100 throws per eval).

| Run | Cup | What it tested | Starts from | Best eval | Status |
|---|---|---|---|---|---|
| `v1_ppo` | `v1` | First PPO run, original cup | scratch | 4% | Finished (46.7M steps). Only `train.log` in git: no config, metrics or `params_best.pkl` |
| `v2_ppo` | `v2` | Same on the hooded v2 catcher | scratch | 10% | Finished (45.4M steps), same files as `v1_ppo`. Best policies on 300 fresh throws: v1 1.3%, v2 4.3% (`runs/pipelines/overnight_log.md`) |

## Launchers

Every run is retrained by `launch/train/<run>.sh`, except:
- `star_sc5_s`: inline in `launch/pipelines/chain_r5.sh`.
- `star_student_s_v1bad`, `star_student_s_v2`: `scripts/train/distill.py`, called by `launch/pipelines/chain_r2_distill.sh`
  (as `star_student_s`).

Launchers with no run folder: `r1_stereo_ft_s.sh` (the `r1` cup was never trained), and `v2t_stereo_v2c.sh` and
`v3_stereo_pc.sh` (soft-contact runs C and D, dropped when the overnight queue was aborted for the contact fix).
