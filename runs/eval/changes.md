# Changes and their before/after scores

One row per change to the policy, its training or the benchmark, with the score before and after on the same throws.
Records come from `scripts/eval/record_catches.py` (2048 throws, round-3 cup, seed 2024, magnus tracker, CPU),
calmness from `scripts/eval/calm_metrics.py`, and paired catch tests from `scripts/eval/compare_runs.py`.

What the columns mean:
- **catch**: share of throws held at the end of the episode. Differences under 2 points are noise unless the paired
  test says otherwise.
- **path**: median distance the cup travels from release to the ball's entry, divided by the straight-line distance
  between where it started and where it caught. 1.0 = one straight move.
- **peaks**: median number of separate speed peaks in that move (1 = one smooth move).
- **peak speed**: median of the cup's top speed, m/s.
- **after**: median cup speed 0.5 s after the ball entered, caught throws only, m/s (0 = still once it has the ball).

Throw sets: **shortcut** = the throws every number before 2026-12-15 used (they arrive about 0.29 m above the target
box, because the release velocity's drag correction is only first-order); **exact** = release velocity solved so the
ball really reaches the target box (`--aim exact`).

| Date | Change | Throws | Policy | catch | path | peaks | peak speed | after | Files |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-15 | Baseline: current best | shortcut | `star_spec3_s` | 86.6% | 2.05 | 7 | 1.07 | 0.34 | `calm_star_spec3_s_r3.json` |
| 2026-12-15 | Drag-aware meeting point inputs (`obs v3`), zero-shot: same weights, the 6 new inputs unused | shortcut | `star_spec3_s` | 86.7% (p = 0.93) | 2.01 | 7 | 1.06 | 0.34 | `compare.out`; action changes 15% smaller (0.229 vs 0.268 rms) |
| 2026-12-15 | Throws aimed at the target box (`aim exact`): the new benchmark. Same policy | exact | `star_spec3_s` | 79.8% (unpaired; never in 9.1 -> 15.7%) | 3.10 | 7 | 1.06 | 0.43 | `compare.out`; the old throws arrived ~0.29 m high, and the policy had learned them |
| 2026-12-15 | `obs v3` zero-shot on the new throws | exact | `star_spec3_s` | 80.2% (p = 0.51 vs 79.8%) | 3.07 | 7 | 1.05 | 0.44 | `compare.out`; action changes 14% smaller |
| 2026-12-15 | Reward shaped against the true path (`reward v2`), exploration noise 5e-3 -> 1e-3; fine-tuned 30M steps (`star_calm1_s`) | exact | `star_calm1_s` | 86.4% (p = 1e-12 vs 80.2%; never in 15.7 -> 9.4%) | 3.08 | 7 | 1.07 | 0.42 | `compare.out`; catch recovered, motion unchanged: the reward alone doesn't calm the arm |
| 2026-12-15 | Control for the row above: new throws and inputs only, old reward and exploration; fine-tuned 30M steps (`star_aim_s`) | exact | `star_aim_s` | 88.6% (p = 1e-20 vs 80.2%; p = 0.003 vs `star_calm1_s`'s 86.4%) | 3.16 | 7 | 1.06 | 0.41 | `compare.out`; the new reward and lower exploration cost 2.2 points, so later runs drop them. Smoothed to 1 Hz the path is 1.5x: most of the 3x is jitter, not wandering |
| 2026-12-15 | Motion costs, weight 2 (cup travel, cup turning, moving after the catch), ramped in over 12M steps (`star_calm_w2_s`, from `star_calm1_s`) | exact | `star_calm_w2_s` | 87.5% (p = 0.16 vs 86.4%) | 3.21 | 7 | 1.10 | 0.31 | `compare.out`; stiller after the catch, otherwise no calmer |
| 2026-12-15 | Motion costs, weight 5 (`star_calm_w5_s`, from `star_calm1_s`) | exact | `star_calm_w5_s` | 86.7% (p = 0.73 vs 86.4%) | 3.08 | 7 | 1.08 | 0.36 | `compare.out`; no calmer: the costs are small next to the catch rewards |
| 2026-12-15 | Motion costs, weight 10 (`star_calm_w10_s`, from `star_calm1_s`) | exact | `star_calm_w10_s` | 86.8% (p = 0.64 vs 86.4%) | 2.99 | 7 | 1.04 | 0.28 | `compare.out`; still jittery (7 peaks); only the motion after the catch drops (0.42 -> 0.28 m/s) |
| 2026-12-15 | CAPS smoothness loss on the policy mean (`--caps 0.1,0.05`), from `star_aim_s`; stopped at 18M of 30M steps (low memory), best checkpoint 16.4M (`star_caps_s`) | exact | `star_caps_s` | 87.9% (p = 0.41 vs 88.6%) | 3.05 | 6 | 1.01 | 0.39 | `compare.out`; action change 0.249 -> 0.171 rms (-31%), jerk -16%: smoother commands, but the cup still has 6 speed peaks |
| 2026-12-15 | Detector errors measured on rendered frames (`detector=synth_r3`: 16% wrong blob vs 1%, 13-21% misses vs 2-15%), same policy. A stress test, not a change to keep | exact | `star_aim_s` | 81.6% (p = 7e-15 vs 88.6%; never in 7.8 -> 14.2%) | 3.31 | 7 | 1.09 | 0.42 | `compare.out`; the colour detector's errors cost 7 points, so a better detector (camera plan Task 6) or training under these errors is needed |
| 2026-12-16 | CAPS at ten times the weight (`--caps 1.0,0.5`), from `star_caps_s`; 13.1M checkpoint (best trained eval; the run's overall best was its step 0) (`star_caps_strong_s`) | exact | `star_caps_strong_s` | 88.0% (p = 0.49 vs 88.6%) | 2.45 | 5 | 0.75 | 0.37 | `compare.out`; calmer at no catch cost: jerk -59%, action change 0.249 -> 0.076 rms (-69%), peak speed under the 0.8 m/s target. Still 5 speed peaks and moving after the catch |
| 2026-12-16 | CAPS at three times again (`--caps 3.0,1.5`), from `star_caps_strong_s` 13.1M; 16.4M checkpoint (best trained eval) (`star_caps_lam3_s`) | exact | `star_caps_lam3_s` | 84.0% (p = 3e-7 vs 88.6%; never in 7.8 -> 12.3%) | 2.16 | 4 | 0.63 | 0.47 | `compare.out`; calmer again (jerk -67%, action change -80%, 4 peaks) but costs 4.6 points, right at the 84% floor: CAPS alone has hit its limit |
| 2026-12-16 | Catch planner alone, no learning (`control=planner`), camera tracker: first version waits for a sure lock | exact | `star_aim_s` (policy unused) | 15.3% (vs 88.6%; never in 76%) | 0.19 | 0 | 0.18 | 0.02 | `compare.out`; with true ball state it catches 69-72% in one calm move, but the tracker locks too late for one planned move |
| 2026-12-16 | Planner plans from the first step, picks the least late point, keeps re-planned goals reachable | exact | `star_aim_s` (policy unused) | 26.6% (vs 15.3%; never in 76 -> 60%) | 1.88 | 3 | 0.74 | 0.03 | `compare.out`; still far behind the policy: the catch point moves ~26 cm after lock and the arm arrives late. Next: a learned correction on top (`star_plan_s`) |
| 2026-12-16 | CAPS 1.0/0.5 plus a hold-still cost after the catch (`--still 20`, ramped in over 6M steps), from `star_caps_strong_s` 13.1M; best checkpoint 26.2M (`star_caps_still_s`) | exact | `star_caps_still_s` | 88.0% (p = 0.52 vs 88.6%) | 2.43 | 5 | 0.75 | 0.07 | `compare.out`; the cup stops after the catch (0.37 -> 0.07 m/s) at no catch cost; jerk -62%, action change -73%. The calm policy for round 6 |
| 2026-12-16 | Calm policy under the colour detector's measured errors (`detector=synth_r3`). A stress test | exact | `star_caps_still_s` | 81.9% (p = 4e-11 vs 88.0%; never in 7.0 -> 14.0%) | | | | | `compare.out`; the same 6-7 point loss as `star_aim_s` (81.6%): calmness didn't make the policy more fragile |
| 2026-12-16 | Calm policy under the learned detector's measured errors (`detector=net_synth_r3`, rule-of-three bounds for its zero drop and outlier counts) | exact | `star_caps_still_s` | 90.9% (p = 9e-5 vs 88.0%; never in 7.0 -> 4.6%) | | | | | `compare.out`; the learned detector is worth 9 points over the colour one and beats the errors the simulator assumed so far (rendered rooms only; real frames still to check) |
| 2026-12-16 | Learned residual on top of the catch planner (capped at 25% of joint speed), trained 9.8M steps (`star_plan_s`) | exact (training evals, 2048 throws) | `star_plan_s` | 25.0% at 9.8M (27.1% at step 0, the planner alone) | | | | | `runs/rl/star_plan_s/train.log`; no gain, stopped to make room for cup round 6. The planner's late arrivals are too big for a capped correction |
