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
