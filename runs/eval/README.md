# runs/eval/

Results of the evaluation scripts (`scripts/eval/`) that the numbers in the main README rest on.
Unless noted, "catch" is the catch rate of the webcam policy under full realism (two 60 fps webcams, calibration and
detection errors, spin) on a fixed set of throws, from `scripts/eval/ceiling_tests.py`. With 1024 throws a rate has a standard error of about
1 point, and different throw sets move it by about as much, so differences under 2 points are noise.
Every change to the policy and its before/after scores: [`changes.md`](changes.md).

| File | What it measured | Result | Added in |
|---|---|---|---|
| `final_headtohead.out` | Round-3 star cup + `star_spec3_s` vs cup e2 + `e2_60m_s`, same 2048 throws | **86.3% vs 68.4%** | `2e8199d` |
| `sense_sweep.out` | Round-3 system under better calibration / ball detection (`launch/eval/sense_sweep.sh`), 1024 throws | 86.4% today; 90.1% at calib 0.33 + det 0.5; 90.6% perfect | `667574c` |
| `baseline_sweep.out` | Stereo camera spacing 1.2 / 1.8 / 2.4 / 3.0 m (`launch/eval/baseline_sweep.sh`) | 86.4 / 84.7 / 79.6 / 72.6%: keep 1.2 m | `2df17b4` |
| `r2_vs_r3.out` | Round-2 vs round-3 cup with the round-3 policy | 85.2% vs 87.6% | `2e8199d` |
| `r3_vs_r4.out` | Round-3 cup vs round-4 rib cup, each with its specialist, 2048 throws (`launch/pipelines/chain_r4.sh`) | 86.6% vs 85.6%: ribs don't help | `50969a1` |
| `r3_lowpass.out` | Round-3 cup with its wall "lumps" smoothed (`lp3`, `lp2`) or amplified (`amp1.5`, `amp2.0`) | 86.7% original is best | `d01b10a` |
| `r6_vs_r3.out` | Round-6 loft cup + `star_spec6_s` vs round-3 cup + the calm policy `star_caps_still_s`, 2048 exact throws (`launch/pipelines/chain_round.sh 6`) | 88.8% vs 88.1% (p = 0.38; the first run's 87.4% fed the baseline the wrong inputs, rerun appended): under the 2-point bar, and less calm, so r3 stays | — |
| `star_r2.out` | Round-2 cup with the round-2 specialist | 85.0% | `2e8199d` |
| `robust_r2.out` | Round-2 cup under print-tolerance noise on the design code (`scripts/eval/star_robust.py`) | 83.6% at sigma 0, 81.6% mean at 0.02 | `2e8199d` |
| `calib.out` | Cup e2 policy under smaller calibration errors | 72.9% at calib 0, 70.7% at 0.33 | `2e8199d` |
| `e2_sense_split.out` | Cup e2: which sensing error costs most (true spin vs true ball state) | 68.8% / 77.0% | `2e8199d` |
| `e2_3cam.out` | Cup e2 with a third camera | 67.5%: no gain | `2e8199d` |
| `ceiling_e2.json` | Cup e2 ceilings: webcam vs perfect sensing, reach, 1024 throws | 67.6% webcam, 78.9% perfect sensing | `d00fba6` |
| `e2.out` | Console log of the run that wrote `ceiling_e2.json` | same numbers | Hugging Face only until 2026-12-10 |
| `e2_hold6.out` | Cup e2 webcam rerun under the tag `hold6` (the setting wasn't recorded) | 67.6%, same as `e2.out` | Hugging Face only until 2026-12-10 |
| `star_sc2_r1best.out` | Shape-conditioned policy `star_sc2_s` on the round-1 winning cup | 70.5% webcam, 62.8% perfect sensing | Hugging Face only until 2026-12-10 |
| `tracker_bench.json` | Error of the tracker's predicted meeting point (median, p75, share within 30 mm) at 0.4 / 0.3 / 0.2 / 0.1 s before arrival, per tracker variant and noise setting (`scripts/eval/tracker_bench.py`, appends) | — | `2430215` |
| `tracker_bench60.out`, `60b`, `60c`, `60d` | Four rounds of tuning the 60 fps tracker on 2048 recorded throws (`runs/catch_records/e2_stereo_ft_s_60fps.npz`) | Best: `magnus SIGMA_A_SPIN=1.6 S_PRIOR=0.03`, meeting-point error 41 / 30 / 23 mm at 0.3 / 0.2 / 0.1 s | Hugging Face only until 2026-12-10 |
| `calm_star_spec3_s_r3.json` | How much the cup moves per catch (`scripts/eval/calm_metrics.py`), `star_spec3_s` on the round-3 cup, 2048 throws | 86.6% caught; cup travels 2.05x the direct distance, 7 speed peaks, still at 0.34 m/s 0.5 s after the catch | — |
| `tile_cost.out` | MJX physics speed of `scene_star.xml` with and without the cup's 216 collision tiles, batch 4096, GPU (`scripts/checks/mjx_bench.py --no_cup_collision`) | 280k vs 600k steps/s: the tiles take half the physics time | — |
| `detector_synth_r3.json`, `.out` | The colour ball detector (`rig/cameras/ball_detector.py`) on all 1926 rendered webcam frames of 64 throws in random Poly Haven rooms, tuned once per room (`scripts/cameras/detector_errors.py`; refit 2026-12-16 after the visibility fix, which grew the clear views from 784 to 1662) | Centre noise 0.5-1.4 px; misses 20% of clear views (assumed 2-15%), wrong blob 14% while tracking (assumed 1%), first lock finds the ball 66% and locks onto something else 41% | — |
| `detector_synth_r3_test6.json`, `.out` | The colour detector on the rooms the learned detector never saw (throws 5, 11, ..., 59; 300 frames, 249 clear views; `--held_out 6`) | Misses 17% of clear views, wrong blob 13% while tracking; first lock finds the ball 58% and locks onto something else 49% | — |
| `detector_synth_r3_net.json`, `.out` | The learned detector (`scripts/cameras/ball_net.py`, `runs/ball_net/synth_r3/`, retrained on all 1626 training frames) on those same rooms (`--net`) | Misses 0.4% (1 small ball), wrong blob 0.4%; first lock finds the ball 99%, false 4%; centre noise 0.43-0.70 px, size bias -0.3 to +0.3 px (colour: -1.8 to +0.2 px). Rendered rooms only | — |

These files were in `design_opt/logs/`, `runs/ceiling/` and loose in `runs/` before the 2026-12-10 reorganisation.
