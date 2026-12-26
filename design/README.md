# design/

Catcher (cup) design. The current design is the round-3 star cup.

| Folder | What |
|---|---|
| `star/` | The current design family, the "star cup": any smooth wall around the cup axis, searched with the trained policy in the loop |
| `manual/` | The first cups, designed by hand in CAD: `Nero_Catcher_Cup.stl` (v1), `catcher_v2.stl` (+ `_w130`, `_w150` widened), `catcher_v3.stl` (printed), and `cup_profile_mm.csv` (a cup's inner radius by height; no code reads it). `models/build_model.py` builds scenes from them |
| `print/` | Printer settings for OrcaSlicer: Bambu P1S 0.4 nozzle, 0.20 mm Standard, Bambu PLA Basic (flattened from OrcaSlicer 2.5.4), used by `scripts/design/slice_mass.py` |
| `legacy/` | Earlier generations (parametric rigid cup, hooded cup, replay-based co-design, free-form deformation), kept runnable for comparisons. See [`legacy/README.md`](legacy/README.md) |

## star/

| Path | What |
|---|---|
| `star_build.py` | Design code -> MuJoCo scene (`--template`), random-design checks (`--check`), printable STL (`--export code.json name`), section plots. The geometry itself is in `catch/star_cup.py` |
| `designs/` | Design codes of the search winners: `r1_best.json` (+ `r1_top1..3`), `r2_best.json`, **`r3_best.json` (current)**, `r4_best.json` (round 4, ribs; not better), `r6_best.json`, `r7a..d_best.json` and `r8a..d_best.json` (rounds 7 and 8: wider searches, printed mass, normal and thin wall; r7d and r8a beat r3 by about 5 points in head-to-heads) |
| `stl/` | Printable STLs in mm: **`star_r3_best_mm.stl` (current, 185 g printed)**, `star_r3_best_thin_mm.stl` (same cup, 0.9 mm wall, 84 g), `star_r8a_best_thin_mm.stl` (round 8 winner, thin wall, 91 g), `star_r7d_best_mm.stl` (round 7 winner, 205 g), `star_r2_best_mm.stl`, `star_r1_top1..3_mm.stl` |
| `figures/` | Sections of the round winners (`star_r123.png`, `star_r1_top.png`, `star_r1_vs_r2.png`, `star_random.png`), rib check (`rib_check.png`, `rib_sections.png`), r3 smoothing tests (`r3_smooth.png`, `r3_lowpass.png`) |

The search itself is `scripts/design/star_search.py` (CMA-ES over the 57-number design code, scored by the trained policy).
Each search writes its log and winner to `runs/star_search/<tag>_best.json`; the round pipelines in `launch/pipelines/`
copy each winner into `star/designs/`, which is where the training launchers and evaluation scripts read it from.
Policy-in-the-loop comparisons of the designs are in `runs/eval/` (`final_headtohead.out`, `r2_vs_r3.out`, `r3_vs_r4.out`, `r3_lowpass.out`).

`star_build.py` imports `legacy/gen.py` for its mass calibration (generated volume scaled so the v3-like design is the
printed 120 g), so `legacy/` is still a dependency of the current code.

## Design history

| Generation | Where | Outcome |
|---|---|---|
| Cups designed by hand: v1, v2, v2t, v3 | `manual/` | Starting points; v3 printed (120 g) |
| Parametric rigid cup, CMA-ES on a scripted catch test | `legacy/` (`gen.py`, `optimize.py`, ...) | rigidE2_2 = cup `e2`, 68.4% with its webcam policy |
| Hooded cup | `legacy/` (`hood_*.py`), `design/legacy/hooded_catcher.py` | hoodB_2 = cup `h1`; relied on a detached dome lid, dropped |
| Replay-based co-design, free-form deformation | `legacy/` (`replay_*.py`, `ffd.py`) | Showed the policy and shape lock in; led to the star cup |
| Star cup, rounds 1-3 | `star/` | r3 + specialist policy: 86.3% on 2048 throws (current best) |
| Star cup round 4 (ribs), round 5 (smoothing) | `star/designs/r4_best.json`, `runs/pipelines/chain_r5.log` | No gain; round 5 stopped at the start |
