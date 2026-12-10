# design/legacy/

Earlier generations of the catcher (cup) design: a parametric rigid cup and a hooded cup, both tuned by CMA-ES on a
scripted catch test, then a replay-based co-design evaluator and a free-form deformation layer. The star cup
(`design/star/`) replaced them all. The code is kept so it still runs, for comparisons and for debugging.

Run the scripts from the repo root inside WSL (`source .venv/bin/activate`). They are CPU only. Each one puts
this folder on its path, so they import each other by bare module name (`import gen`, `from fasteval import ...`).
They also use `models/build_model.py`, `hooded_catcher.py` (here), `scripts/physics/catcher_test.py` and
`catch/throws.py`. STEP export needs the CadQuery environment `.venv-cad/` (`bash env/setup.sh cad`).

## Generations and outcomes

Scores are the held-out static catch rate (`validate_final.py`): mean of the best 3 tilt/aim settings, at 1.5 cm
aim error unless three numbers are given (0 / 1.5 / 3 cm).

| Generation | What it searched | Outcome |
|---|---|---|
| 1. Parametric rigid cup | 11 shape parameters of `gen.py`, scored by `objective.py` | `rigid_1` 0.52 vs `v2t` 0.29 and the printed `v3` 0.00. Installed as catcher `r1`. `liner30_1` reached 0.87, but only with a soft liner (0.32 without one) |
| 2. Hooded cup | Parameters of `hooded_catcher.py` | `hoodB_2` 0.56, trained as `h1`, then `h1c` (coarser grid). Later it turned out to rely on a loose dome lid (0.19 without the lid) |
| 3. Rounds 2 and 3 | Local refinement of both families, scored at 1.5 and 3 cm | `rigidE2_2` 0.79 / 0.57 / 0.36 became catcher `e2`, used for training until the star cup. `rigidF_1` and the fixed hood `hoodM_2` tied with it, but `hoodM_2` weighs about twice as much |
| 4. Replay-based co-design | `gen.py` shape scored on the `e2` policy's recorded catching motions | Search `coA` never beat its start (63.0% replay). A scan showed every single-parameter change from `rigidE2_2` lowers the score: the policy is co-adapted to its cup, so shape and policy have to change together |
| 5. Free-form deformation | Smooth radial field over any cup (`ffd.py`) | JAX port `catch/shape_field.py` drives shape-conditioned training. Superseded by the star-cup family (`catch/star_cup.py`) |

## Scripts

### Parametric rigid cup

| File | What | Run |
|---|---|---|
| `gen.py` | Parameter dict -> analytic collision tiles, MJCF scene in `gen/`, STL, mass estimate. Presets `V3_LIKE`, `V2_LIKE` | library |
| `fasteval.py` | Fast scripted catch test: catcher placed by 6-D IK, same protocol as `scripts/physics/catcher_test.py` | `python design/legacy/fasteval.py --scene models/scene_v3.xml --mode full` |
| `objective.py` | Fitness: mean catch fraction of the best 3 tilt/aim settings minus a mass penalty. Contact `stiff` (default) or `base`, optional soft liner | library |
| `optimize.py` | CMA-ES over `gen.py`. Logs `logs/opt_<run>.jsonl`. Its `CMA` class is reused by `hood_opt.py` and `replay_opt.py` | `python design/legacy/optimize.py --run rigid --workers 3 --gens 24` |
| `pick.py` | Copies the top K distinct designs of the `rigid`, `liner30` and `compact` runs into `candidates.json` | `python design/legacy/pick.py 4` |
| `validate_final.py` | Held-out validation: 60 unseen throws (seed 99), fixed aim errors, tilt x aim x error grid. Writes `logs/val_<label>_<contact>_<liner>.json` | `python design/legacy/validate_final.py <label> <scene.xml or candidate key>` |
| `plot_designs.py` | XZ and YZ cross-sections of parametric designs with the ball at rest | `python design/legacy/plot_designs.py out.png <label>=<candidate key or JSON>` |
| `hand.py` | Scores the reference scenes (`v3`, `v2t`) and a few hand-made shapes with `objective.py` | `python design/legacy/hand.py <name> [contact] [liner]` |
| `pipeline_check.py` | Builds a candidate the way `models/build_model.py` does (STL -> k-means tiles) to compare with the analytic tiles | `python design/legacy/pipeline_check.py <candidate key> [n_tiles]` |

### Hooded cup

| File | What | Run |
|---|---|---|
| `hood_gen.py` | `hooded_catcher` parameters -> MuJoCo collision model in about 1 s, no CAD. Drops pieces the window cut detaches | library |
| `hood_opt.py` | CMA-ES over `hooded_catcher` parameters. Logs `logs/hood_<run>.jsonl`; `--resume`, `--start top:<name>`, `--errs`, `--freeze` | `python design/legacy/hood_opt.py --run hoodA --workers 6 --gens 30` |
| `hood_pick.py` | Top 3 of runs `hoodA` and `hoodB` -> scenes in `gen/` and `logs/hood_top.json` | `python design/legacy/hood_pick.py` |
| `round2_pick.py` | Top k of any rigid (`opt_`) or hood (`hood_`) run -> scenes in `gen/` and `logs/round2_top.json` | `python design/legacy/round2_pick.py rigidE2 hoodL3` |
| `hood_export.py` | Exports every design in `logs/hood_top.json` to STEP, STL and JSON in `stl/hood/` (`.venv-cad`) | `.venv-cad/bin/python design/legacy/hood_export.py` |
| `hood_export_one.py` | Same for one design from `hood_top.json` or `round2_top.json` | `.venv-cad/bin/python design/legacy/hood_export_one.py hoodM_2` |
| `hood_export_safe.py` | Step-by-step export with timing, for shapes where the normal export runs out of memory | `.venv-cad/bin/python design/legacy/hood_export_safe.py hood_hoodB_3 [tol_mm]` |
| `hood_check.py` | Overlays `hood_gen` tiles on the real v3 STL (`figures/hood_check.png`) and scores v3 against two generated hoods | `python design/legacy/hood_check.py` |
| `lip_test.py` | Effect of a retaining lip on `hoodB_2` (0, 8, 14 mm) | `python design/legacy/lip_test.py` |
| `coarse_check.py` | Same design on coarser collision grids, for faster MJX training (led to `h1c`) | `python design/legacy/coarse_check.py [design]` |

### Replay-based co-design

| File | What | Run |
|---|---|---|
| `replay_eval.py` | Replays the policy's recorded catcher motion against any shape and applies the training env's catch rule. Needs `runs/catch_records/e2_stereo_ft_s_60fps.npz` from `scripts/eval/record_catches.py` (not in git) | `python design/legacy/replay_eval.py --scene models/scene_e2.xml` |
| `replay_opt.py` | CMA-ES over the `gen.py` shape (wider bounds) plus a built-in mount tilt and offset, scored by replay. `--scan` varies one parameter at a time | `python design/legacy/replay_opt.py --run coA --start rigidE2_2` |
| `replay_debug.py` | Checks the replay: how far the replayed ball drifts from the recorded one on a few caught throws | `python design/legacy/replay_debug.py` |

### Free-form deformation

| File | What | Run |
|---|---|---|
| `ffd.py` | Radial displacement field d(theta, z) (8 x 6 cubic B-spline, mm) and re-laid collision tiles. `catch/shape_field.py` must match it | library |
| `ffd_test.py` | Zero field reproduces the base design; random fields stay one watertight solid. Needs the replay records; writes `stl/ffdtest_<tag>_mm.stl` | `python design/legacy/ffd_test.py` |

### Probes and debugging

One-off checks. Several found something that shaped later work, noted below.

| File | What | Run |
|---|---|---|
| `probe_contact.py` | Ball vs one 2 mm tile: penetration, bounce and tunnelling for several liner contact settings | `python design/legacy/probe_contact.py` |
| `probe_contact2.py` | Stiffer ball contact with the same bounce. Gave the `stiff` contact (-150000 -71) that stops the ball tunnelling through thin walls | `python design/legacy/probe_contact2.py` |
| `chk.py` | Prints the v3 STL's watertightness, volume and bounds | `python design/legacy/chk.py` |
| `dbg_v3.py` | v3 under `base`, `liner` and `stiff` contact: caught or not, and where the ball ends up, per throw | `python design/legacy/dbg_v3.py` |
| `dbg_v3b.py` | Step-by-step trace of one throw on v3 | `python design/legacy/dbg_v3b.py <throw index>` |
| `failure_modes.py` | Sorts each throw into caught, bounced out, missed or unreachable. Found that most losses bounce back out through the window | `python design/legacy/failure_modes.py models/scene_h1.xml --tilt 15 --aim -20` |
| `bounce_trace.py` | Where lost throws go, with the arm moving in from its ready pose as in `catcher_test.trial` | `python design/legacy/bounce_trace.py models/scene_h1.xml --tilt 15 --aim -20` |
| `static_vs_moving.py` | Catcher parked at the catch pose vs arm moving in: the results barely differ | `python design/legacy/static_vs_moving.py` |

## Data

| Path | What |
|---|---|
| `candidates.json` | Parameter dicts of the parametric designs by key: `v3like`, `v2like`, `rigid_1..4`, `liner30_1..4`, `compact_1..4`, `rigidE2_2`. Written by `pick.py` |
| `logs/` | Records of past runs; see the patterns below |
| `stl/` | STLs of the parametric and hooded designs; see below |
| `figures/` | `candidates.png` (`rigid_1`, `compact_1`, `liner30_1` vs v3), `interim.png` (round-1 `rigid_1/2`, `liner30_1/2`), `ref_designs.png` (`v3like`, `v2like`, a hand-made hood), all from `plot_designs.py`; `hood_check.png` from `hood_check.py` |
| `gen/` | Generated MJCF scenes (`scene_<name>.xml`, `nero_catcher_<name>.xml`) from `gen.py` and `hood_gen.py`. Not in git; on Hugging Face. Rebuild the finalists' scenes with `hood_pick.py` or `round2_pick.py` |

Log file names (165 files):

| Pattern | Written by |
|---|---|
| `opt_<run>.jsonl`, `.out` | `optimize.py` runs: `rigid`, `liner30`, `compact` (round 1), `rigidE`, `rigidE2` (round 2), `rigidF` (round 3) |
| `hood_<run>.jsonl`, `.out` | `hood_opt.py` runs: `hoodA`, `hoodB`, `hoodL`, `hoodL2`, `hoodL3` (round 2), `hoodM` (round 3) |
| `hood_top.json`, `round2_top.json` | Finalists' parameters and scene paths, from `hood_pick.py` and `round2_pick.py`. Read by the export scripts, `lip_test.py`, `coarse_check.py` and `hood_opt.py --start top:` |
| `val_<label>_<contact>_<liner>.json` | `validate_final.py`: per tilt/aim/error `[caught, reachable, n]`. `val_hv_*` are the hood and round-2/3 finalists |
| `val_<label>_<contact>*.out`, `hv_<design>.out` | Console output of those validations (`run_val_*.sh`, `run_queue*.sh`, `hood_validate.sh`, `round2_validate.sh`) |
| `hand_<design>_<contact>_<liner>.txt` | `hand.py` via `run_hand.sh` |
| `replay_<run>.jsonl`, `.out`, `replay_<run>_scan.json` | `replay_opt.py` (search `coA`, scan `coS`) |
| `fm_<design>.out` | `failure_modes.py` on `h1`, `r1`, `v2t` |
| `lw_r1_<where>.out` | `run_linerwhere.sh`: `rigid_1` with the liner nowhere, everywhere, bowl only or floor only |
| `logs_<test>_<design>.txt` | `validate.sh` (fast test vs `catcher_test.py`) and `run_contact.sh` (contact models) on v3 and v2t |
| `pick_*.txt`, `pipe_rigid_1.out`, `coarse_*.out`, `*export*.out` | `pick.py`, `run_pipe.sh`, `coarse_check.py`, the hood exports |

STLs:

| Path | What |
|---|---|
| `stl/catcher_<key>.stl` | `gen.write_stl` output for a `candidates.json` key (`rigid_1`, `rigid_3`, `compact_1`, `liner30_1`, `liner30_2`, `rigidE2_2`, `v3like`): metres, several overlapping solids, for CAD reference |
| `stl/catcher_rigid_1_mm_merged.stl`, `stl/catcher_rigidE2_2_mm_merged.stl` | `rigid_1` and `rigidE2_2` merged into one watertight solid, in mm, ready to print. `rigidE2_2` is catcher `e2` |
| `stl/hood/` | Hood finalists (`hood_hoodA_1..3`, `hood_hoodB_1..3`, `hoodL3_2`, `hoodM_2`) as STEP, STL (mm) and JSON parameters. Read `stl/hood/README.md` first: all but `hoodM_2` have a loose lid and should not be printed |

## Launchers (`launch/design/`)

Same conventions as the other launchers (see `launch/README.md`). Outputs go to `design/legacy/logs/`.

| Launcher | What |
|---|---|
| `_cadvenv.sh`, `_deps.sh` | Create `.venv-cad/` (runs `env/setup.sh cad`); check what `.venv/` has |
| `smoke.sh`, `stltest.sh`, `probe.sh`, `hood_check.sh`, `hood_opt_test.sh` | Smoke tests of `optimize.py`, `gen.py` STL + MJCF, `chk.py`, `hood_check.py`, `hood_opt.py` |
| `validate.sh`, `run_contact.sh` | Fast test vs `catcher_test.py`; contact models on v3 and v2t |
| `run_opt.sh`, `run_compact.sh` | Round 1 searches `rigid`, `liner30`, `compact` |
| `run_queue1.sh`, `run_queue2.sh`, `run_queue3.sh` | Round 1: wait for the searches, `pick.py`, validate the picks |
| `run_val_base.sh`, `run_val_c.sh`, `run_val_liner_base.sh` | Validate v2t/v3, given candidate keys, v2t/v3 with a liner |
| `run_hand.sh`, `run_linerwhere.sh`, `run_pipe.sh` | `hand.py` designs; where a liner helps; `pipeline_check.py` |
| `mkstl.sh`, `plot.sh` | STLs and `figures/candidates.png` for the round 1 picks; `plot_designs.py` with any arguments |
| `hood_opt_run.sh`, `hood_opt_resume.sh` | Hood searches `hoodA`, `hoodB` (resume continues after an interruption) |
| `hood_validate.sh`, `hood_liner_check.sh` | Pick and validate the hood finalists; `h1` with and without a liner |
| `round2_run.sh`, `round2_hood.sh`, `round3_run.sh` | Round 2 (`hoodL2`, `rigidE2`; `hoodL3`) and round 3 (`hoodM`, `rigidF`) |
| `round2_validate.sh` | `round2_pick.py` + validation of a run's top 3: `bash launch/design/round2_validate.sh <run> ...` |

## What current code still uses from here

- `design/star/star_build.py` imports `gen.py`: the mass calibration (`gen.mass_cal_g` and `gen.volume_cm3` on
  `V3_LIKE`) and `gen.write_mjcf` to build star-cup scenes. Its temporary files go to `gen/`.
- `scripts/design/star_search.py` (the current cup search) uses the `CMA` class from `optimize.py`.
- `models/nero_catcher_r1.xml` loads its cup mesh from `stl/catcher_rigid_1.stl`.
- `catch/shape_field.py` is the JAX port of `ffd.py` and must match it; `scripts/design/shape_field_check.py` imports
  `ffd.py` to check.
- `docs/gallery/_build/render_designs.py` renders `stl/catcher_{rigid_1,rigid_3,compact_1,liner30_1}.stl`, and
  `docs/gallery/_build/make_charts.py` plots `logs/hood_hoodA.jsonl` and `logs/hood_hoodB.jsonl`.
- The training catchers `models/scene_r1.xml`, `scene_h1.xml`, `scene_h1c.xml` and `scene_e2.xml` are designs from
  these searches (`rigid_1`, `hoodB_2`, `hoodB_2` on a coarser grid, `rigidE2_2`).
