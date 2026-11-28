# design_opt/

Catcher (cup) design. The current design is the round-3 star cup.

| Path | What |
|---|---|
| `star_build.py` | Star cup: design code -> MuJoCo scene, mass, printable STL (geometry itself is in `catch/star_cup.py`) |
| `star_designs/` | Design codes of the round winners (`r3_best.json` = current) |
| `stl/` | Printable STLs (`star_r3_best_mm.stl` = current; older parametric and hooded designs, `hood/`) |
| `figures/` | Plots of designs, sections and checks |
| `logs/` | Results of design searches, validations and sweeps (`sense_sweep.out`, `baseline_sweep.out`, `r3_vs_r4.out`, ...) |
| `launch/` | Shell launchers for the earlier CPU optimizers and validations |

Earlier generations (kept, still runnable; superseded by the star cup):
- Parametric rigid catcher, CMA-ES on a scripted catch test: `gen.py`, `objective.py`, `optimize.py`, `fasteval.py`, `pick.py`, `validate_final.py`, `plot_designs.py`.
- Hooded catcher optimizer: `hood_gen.py`, `hood_opt.py`, `hood_pick.py`, `hood_export*.py`, `hood_check.py`.
- Replay-based evaluation (moving catcher from recorded policy paths): `replay_eval.py`, `replay_opt.py`, `replay_debug.py`, `round2_pick.py`.
- Free-form deformation (matches `catch/shape_field.py`): `ffd.py`, `ffd_test.py`.
- One-off probes and debugging: `probe_contact*.py`, `dbg_v3*.py`, `chk.py`, `coarse_check.py`, `lip_test.py`, `hand.py`, `failure_modes.py`, `static_vs_moving.py`, `bounce_trace.py`, `pipeline_check.py`.

Generated scenes go to `design_opt/gen/` (not in git; on Hugging Face).
