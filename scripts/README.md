# scripts/

Command-line tools, grouped by job. Run them from the repo root inside WSL (`source .venv/bin/activate`);
most take `--help`. Scripts can import each other by bare module name (e.g. `from watch_policy import load_policy`):
each one puts every `scripts/<group>/` folder on its path.

| Folder | Use it to | Main entry points |
|---|---|---|
| `eval/` | Measure a trained system: catch rate, where catches are lost, sensitivity | `ceiling_tests.py` (catch rate + ceilings; `--calib`, `--det`, `--cam_y` sweeps), `cam_sweep.py`, `diagnose.py`, `star_robust.py`, `tracker_bench.py`, `mass_sweep.py`, `cushion_diag.py`, `record_catches.py` (every step of every throw, `--design`, `--env`), `calm_metrics.py` (how much the cup moves per catch), `compare_runs.py` (two records on the same throws, paired test), `cam_check.py` |
| `design/` | Search and check star-cup designs | `star_search.py` (CMA-ES with the policy in the loop), `slice_mass.py` (printed mass from OrcaSlicer: Bambu P1S, PLA, support left out), `star_top.py` (re-score the best), `star_spread_check.py`, `rib_check.py`, `shape_field_check.py`, `star_e2like.py` |
| `physics/` | Physics calibration and scripted (non-RL) feasibility tests | `bounce_cal.py`, `drop_test.py`, `feasibility.py`, `give_feasibility.py`, `reach_map.py`, `scoop_test.py`, `catcher_test.py`, `throw_preview.py` |
| `viz/` | Watch and record | `watch_policy.py` (live, also the shared policy loader), `watch_grid.py`, `camera_view.py` (webcam view), `star_reel.py`, `best_reel.py`, `watch_throws.py`, `view.py`, `rl_watch.py` (old SB3 runs) |
| `cameras/` | Make webcam data to measure the ball detector: rendered frames with known ball positions | `make_render_jobs.py` (per-frame camera, ball and arm poses from recorded throws); formats in [`cameras/README.md`](cameras/README.md) |
| `checks/` | Smoke tests and benchmarks of the environments and MJX | `env_smoke.py`, `mjx_check.py`, `mjx_env_smoke.py`, `mjx_bench.py`, `mjx_profile.py`, `mjx_batch.py`, `mjx_variants.py`, `mjx_pershape_check.py`, `shape_env_check.py`, `star_env_check.py`, `grid_profile.py`, `render_bench.py`, `wsl_check.sh` |
| `train/` | Training extras beyond `catch/train_mjx.py` | `distill.py` (teacher-student DAgger) |
| `sync/` | Mirror the project to Hugging Face | `hf_sync.py` (upload everything git leaves out; `--move` replays a reorganisation on the Hub) |

Training itself is `python -m catch.train_mjx ...`; the exact command for every run is in `launch/train/<run>.sh`
(the few exceptions are listed at the end of [`runs/rl/README.md`](../runs/rl/README.md)).
