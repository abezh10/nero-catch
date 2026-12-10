# models/

Generated MuJoCo scenes: the Nero arm with one catcher cup on its flange, a tennis ball and the floor. Rebuild them
with the tool in the table instead of editing them by hand.

`--catcher X` (in `catch/train_mjx.py` and the scripts) loads `models/scene_X.xml`: `catch/mjx_env.py` reads it, and
`catch/cam_env.py` (webcam env) gets it from there. The old CPU env `catch/legacy/env.py` reads the same file.

Each catcher has two files:
- `nero_catcher_X.xml`: arm (joints, position actuators, inertias) + cup body (mass, collision geoms, `cup_center`
  site where a held ball rests).
- `scene_X.xml`: includes it and adds the floor, light, ball (free joint, contact settings) and a side camera.

Collision is mostly thin box "tiles" written straight into `nero_catcher_X.xml`, which keeps MJX training fast. The
webcam env randomizes the cup mass per throw (`mass_range` in `catch/cam_env.py`), so the XML mass is only nominal.

## Catchers

Newest first. Paths are relative to the repo root.

| Catcher | Cup | Source geometry | Built by | Runs (`runs/rl/`) | Status |
|---|---|---|---|---|---|
| `star` | Star-cup family: any smooth wall around the cup axis (57-number code), 216 wall tiles + floor | `catch/star_cup.py`; this file is the all-0.5 template design | `design/star/star_build.py --template` | `star_sc1/2/3/5_s`, `star_spec_s`, `star_spec3_s`, `star_spec3_cal_s`, `star_spec_priv_s`, `star_teacher_s`, `star_give_s`, `star_give2_s`, `star_student_s_*` | **Current.** Template only: the env replaces the tiles with each throw's design (`--star_code` / `--star_center`); only the tile count matters |
| `star_rib` | Star cup + up to 2 internal ribs (69-number code) | `catch/star_cup.py` (template) | `design/star/star_build.py --template_rib` | `star_sc4_s`, `star_spec4_s` | Round-4 rib cup. Not better than r3 (85.6% vs 86.6% on the same throws) |
| `r3` | Round-3 star-cup winner as a fixed scene (247 g with hardware) | `design/star/designs/r3_best.json` (printable: `design/star/stl/star_r3_best_mm.stl`) | `star_build.write_model(u, "r3")` (Python call, no command-line option) | none (training uses `star` + `--star_code`) | Current cup. Used by the real-rig tools `rig/cameras/calib_extrinsics.py` and `rig/cameras/ball_detector.py` |
| `e2` | rigidE2_2: round-2 winner of the parametric rigid-cup search, 214 tiles | Params `rigidE2_2` in `design/legacy/candidates.json`; printable `design/legacy/stl/catcher_rigidE2_2_mm_merged.stl` | `design/legacy/gen.py` (`write_mjcf`), copied in | `e2_stereo_ft_s`, `e2_stereo_pc_s`, `e2_60m_s` | Best cup before the star cup (68.4% vs 86.3% on the same throws) |
| `h1c` | Hood-optimizer winner hoodB_2, 12 x 16 grid (244 tiles) | `design/legacy/stl/hood/hood_hoodB_2.json` (`design/legacy/hooded_catcher.py` params; STEP/STL alongside) | `design/legacy/hood_gen.py` (`write_scene`, 12 stations x 16 points, `models_dir=models`) | `h1c_stereo_ft_s` | Dropped: depends on a dome lid that the window cut detaches, so it cannot be printed as one part |
| `h1` | Same part, 18 x 24 grid (554 tiles) | as `h1c` | `design/legacy/hood_gen.py` (`write_scene`, default grid) | `h1_stereo_ft_s` | Replaced by `h1c` (about half the training speed) |
| `r1` | rigid_1: wide shallow dish, inward lip, small visor (earlier parametric search) | Params `rigid_1` in `design/legacy/candidates.json`; `design/legacy/stl/catcher_rigid_1.stl` | `design/legacy/gen.py` (`write_mjcf` with the STL as visual mesh), copied in | none (`launch/train/train_gpu_r1_ft_s.sh` was never run) | Scripted tests only. Its visual mesh is `design/legacy/stl/catcher_rigid_1.stl` (relative path; it was an absolute path to the original machine until 2026-12-10) |
| `v3` | Printed redesign: deeper cone bowl, taller hood with a roof, 200 tiles | `design/manual/catcher_v3.stl` | `models/build_model.py v3` | `v3_stereo_ft`, `v3_stereo_ft_s`, `v3_stereo_pc_s` | Superseded: cannot catch with realistic contact (the roof blocks throws). Keep it: `gen.py`, `hood_gen.py` and `star_build.py` copy the arm from `nero_catcher_v3.xml` / `scene_v3.xml` |
| `v2w15` | v2 with its opening widened 1.5x (x/y scaled), 240 tiles | `design/manual/catcher_v2_w150.stl` | `models/build_model.py v2w15` | none | Experiment: scripted catch test only (`archive/oneoff_commands/_cmd_widescript.sh`) |
| `v2w13` | v2 with its opening widened 1.3x, 200 tiles | `design/manual/catcher_v2_w130.stl` | `models/build_model.py v2w13` | none | As `v2w15` |
| `v2t` | Hooded v2 catcher, 160 surface tiles (fast enough for MJX) | `design/manual/catcher_v2.stl` | `models/build_model.py v2t` | `v2t_gpu`, `v2t_cam`, `v2t_cam_mix`, `v2t_stereo*` (6 runs) | Superseded by `e2` |
| `v2` | Hooded v2 catcher, 362 convex parts (CoACD) | `design/manual/catcher_v2.stl` | `models/build_model.py v2` | `v2_ppo` | CPU era only; too slow for MJX (`v2t` is the tiled version) |
| `v1` | Original axisymmetric cup, collision as rings of boxes from its profile | `design/manual/Nero_Catcher_Cup.stl` | `models/build_model.py v1` | `v1_ppo`, `v1_gpu` | First cup; superseded |

`scene.xml` (no suffix) is a copy of `scene_v2.xml`, written by `models/build_model.py` whenever it builds `v2`. It is the
default scene of the preview and physics scripts (`scripts/physics/drop_test.py`, `bounce_cal.py`, `reach_map.py`,
`throw_preview.py`, `scripts/viz/watch_throws.py`, `scripts/checks/mjx_check.py`).

Scripts that score one star design (`ceiling_tests.py --design`, `camera_view.py`, `star_reel.py`, ...) write a
temporary `scene_<name>.xml` here through `star_build.write_model` and delete it when done.

## assets/

| Path | What |
|---|---|
| `assets/nero/` | Arm meshes (`base_link.stl`, `link1.stl`...`link7.stl`, `flange.stl`), copied from the AgileX URDF by `models/build_model.py` |
| `assets/catcher/cup_<catcher>.stl` | Visual meshes for `v1`, `v2`, `v2t`, `v2w13`, `v2w15`, `v3`: copies of the sources in `design/manual/` |
| `assets/catcher/v2_parts/` | The 362 convex collision parts of `v2` (`source.txt` = cache key; `build_model.py` reuses the parts while the STL is unchanged) |

The other catchers (`e2`, `h1`, `h1c`, `r3`, `star`, `star_rib`) have no mesh here: their collision tiles are box
geoms in the XML, and they have no visual mesh.

## models/third_party/

`models/build_model.py` reads the arm from the AgileX URDF in `models/third_party/agx_arm_urdf/` (`nero/urdf/nero_description.urdf`
and `nero/meshes/`). It is not in git: get it from the Hugging Face mirror or with
`git clone https://github.com/agilexrobotics/agx_arm_urdf models/third_party/agx_arm_urdf`. Only `build_model.py` needs it.
The generated XMLs already contain the arm, and the other builders take it from `nero_catcher_v3.xml`.
