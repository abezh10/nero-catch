# Hooded catcher: optimizer finalists

These come from CMA-ES over `tools/hooded_catcher.py` (`design_opt/hood_opt.py`, runs hoodA/hoodB, 35 generations each).
Each design has a `.step` for CAD, an `.stl` for slicing, and a `.json` with the full `Params`.

Held-out static catch test (`design_opt/hood_validate.sh`): 60 throws the optimizer never saw, realistic ball contact,
1.5 cm aim error, mean of the best 3 tilt/aim settings.

| Design | Held-out catch | Est. mass (print + 10 g hardware) | Notes |
|---|---|---|---|
| **hood_hoodB_2** | **0.56** | 152 g | **Recommended. Installed as training catcher `h1`.** |
| hood_hoodB_3 | 0.57 | 143 g | Statistically tied with B2 (±0.06). OCC's smooth loft folds over on this shape, so no trustworthy STEP/STL was produced; params are in `.json` only. |
| hood_hoodB_1 | 0.53 | 149 g | |
| hood_hoodA_1 | 0.48 | 177 g | |
| hood_hoodA_2 | 0.46 | 163 g | |
| hood_hoodA_3 | 0.42 | 163 g | |
| *rigid_1 (earlier search)* | *0.52* | *127 g* | `design_opt/stl/catcher_rigid_1.stl` |
| *v2t (current)* | *0.29* | | |
| *v3 (printed)* | *0.00* | 130 g | The roof blocks throws arriving at about 60° |

Mass is the simulator's estimate, scaled so that the printed v3 comes out at 120 g; weigh the real print.
Window edges are left sharp where OCC's fillet failed, so round them in CAD or sand them after printing.
