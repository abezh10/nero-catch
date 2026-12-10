# Hooded catcher: optimizer finalists

> **Do not print these (found 2026-11-24).** In every finalist the window cut runs through the whole hood a few mm
> below the dome top, so the top of the dome is a separate loose piece (the STL has 2 bodies). The simulator kept it
> as a floating roof, and the designs depend on it: without the lid, hoodB_2's held-out catch falls from 0.56 to 0.19
> (perfect aim 0.61 to 0.07). `design/legacy/hood_gen.py` now drops detached pieces and `design/legacy/hooded_catcher.py` removes
> them from the CAD. The best buildable design is now the rigid **rigidE2_2** (`design/legacy/stl/catcher_rigidE2_2_mm_merged.stl`,
> held-out 0.79 / 0.57 / 0.36 at 0 / 1.5 / 3 cm aim error). A new hood search (hoodM) runs with the fix.

These come from CMA-ES over `design/legacy/hooded_catcher.py` (`design/legacy/hood_opt.py`, runs hoodA/hoodB, 35 generations each).
Each design has a `.step` for CAD, an `.stl` for slicing, and a `.json` with the full `Params`.

Held-out static catch test (`launch/design/hood_validate.sh`): 60 throws the optimizer never saw, realistic ball contact,
1.5 cm aim error, mean of the best 3 tilt/aim settings.

| Design | Held-out catch | Est. mass (print + 10 g hardware) | Notes |
|---|---|---|---|
| hood_hoodB_2 | 0.56 (0.19 without the loose lid) | 152 g | Was recommended and trained on as `h1`/`h1c`; not buildable as one part. |
| hood_hoodB_3 | 0.57 | 143 g | Statistically tied with B2 (±0.06). OCC's smooth loft folds over on this shape, so no trustworthy STEP/STL was produced; params are in `.json` only. |
| hood_hoodB_1 | 0.53 | 149 g | |
| hood_hoodA_1 | 0.48 | 177 g | |
| hood_hoodA_2 | 0.46 | 163 g | |
| hood_hoodA_3 | 0.42 | 163 g | |
| *rigid_1 (earlier search)* | *0.52* | *127 g* | `design/legacy/stl/catcher_rigid_1.stl` |
| *v2t (current)* | *0.29* | | |
| *v3 (printed)* | *0.00* | 130 g | The roof blocks throws arriving at about 60° |

Mass is the simulator's estimate, scaled so that the printed v3 comes out at 120 g; weigh the real print.
Window edges are left sharp where OCC's fillet failed, so round them in CAD or sand them after printing.

## Round 3 (with the detached-piece fix)

hoodM (fresh search, detached pieces dropped in both simulator and CAD), held-out top-3 at 0 / 1.5 / 3 cm aim error:

| Design | Held-out | Sim mass | Solid PLA | Notes |
|---|---|---|---|---|
| hoodM_2 | 0.68 / 0.60 / 0.38 | 193 g | ~284 g | One solid (`hoodM_2.step/.stl`), 210 mm tall. Ties rigidE2_2 (0.79 / 0.57 / 0.36, ~150 g) within noise at almost twice the weight. |
| hoodM_1 | 0.68 / 0.46 / 0.28 | 134 g | | |
| hoodM_3 | 0.62 / 0.46 / 0.24 | 126 g | | |

The hood simulator's mass estimate is low for these tall designs (calibrated on v3); weigh prints.
