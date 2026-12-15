# Cup shape plan: rings at several heights, and alternatives to the tiles

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a cup shape family that can do things the current star code can't (lean, hook its lip back inward, later
bend), searched with the calmer policy in the loop, plus a measured decision on whether to replace the collision tiles.

**Architecture:** today's star cup is already "rings of points at several heights joined by splines": 8 radii at each
of 6 heights, a rim height at 8 angles and a floor radius (57 numbers, `catch/star_cup.py`). The rings are always
centred on the cup axis, and each sits at a fixed share of the rim height, so the wall can lean only by changing radii
and can never fold back down. The new "loft" family keeps all 57 numbers and adds 6 ring offsets (lean toward or away
from the thrower) and 5 free ring heights (non-monotone heights fold the top of the wall back down into a hooked lip):
68 numbers. With the extras at their defaults it is exactly r3, so the search can start from r3. The physics still sees
the cup as 216 box tiles placed on the surface, so nothing in the MJX model changes. Tiles turn out to be within
0.9 mm (95th percentile) of the exact wall on r3, so replacing them is only about speed, and is decided by a
benchmark (Task 1).

**Tech stack:** JAX (`catch/star_cup.py`), MJX, CMA-ES (`scripts/design/star_search.py`), trimesh/manifold3d for STL.

**Spec:** this file. Example figures of the options were made during planning (throwaway scripts in the session
scratchpad). Task 3 regenerates them from the real code.

## Design

**Why.** The arm's wrist range limits how far the cup can tilt to face a throw ("higher catches are blocked by joint
6's narrow range", `catch/throws.py`). A cup whose mouth already leans toward the thrower needs less wrist motion,
which also helps the calmer policy. A lip that hooks back inward stops balls that bounce up the wall from leaving; the
current code can only curl the lip inward, never down. The r3 round showed the lumps on the wall matter (smoothing
them lost 1.6–6.8 points), so the new family must keep every degree of freedom r3 has.

**Goals.**
- Loft family: 57 + 6 + 5 = 68 numbers, r3 exactly representable, same 216 tiles, printable, ≤ 250 g.
- A co-design round with the loft family, scored by the calm policy from `docs/plans/calm_policy.md`.
- A benchmark-backed decision on exact contact versus tiles.

**Non-goals.** Topology changes (holes, baffles, a second wall); ribs (round 4: no gain); a foam liner.

**Anti-goals.** A search winner that only works because of a simulation artefact (the foam liner and floating-lid
lessons): every winner gets a drop test and a printability check before it's called a result. A shape the printer
can't make: hooked lips are overhangs, so the printability check is part of the code family, not an afterthought.

**Approaches (shown as example figures).**
- **A. Loft (your idea, extended): pick.** Rings at several heights with spline-joined points, plus per-ring lean and
  free heights. It contains r3, reuses the tile and STL machinery (any surface on a (θ, s) grid works), and adds 11
  numbers, so CMA-ES stays in its comfortable range (<100).
- **B. Rings swept along a bent spine.** A J-shaped cup whose pocket can't see out of its mouth. Strongly bent shapes
  take few numbers, but r3 isn't exactly representable (its rings are horizontal, a sweep's are perpendicular to the
  spine). Deferred: try it only if the loft search pushes the lean offsets to their limits.
- **C. Exact ball-vs-surface contact instead of tiles.** The only thing that touches the cup is one sphere, so contact
  can be computed directly from the spline surface (closest point → penetration → restitution impulse), with no
  tiles. This would let any representation in without a tile grid, and could make training faster: halving h1's tiles
  (554 → 244) doubled training speed. But it means writing and calibrating our own contact model. Decided by Task 1.

## Global constraints

- Code lengths decide the family, following the existing rib pattern: radial 57 (`N_CODE`), loft 68 (`N_CODE_LOFT`),
  rib 69 (`N_CODE_RIB`). One helper `family(u)` in `star_cup.py` does the dispatch; nothing else reads lengths.
- Tile count stays `NTT × NST = 216` (+ floor). `models/scene_star.xml` remains the template for both families.
- Loft extras: offsets `cx_k ∈ [-0.03, 0.03]` m for the 6 rings (code 0.5 = 0); ring heights `h_k ∈ [0, 1.15]` as a
  share of the rim height for rings 1–5 (ring 0 is the floor edge, fixed at 0). The defaults `h_k = k/5` and `cx_k = 0`
  reproduce the radial design exactly.
- Printability: inner-wall clearance ≥ ball diameter + 4 mm wherever the ball must pass; wall self-clearance ≥
  2 × `WALL_T`; overhang ≤ 60° from vertical when printed rim-up, except a hooked lip ≤ 15 mm deep (printed with
  supports); mass ≤ 250 g.
- Verify each task by reading the diff and `python -m py_compile` on changed files (no linter or tests in the project).
  Evaluations and training runs are the measurements, and every number goes in `runs/eval/` or `runs/rl/`.

## Review focus

- **Hooked lip below the ball's entry path:** a fold that narrows the mouth below the ball diameter must be rejected
  by the printability check, not found by the search.
- **`inside()` for folded walls:** a horizontal slice can cross the wall twice in the hook band. "Held" must mean the
  ball is in the main cavity, not wedged in the fold.
- **Rest point for leaning cups:** with offsets, the ball rests off the flange axis. `rest_point()` must search the
  leaned axis, or the "held" check and the observation's `cup_center` are wrong.
- **Mass of leaning, tall designs:** the mass model scales tile area. Check it against the trimesh volume of `mesh()`
  for 10 random loft designs (within 5%).
- **Warm start across code lengths:** the 11 new policy inputs must start at zero weight (`extend_obs_restore` in
  `catch/train_mjx.py`), so the restored policy behaves exactly as before at step 0.

---

### Task 1: How much do the tiles cost? (decides approach C)

**Files:**
- Modify: `scripts/checks/mjx_bench.py` (add `--no_cup_collision`: set contype/conaffinity of every `cup_col*` geom to 0)

- [ ] **Step 1:** benchmark `models/scene_star.xml` with and without cup collisions at batch 4096, with the GPU free.
- [ ] **Step 2:** write the two numbers and the ratio into `runs/eval/README.md` (new row) and the log into
  `runs/eval/tile_cost.out`.
- [ ] **Step 3:** decision. If the ratio is ≥ 1.5×, add exact contact as a follow-up plan, written after Tasks 2–5 so
  it works for the loft family. If it's below 1.5×, keep the tiles and close approach C.
- [ ] **Step 4:** commit: "Measure the training cost of the cup's collision tiles".

### Task 2: Loft family in `catch/star_cup.py`

**Files:**
- Modify: `catch/star_cup.py`
- Modify: `catch/README.md` (one line on the loft family)

**Interfaces:**
- Produces:
  - `N_CODE_LOFT = 68`, `family(u) -> "radial" | "loft" | "rib"`
  - `split_loft(u) -> (R (8,6), H (8,), rf, cx (6,), h (6,))`, with `h[0] = 0`
  - `surface(u, theta, s)`, unchanged signature: for loft codes the wall point at (θ, s) gets the offset spline `cx(s)`
    added to x, and height `Z_FLOOR + h(s)·(H(θ) − Z_FLOOR)`, where `h(s)` is the clamped spline through `h_k`
  - `inside(u, X) -> bool`, generalised as in Step 2
  - `rest_point(u)`, searching along the leaned axis `(cx(s), 0, z)`
  - `random_code(key, spread, family="radial")`, where loft extras are drawn around their defaults with the same spread
  - `to_loft(u57) -> u68` (defaults filled in)
  - `printable(u) -> (bool, list[str])` (the constraints above)

- [ ] **Step 1:** add the layout constants and `split_loft`, `family`, `to_loft`. `split` keeps working on the first 57
  numbers of any code.
- [ ] **Step 2:** `surface` and `inside`. For loft codes, `inside` takes the point's height, finds the lowest s where
  the wall at the point's angle reaches that height, and compares the point's distance from the leaned axis with the
  wall radius there. Points above the first height maximum of `h(s)` (the hook band) count as outside.
- [ ] **Step 3:** `rest_point` and `printable`. `mass_g` and `mesh` need no change (they go through `surface`), but
  check the mass against the trimesh volume for 10 random loft codes (Review focus).
- [ ] **Step 4:** check, by script in the scratchpad (not committed), that `surface(to_loft(r3), ...)` equals
  `surface(r3, ...)` to within 1e-6 m, and that the tiles agree too.
- [ ] **Step 5:** read the diff, `py_compile`, commit: "Add the loft cup family: ring offsets and free ring heights".

### Task 3: Env, search and build tools accept loft codes

**Files:**
- Modify: `catch/cam_env.py`: `star_center`/`star_code` of length 68 select the loft family. The observation adds
  `SC.code_obs(u)` of the matching length.
- Modify: `catch/train_mjx.py`: `--star_family radial|loft` (default radial). With `--restore` from a 57-input
  checkpoint, call `extend_obs_restore` for the 11 extra inputs.
- Modify: `scripts/design/star_search.py`: `--family loft` (CMA-ES over 68 numbers; `printable()` failures score −1
  like over-mass designs).
- Modify: `design/star/star_build.py`: sections, STL export and 3D figure for loft codes (the figure is the ring view
  used in the planning examples: rings, points, the lofted wall and a y = 0 cut).
- Create: `design/star/designs/r3_loft.json` (= `to_loft(r3)`).

- [ ] **Step 1:** make the changes. Check that `star_spec3_s` restored into a loft env with `r3_loft.json` scores the
  same as on r3 (1024 throws, `ceiling_tests.py --design design/star/designs/r3_loft.json`): 86.4% ± 1.
- [ ] **Step 2:** render the r3 ring view and a random-loft sheet into `design/star/figures/loft_examples.png`.
- [ ] **Step 3:** read the diff, `py_compile`, commit: "Train, search and build loft cups".

### Task 4: Loft co-design round (after the calm policy exists)

**Files:**
- Modify: `launch/pipelines/chain_round.sh`: optional 5th argument `FAMILY` (radial | loft), passed to training
  (`--star_family`) and the search (`--family`).
- Outputs: `runs/rl/star_sc<N>_s/`, `runs/star_search/r<N>*`, `design/star/designs/r<N>_best.json`,
  `runs/rl/star_spec<N>_s/`, `runs/eval/r<N>_vs_r3.out`.

- [ ] **Step 1:** `bash launch/pipelines/chain_round.sh 6 design/star/designs/r3_loft.json <calm policy run> 0.05 loft`
  (~3 h GPU).
- [ ] **Step 2:** check the winner: `printable()`, a drop test (`scripts/physics/drop_test.py` with the winner's scene),
  section plot. Record the head-to-head in `runs/eval/README.md` and the runs in `runs/rl/README.md`, and add the
  calmness numbers from the calm-policy plan next to catch rate.
- [ ] **Step 3:** commit the logs, configs, design and README rows: "Round 6: loft cup with the calm policy".
- [ ] **Step 4:** decision. If the winner's lean offsets sit at ±0.03 m on 3 or more rings, write a follow-up plan for
  approach B (bent-spine sweep). If the winner beats r3 + calm policy by less than 2 points on 2048 throws, keep r3.

## Time and compute

| Task | Claude | Compute |
|---|---|---|
| 1 Tile cost benchmark | ~20 min | ~5 min GPU |
| 2 Loft family | ~2 h | — |
| 3 Env, search, tools | ~2 h | ~10 min CPU eval |
| 4 Co-design round | ~30 min | ~3 h GPU + 2 CPU evals (~20 min) |
