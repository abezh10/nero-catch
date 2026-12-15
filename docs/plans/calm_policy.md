# Calm catching policy plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a policy that works out early where it will meet the ball, moves there in one smooth motion, makes only
small late corrections, and holds still once the ball is in, giving up at most 2 points of catch rate (86.3% now).

**Architecture:** first fix what currently makes the policy wander: a biased and moving reward target, a meeting-point
input that ignores drag, heavy exploration noise and toothless effort penalties. Then try the cheap path, the same
end-to-end policy with real effort costs and smoothness regularisation. If that doesn't reach the targets below, build
the structured path: a planner (catch point, IK, minimum-jerk trajectory) with a small learned residual on top. Last,
close the gaps between the simulator and the live loop, whichever controller wins.

**Tech stack:** JAX/MJX env (`catch/cam_env.py`), Brax PPO (`catch/train_mjx.py`), numpy analysis scripts.

**Spec:** this file. Evidence comes from three read-only analyses run during planning (on
`runs/catch_records/e2_stereo_ft_s_60fps.npz`, the configs, logs and evals in `runs/`, and CPU IK checks on the MuJoCo
model). Their scripts are in the session scratchpad. Task 1 re-measures everything on `star_spec3_s`.

## Design

**What's wrong today** (older e2 policy, 2048 recorded throws; Task 1 re-measures the current one):
- The cup travels 2.4× the distance it needs: 63 cm of path for 26 cm net. It re-aims slowly rather than jittering:
  low-passing the path at 1 Hz only brings the ratio to 1.84. The median approach has 6 speed peaks, the RMS jerk is
  59× a minimum-jerk move's, and the cup is still moving at 0.18 m/s a full second after the catch.
- Of the extra path, 13 cm comes before the tracker locks (the policy moves on a prior guess), 24 cm in mid-flight, and
  13 cm in the last 0.4 s. That last part matches the tracker's remaining error (41/30/23 mm at 0.3/0.2/0.1 s), so it's
  needed. The savings are all early and mid-flight.

**Why** (all confirmed in the code):
1. **The reward chases a moving, wrong target.** `r_intercept` scores the cup against the true ball's *drag-free*
   path (`CatchMJX._predict`). That path misses where the ball really arrives by a median 148/92/53/28/11 mm at
   1.0/0.8/0.6/0.4/0.2 s before arrival, so a cup parked at the right spot early earns about a quarter of the reward.
2. **The policy's own meeting-point inputs ignore drag** (`_predict_acc` uses gravity + spin only), a bias of about
   6 cm at 0.4 s out. They are also sampled on a 25 ms grid, so the predicted point jumps up to ±8 cm along the path.
3. **Exploration noise is large and the effort penalties don't bite.** `star_spec3_s`'s action noise (std 0.39–0.49)
   is as big as its typical action (about 0.4), and actions add up into the joint targets. The Δa penalty mostly
   charges that noise, and the joint-speed penalty is about 0.001 per step.
4. **Nothing asks it to commit.** Any point on the path scores, so sliding along it is free.
5. **Throws arrive higher than intended.** The aiming shortcut in `reset` over-compensates for drag: at the aimed time
   the ball is a median 0.29 m above its target box (p90 0.54 m). Most catches therefore happen where the path
   enters the top of the arm's reach, and the ball is reachable for only about 0.06 s along its path. That's good news
   for "decide where and go": the catch point is nearly fixed by the reach once the path is known.

**Targets** (on the same 2048 throws as `runs/eval/final_headtohead.out`):
- catch ≥ 84%
- path/net ≤ 1.5
- peak cup speed ≤ 0.8 m/s
- cup speed 0.5 s after entry ≤ 0.05 m/s
- no more than 2 speed peaks at the median

**Approaches.**
- **A. Reshape the end-to-end policy.** Cheap: about 1 GPU-hour per run, no change to the interface. Expected to trim
  path/net from 2.3 to about 1.5 and cut jerk 2–5×, but there's no explicit commitment, and earlier reward changes
  on this converged policy barely moved it (`star_give_s`, `star_give2_s`: flat from step 0).
- **B. Planner + residual RL.** Commitment by construction: path/net 1.2–1.4 and peak speed about 0.6 m/s expected.
  The planner is plain numpy-able code that's easy to debug on the real arm. Costs more code, and the residual
  could re-learn the jitter if its bound is too loose.
- **Rejected:** absolute joint-position actions (worse sim-to-real in Aljalbout et al., RA-L 2024, and a from-scratch
  retrain); action repeat or 50 Hz control (adds lag exactly when the estimate is improving); a bigger squared-speed
  penalty (rewards creeping); penalising motion in the last 0.2 s (that's where catches are won); a fresh or
  privileged critic as done before.

**Pick:** fixes (Tasks 1–3) → A (Tasks 4–5) as the bar to beat → decision gate → B (Tasks 6–8) if A misses the targets
→ live-loop gaps (Task 9) for the winner. Task 9 can start any time after Task 3.

**Decision for you (affects every number):** fix the throw aiming (point 5) so balls arrive in the intended box? It
makes catches lower and gives the arm more choice. But it is a new benchmark, so `star_spec3_s` must be re-scored on
it (it won't be 86.3%). Recommendation: yes. Report both benchmarks during the transition, and replace the box with
measured real throws later (camera plan, Task 7).

## Global constraints

- New behaviour sits behind flags whose defaults reproduce today's runs exactly: `--reward v1|v2`, `--obs v2|v3`,
  `--aim shortcut|exact`, `--control policy|planner`. Old launchers must still work unchanged.
- Warm-start from `star_spec3_s` at lr 1e-4 and keep its critic. New observation inputs start at zero weight
  (`extend_obs_restore`). Never start a fresh critic on a warm-started policy: that is why the privileged critic failed
  (`priv_restore` forces `fresh_critic`; train catch fell from 83% to 33% in 2.6M steps).
- Each run: `launch/train/<run>.sh` + `runs/rl/<run>/` + a row in `runs/rl/README.md`. Results go in `runs/eval/`.
- A/B claims use the same throws for both systems (`scripts/eval/compare_runs.py`, Task 2) and a paired test. A
  single high training eval is not a result (star_spec4_s: 88.0% in training, 85.6% on fixed throws).
- At most one CPU evaluation next to a training run. Evaluations on CPU (`JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`).
- Verify each task by reading the diff and `python -m py_compile` on changed files (no linter or tests in the project).

## Review focus

- **Ball never seen, or lost mid-flight:** the policy has never trained on this (the tracker always locks within
  0.05–0.09 s in sim). It must hold the ready pose, not lunge at a prior guess. Task 9 adds such throws.
- **Pre-lock inputs that depend on the release time:** before the first detection the policy sees an average throw
  played forward from t = 0, and the tracker's starting velocity also uses t. The real loop knows neither. Task 9
  removes both.
- **Ball held but cup still moving:** the stillness term (Task 4) must switch on only once the ball is held, never
  while it's bouncing in the cup.
- **Planner goal jumping when the path grazes the edge of the reach:** cap the goal shift per re-plan (Task 7).
- **Penalty ramp state reset by the auto-reset:** `FreshAutoReset` resets only `c_*` keys, so the ramp counter must
  not start with `c_` (Task 4), or it restarts every throw.

---

### Task 1: Measure calmness, and record the current policy

**Files:**
- Modify: `scripts/eval/record_catches.py` (add `--design <json>` for star cups via `--catcher star`; save `qpos`
  (n, 260, 7), the deterministic action `act` (n, 260, 7) and the entry step)
- Create: `scripts/eval/calm_metrics.py`
- Modify: `scripts/README.md` (eval row)

**Interfaces:**
- Produces: `calm_metrics(rec: dict) -> dict[str, tuple[float, float]]` (median, p90). Keys: `path_ratio`,
  `path_ratio_1hz`, `commit_time_s`, `to_go_at_0p3_m`, `speed_peaks`, `jerk_ratio`, `rot_ratio`, `peak_speed`,
  `speed_after_0p5_s`, `dact_rms`. CLI: `python scripts/eval/calm_metrics.py <record.npz>` writes
  `runs/eval/calm_<run>.json` and prints a table.

- [ ] **Step 1:** extend `record_catches.py`, and record `star_spec3_s` on r3 with the seed and 2048 throws of
  `final_headtohead` (CPU, ~15 min).
- [ ] **Step 2:** write `calm_metrics.py`. Entry = ball within 6 cm of the cup centre or inside the cup; commit time =
  the end of the last cup move longer than 3 cm before entry; jerk ratio against a minimum-jerk move with the same
  distance and duration.
- [ ] **Step 3:** run it on both records (e2 and star_spec3_s). Add the baseline to `runs/eval/README.md`.
- [ ] **Step 4:** read the diff, `py_compile`, commit: "Measure how much the cup moves per catch".

### Task 2: Fixed-throw comparisons

**Files:**
- Create: `scripts/eval/compare_runs.py`

**Interfaces:**
- Consumes: `calm_metrics` (Task 1).
- Produces: CLI `compare_runs.py --a <run>[:design] --b <run>[:design] --n 4096 --seed 4242 [--env_flags "..."]`. It
  prints both catch rates, McNemar's p-value and the calm metrics side by side, and appends to
  `runs/eval/compare.out`.

- [ ] **Step 1:** write it, reusing the env and policy loading in `scripts/eval/ceiling_tests.py` and
  `record_catches.py`. Both systems see identical throws (same reset keys).
- [ ] **Step 2:** sanity run: `star_spec3_s` against itself gives p = 1.
- [ ] **Step 3:** commit: "Compare two policies on the same throws".

### Task 3: Fix the targets: reward, inputs, aiming, exploration

**Files:**
- Modify: `catch/cam_env.py`
- Modify: `catch/train_mjx.py` (`--reward`, `--obs v3`, `--aim`, `--entropy`, default 5e-3)
- Create: `launch/train/star_calm1_s.sh`

**Interfaces:**
- Produces:
  - `CatchCamMJX._meeting(p, v, c, side_fn) -> (P, t, vP, miss)`. It propagates with the tracker's `ballistic()`
    (nominal drag + spin) on the 64-point grid, then refines the closest approach with one parabolic step around the
    best grid point.
  - `info["c_true_path"]` (64, 6): the true ball path from reset (true drag `c_cdrag`, true spin `c_spin`,
    `spin_model`) at the same 64 times.

- [ ] **Step 1, `--reward v2`:** `r_intercept` and `r_align` use `c_true_path` until the ball first reaches the cup
  (`c_reached`), then fall back to today's terms.
- [ ] **Step 2, `--obs v3`:** the meeting-point inputs come from `_meeting` (with drag). Append the impact-point
  uncertainty (2×2 across the ball's direction, from `c_P` propagated to the meeting time, plus the time σ), the
  tracker's NIS (its consistency score) and the rejected-detection count. That's 3 (the 2×2) + 1 (time σ) + 1 + 1 = 6
  new inputs, all zero-weighted at restore.
- [ ] **Step 3, `--aim exact`:** solve the release velocity by shooting (2 iterations of the `catch/throws.py`
  `solve_release` idea, in JAX, with the true drag) so the ball passes through the sampled target at time T.
- [ ] **Step 4:** zero-shot checks on 2048 fixed throws (Task 2): `star_spec3_s` with `--obs v3` (the inputs shift),
  and with `--aim exact` (the new benchmark). Record both.
- [ ] **Step 5:** fine-tune `star_calm1_s` from `star_spec3_s` with `--reward v2 --obs v3 --entropy 1e-3` (and
  `--aim exact` if you said yes), 30M steps (~1 h GPU). Record it with calm metrics.
- [ ] **Step 6:** read the diff, `py_compile`, commit: "Fix the reward target, meeting-point inputs and throw aim".

### Task 4: Effort costs that bite (approach A)

**Files:**
- Modify: `catch/cam_env.py` (`effort`, `rot_effort`, `still`, `effort_ramp` arguments)
- Modify: `catch/train_mjx.py` (matching flags)
- Create: `launch/train/star_calm_w2_s.sh`, `star_calm_w5_s.sh`, `star_calm_w10_s.sh`

**Interfaces:**
- Produces: per-step penalty
  `ramp · (effort·|Δc| + rot_effort·|Δangle of cup axis| + still·|cup_v|² · [held for ≥ 10 steps])`.
  `ramp` goes from 0 to 1 over `effort_ramp` training steps, using a per-env step counter `ramp_steps` in `info` (no
  `c_` prefix, so it survives auto-resets). `|Δc|` is the plain distance, not its square, so one steady move is optimal.

- [ ] **Step 1:** implement. Defaults are all 0, so the reward is unchanged.
- [ ] **Step 2:** three runs from `star_calm1_s`, with `effort` ∈ {2, 5, 10} per metre, `rot_effort = 0.3·effort` per
  radian, `still = 2`, `effort_ramp` 12M, `cushion 0`, 30M steps each (~3 h GPU).
  - Why w ≈ 5: a catch is worth about 90 in discounted reward at decision time, so giving up 1.5 points of catch rate
    for 23 cm less path gives w ≈ 6.
- [ ] **Step 3:** compare each against `star_calm1_s` and `star_spec3_s` (Task 2). Pick the largest w that keeps
  catch ≥ 84%.
- [ ] **Step 4:** commit the code, launchers and README rows: "Add path, rotation and stillness costs".

### Task 5: Smooth mean actions (CAPS)

**Files:**
- Create: `catch/smooth_loss.py`
- Modify: `catch/train_mjx.py` (`--caps LAM_T,LAM_S`, default off)

**Interfaces:**
- Produces: `install_caps(lam_t: float, lam_s: float, eps: float = 0.05) -> None`. It wraps
  `brax.training.agents.ppo.losses.compute_ppo_loss` before `ppo.train` is called, adding
  `lam_t·‖μ(o_t) − μ(o_t+1)‖² + lam_s·‖μ(o) − μ(o + ε·N(0, 1))‖²` on the policy mean (normalised observations), after
  Mysore et al., "Regularizing Action Policies for Smooth Control with RL" (ICRA 2021).

- [ ] **Step 1:** implement, and check by printing that the extra loss terms are non-zero and finite in the first update.
- [ ] **Step 2:** run from the Task 4 winner with `--caps 0.1,0.05`, 30M steps (~1 h). Compare.
- [ ] **Step 3:** commit: "Add CAPS smoothness regularisation".

**Decision gate:** if the best of Tasks 3–5 meets all the targets, adopt it and skip to Task 9. Otherwise do Tasks 6–8.

### Task 6: Arm kinematics in JAX (approach B starts)

**Files:**
- Create: `catch/arm_kinematics.py`

**Interfaces:**
- Produces:
  - `ArmKinematics(mj_model)`, built once from the MjModel's joint axes and body offsets (the 7-joint chain to the
    `cup_center` site)
  - `.fk(q) -> (pos (3,), R (3, 3))`
  - `.ik(q0, pos, axis, q_pref, iters=3) -> q`: damped least squares with a `jacfwd` Jacobian, the redundant joint
    pulled toward `q_pref`, joints clipped 0.05 rad inside their limits

- [ ] **Step 1:** implement. Don't use `mjx.kinematics`: the cup has 216 tiles.
- [ ] **Step 2:** check against MuJoCo on 1000 random joint vectors (error < 1e-5 m) and IK convergence over the throw
  box, using a scratch script, not committed.
- [ ] **Step 3:** commit: "Add JAX forward and inverse kinematics for the Nero".

### Task 7: Catch planner and its scripted baseline

**Files:**
- Create: `catch/catch_planner.py`
- Create: `scripts/eval/planner_baseline.py`

**Interfaces:**
- Consumes: `ArmKinematics` (Task 6), `_meeting` and the tracker state (Task 3).
- Produces:
  - `pick_catch(x, P, q, plan) -> plan`. It predicts the tracker's path at 16 times, solves IK at each (warm-started
    from `plan.q_goal`), and takes the first reachable one with a 3 cm margin inside the reach. Cup axis: 10° past the
    ball's incoming direction toward the thrower. It re-plans only if the predicted closest approach misses the
    planned point by more than max(1 cm, 1.5 σ across the path), and moves the goal at most 5 cm per re-plan.
  - `plan_action(plan, q, c_target, t) -> a_plan`. A quintic in joint space from the planner's reference to
    `(q_goal, 0, 0)`, arriving 0.12 s before the catch, stretched until |q̇| + τ|q̈| ≤ 0.85 vmax. It commands
    `u = q_ref + τ·q̇_ref` (undoing the 70 ms filter), with `a_plan = clip((u − c_target)/(vmax·dt), −1, 1)`, and holds
    still once the ball is held.
  - `plan` is a dict of `c_plan_*` arrays in `info`: `q_goal`, `t_catch`, `p_catch`, `ref` (q, q̇, q̈).

- [ ] **Step 1:** implement. `CatchCamMJX(control="planner", residual_scale=0.0)` runs the planner alone.
- [ ] **Step 2:** `planner_baseline.py` on 2048 fixed throws, in three settings:
  - true ball state (`--sense perfect`): it should get near the 97.7% teacher; if not, the bug is in the planner
  - the camera tracker
  - both, with calm metrics

  Expected camera catch rate is 65–80%. Record the results.
- [ ] **Step 3:** commit: "Add the catch planner and its scripted baseline".

### Task 8: Residual policy on the planner

**Files:**
- Modify: `catch/cam_env.py` (`residual_scale`, `residual_penalty`; obs = v3 + cup code + `[q_goal − q, t_catch − t,
  p_catch − cup, a_plan, replanned]`)
- Modify: `catch/train_mjx.py` (`--control planner --residual_scale --residual_penalty`; zero the policy's last layer and
  set its noise to start at 0.05, then pass as `restore_params` with `restore_value_fn=False`. This is a fresh policy,
  so a fresh critic is fine here.)
- Create: `launch/train/star_plan_s.sh`

- [ ] **Step 1:** implement: `a = clip(a_plan + 0.25·tanh(net), −1, 1)`, reward = Task 3–4 reward − 0.05‖residual‖².
- [ ] **Step 2:** train 30M steps (~1 h), and if it's still rising, another 30M. Watch path/net during training, so the
  residual doesn't re-learn the jitter.
- [ ] **Step 3:** compare against the gate's winner and `star_spec3_s` (Task 2). Accept: catch ≥ 84%, path/net ≤ 1.5,
  peak speed ≤ 0.8 m/s.
- [ ] **Step 4:** commit: "Train a residual policy on the catch planner".

### Task 9: Close the sim-to-live-loop gaps (for the chosen controller)

**Files:**
- Modify: `catch/cam_env.py`, `catch/train_mjx.py` (`--live_gaps`, default off)

- [ ] **Step 1:** behind `--live_gaps`:
  - a random 0–1 s wait before release
  - a tracker start that doesn't use the release time (velocity prior without `t_hat`)
  - neutral ball inputs (zeros, lock = 0) before the first detection
  - 5% of throws never seen and 3% lost mid-flight, rewarded for holding the ready pose
  - control-period jitter of ±2 ms
  - joint feedback one step old
  - command delay 0–3 steps
- [ ] **Step 2:** fine-tune the winner with it (~1 h). Accept a loss of ≤ 2 points in sim: these are failures that sim
  hid.
- [ ] **Step 3:** commit: "Train with the live loop's timing and dropouts".

### Later, only if triggered

- **Privileged critic, done right:** pad the old critic's first layer for the extra inputs and keep it
  (`restore_value_fn=True`). Only if Tasks 3–5 plateau. Expect at most 0–2 points.
- **History input:** the last 4 impact predictions (30 ms apart) + NIS, zero-weighted. Only if Task 3's uncertainty
  inputs help.
- **Arm-response ceiling test (10 min CPU):** evaluate with `c_tau` ×0.5 and the speed limit ×1.3. If it gives more
  than 2 points, check whether the 70 ms filter is the Nero's `move_js` smoothing and can be bypassed.
- **Cameras tilted up 5°:** 5.4% of throws leave the top of a frame near the apex (they catch 39% vs 62%), worth
  about 0.4 points. Check with `ceiling_tests.py` camera-elevation sweep before changing `CAM_EL`.
- **Not doing:** longer training, bigger nets or learning-rate sweeps (every camera fine-tune is flat while the
  true-state teacher with the same setup climbs to 97.7%: information is the limit, not optimisation); arm adaptation
  (fixing the arm to nominal gives only +0.8 points); pure DAgger from the true-state teacher again; entry-angle
  rewards against bounce-outs (at a fixed aim offset the angle doesn't matter).

## Time and compute

| Task | Claude | Compute |
|---|---|---|
| 1 Calm metrics | ~1.5 h | ~15 min CPU per record |
| 2 Fixed-throw comparisons | ~45 min | ~10 min CPU per comparison |
| 3 Fix targets | ~2 h | 2 zero-shot evals (~20 min CPU) + 1 h GPU |
| 4 Effort costs | ~1 h | 3 h GPU + 3 comparisons |
| 5 CAPS | ~1 h | 1 h GPU |
| 6–8 Planner + residual (if needed) | ~6–8 h | ~2–3 h GPU + CPU baselines |
| 9 Live-loop gaps | ~1.5 h | 1 h GPU |
