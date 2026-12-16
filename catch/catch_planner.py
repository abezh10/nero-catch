"""Catch planner: decide where to catch from the predicted ball path, then move there in one smooth joint-space arc
(approach B of docs/plans/calm_policy.md). Runs inside the jitted env, once per 10 ms control step.

Each step:
  1. No plan yet: from the very first step (before the tracker locks, its prior is a typical throw, so the cup starts
     turning toward a typical catch pose early; the wrist turn takes most of the time), solve IK at every sample of the
     predicted path (25 ms apart) and take the earliest one the cup can reach with MARGIN to spare and get to in time
     (earliest = shortest prediction horizon, so the smallest prediction error); if none is in time, the least late
     one, so the arm starts moving at once and re-plans slide the goal as the estimate firms up.
  2. Plan held: re-plan only if the path now misses the planned point by more than max(1 cm, 1.5 sigma). The new point
     is the path's closest approach to the old one, at most STEP_MAX away, so the goal slides instead of jumping. If
     IK can't reach the slid point (often, as the estimate settles: the goal moves ~35 cm after lock), it jumps to
     the reachable, on-time path sample nearest the old goal instead.
  3. Reference: a quintic in joint space from the reference's current state to (q_goal, 0, 0), arriving LEAD s before
     the catch, stretched until |qd| + tau |qdd| <= SPEED vmax. The command u = q_ref + tau qd_ref undoes the arm
     controller's smoothing (time constant tau); the action asks the joint target to jump to u.
Once the ball is in the cup the arm holds still.
"""
import jax
import jax.numpy as jp

from catch.cam_env import closest   # the meeting-point search behind the policy's inputs

REACT = 0.05         # s: earliest catch time considered
LEAD = 0.12          # s: the cup arrives this long before the ball
MARGIN = 0.03        # m: the catch point must stay reachable this far further out
STEP_MAX = 0.05      # m: most a re-plan moves the goal
SPEED = 0.85         # share of each joint's top speed the reference may use
POS_TOL = 0.01       # m: IK counts as reaching a point within this
COS_FACE = 0.7       # the cup's opening within ~45 degrees of facing the ball
TILT_UP = 0.19       # rad (11 deg): the opening points this much more upward than straight back along the ball's path,
                     # as the learned policy holds it at entry; head-on, the ball rebounds straight out
TRAVEL_AZ = -1.5708  # rad: the ball's travel across the cup, as an angle in the cup's xy plane (0 = toward +x, the
                     # back). -90 deg is how the learned policy turns the cup and within the wrist's +-90 deg; toward the
                     # front (+-180 deg) only 10% stay in


def new_plan(q0):
    """Planner state for info (c_plan_*): no goal yet, reference resting at q0."""
    z = jp.zeros_like(q0)
    return {"c_plan_on": jp.array(False), "c_plan_q": q0, "c_plan_p": jp.zeros(3), "c_plan_t": jp.array(0.0),
            "c_plan_ref": jp.stack([q0, z, z]), "c_plan_new": jp.array(False), "c_plan_a": z}


def _quintic(q0, v0, a0, q1, T):
    """Per-joint coefficients of the quintic from (q0, v0, a0) to (q1, 0, 0) over T s."""
    d = q1 - q0
    return (q0, v0, a0 / 2, (20 * d - 12 * v0 * T - 3 * a0 * T ** 2) / (2 * T ** 3),
            (-30 * d + 16 * v0 * T + 3 * a0 * T ** 2) / (2 * T ** 4), (12 * d - 6 * v0 * T - a0 * T ** 2) / (2 * T ** 5))


def _eval(c, t):
    q = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))))
    v = c[1] + t * (2 * c[2] + t * (3 * c[3] + t * (4 * c[4] + t * 5 * c[5])))
    a = 2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))
    return jp.stack([q, v, a])


def move_time(dq, vmax, tau):
    """Shortest rest-to-rest quintic duration with |qd| + tau |qdd| <= SPEED vmax on every joint (peak speed
    1.875 |dq| / T, peak acceleration 5.77 |dq| / T^2)."""
    A, B, C = 5.7735 * tau * jp.abs(dq), 1.875 * jp.abs(dq), SPEED * vmax
    return jp.max((B + jp.sqrt(B * B + 4 * A * C)) / (2 * C))


def catch_frame(v):
    """Cup orientation against an incoming ball velocity v: the opening back along the path, tilted TILT_UP up, and
    the cup turned about its axis so the ball travels across it at TRAVEL_AZ. -> axis, cup +x (unit vectors)."""
    f = -v / (jp.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)
    up = jp.array([0.0, 0.0, 1.0]) - f[..., 2:3] * f
    up = up / (jp.linalg.norm(up, axis=-1, keepdims=True) + 1e-6)
    axis = jp.cos(TILT_UP) * f + jp.sin(TILT_UP) * up
    d = -jp.sin(TILT_UP) * f + jp.cos(TILT_UP) * up          # the ball's travel direction across the opening
    return axis, jp.cos(TRAVEL_AZ) * d - jp.sin(TRAVEL_AZ) * jp.cross(axis, d)


def _fits(kin, q, p, axis, xdir):
    """Does joint pose q put the cup at p, facing axis, with its x along xdir?"""
    x, R = kin.fk(q)
    return (jp.linalg.norm(x - p) < POS_TOL) & (R[:, 2] @ axis > COS_FACE) & (R[:, 0] @ xdir > COS_FACE)


def _first_reachable(kin, P, V, t_grid, q_start, q_pref, q_ref, vmax, tau, near, use_near):
    """Earliest path sample the cup can reach (with MARGIN) and get to in time, else the least late one; with use_near,
    the one nearest the point near instead (a re-plan) -> ok (any reachable), p, t, q, axis."""
    p, v, t = P, V, t_grid
    axis, xdir = catch_frame(v)
    out = p - kin.links[0][0]
    p_far = p + MARGIN * out / (jp.linalg.norm(out, axis=1, keepdims=True) + 1e-6)

    def reach(pp, ax, xd):
        q = kin.ik(q_start, pp, ax, q_pref, iters=8, xdir=xd)
        return q, _fits(kin, q, pp, ax, xd)
    q, ok = jax.vmap(reach)(p, axis, xdir)
    _, ok_far = jax.vmap(reach)(p_far, axis, xdir)
    late = jp.maximum(jax.vmap(lambda qq: move_time(qq - q_ref, vmax, tau))(q) + LEAD - t, 0.0)
    ok = ok & ok_far & (t >= REACT) & (p[:, 2] > 0.25)
    rank = jp.where(use_near, jp.linalg.norm(p - near, axis=1), t)
    i = jp.argmin(jp.where(ok, late * 100.0 + rank, jp.inf))     # on time first, else least late
    return jp.any(ok), p[i], t[i], q[i], axis[i]


def plan_step(kin, plan, path, sigma, now, q_target, vmax, tau, dt, q_pref, locked, held):
    """One control step. path = (P, V, A, t_grid) predicted from now (t_grid from 0); sigma: tracker position
    uncertainty (m); q_target: the arm's current joint target; tau: nominal smoothing time constants.
    -> updated plan, action in [-1, 1] (joint-target change in units of vmax * dt)."""
    P, V, A, t_grid = path
    ref = plan["c_plan_ref"]
    on = plan["c_plan_on"]
    # 1. first plan
    ok, p1, t1, q1, _ = _first_reachable(kin, P, V, t_grid, jp.where(on, plan["c_plan_q"], ref[0]), q_pref, ref[0],
                                         vmax, tau, plan["c_plan_p"], on)
    start = ~on & ok
    # 2. re-plan: slide the goal toward the path's closest approach, at most STEP_MAX
    pc, tc, vc, miss = closest(P, V, A, plan["c_plan_p"])
    step = pc - plan["c_plan_p"]
    step = step * jp.minimum(1.0, STEP_MAX / (jp.linalg.norm(step) + 1e-9))
    p2 = plan["c_plan_p"] + step
    ax2, xd2 = catch_frame(vc)
    q2 = kin.ik(plan["c_plan_q"], p2, ax2, q_pref, iters=8, xdir=xd2)
    redo = on & locked & ~held & (miss > jp.maximum(0.01, 1.5 * sigma)) & (tc > REACT)
    slide = redo & _fits(kin, q2, p2, ax2, xd2)
    jump = redo & ~slide & ok        # the slid goal is out of reach: take the reachable sample nearest the old goal
    new = start | jump
    plan = dict(plan)
    plan["c_plan_on"] = on | start
    plan["c_plan_q"] = jp.where(new, q1, jp.where(slide, q2, plan["c_plan_q"]))
    plan["c_plan_p"] = jp.where(new, p1, jp.where(slide, p2, plan["c_plan_p"]))
    plan["c_plan_t"] = jp.where(new, now + t1, jp.where(slide, now + tc, plan["c_plan_t"]))
    # 3. reference: quintic to the goal, arriving LEAD early, stretched to the speed limit
    goal = plan["c_plan_q"]
    T = jp.maximum(jp.maximum(plan["c_plan_t"] - LEAD - now, move_time(goal - ref[0], vmax, tau)), dt)
    moving = plan["c_plan_on"] & ~held & (T > dt * 1.01)
    nxt = _eval(_quintic(ref[0], ref[1], ref[2], goal, T), dt)
    rest = jp.stack([jp.where(plan["c_plan_on"] & ~held, goal, ref[0]), jp.zeros_like(goal), jp.zeros_like(goal)])
    ref = jp.where(moving, nxt, rest)
    plan["c_plan_ref"] = ref
    u = ref[0] + tau * ref[1]
    action = jp.where(held, 0.0, jp.clip((u - q_target) / (vmax * dt), -1.0, 1.0))
    plan["c_plan_new"], plan["c_plan_a"] = new | slide, action     # for the residual policy's inputs
    return plan, action
