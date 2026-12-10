"""GPU (MJX/JAX) version of the catching environment, for Brax PPO.

Same task as catch/legacy/env.py, plus what the overnight CPU run lacked:
  * the policy also sees the ball's PREDICTED path relative to the catcher (computed from the delayed,
    noisy camera estimate): where it will pass closest, when, and how far it will miss;
  * a dense reward for keeping the catcher on that path (interception was the overnight bottleneck).
Every finished episode is replaced by a FRESH random throw (FreshAutoReset) - Brax's default reset reuses
the first state forever.

Simplifications vs the CPU env (model-level parameters are shared across the batch on GPU):
ball radius/mass/bounciness use nominal values (drag coefficient is still randomized), and the ball does
not collide with the arm links (only the catcher and the floor) - this is purely a speed optimization.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from brax.envs import base
from brax.envs.wrappers import training as bw
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[1]
Q_READY = jp.array([0, -0.879, 0, 0.381, 0, 0, -0.146])
G = jp.array([0.0, 0.0, -9.81])
RHO = 1.225
HIST = 8  # camera history buffer length (control steps)


class CatchMJX(base.Env):
    def __init__(self, catcher: str = "v1", ctrl_dt: float = 0.01, randomize: bool = True, unroll: bool = False,
                 condim: int = 3,
                 release_x=(3.0, 5.0), release_y=(-0.3, 0.3), release_z=(0.8, 1.1),
                 target_x=(0.20, 0.45), target_y=(-0.20, 0.20), target_z=(0.35, 0.70),
                 flight_time=(0.9, 1.4)):
        m = mujoco.MjModel.from_xml_path(str(ROOT / f"models/scene_{catcher}.xml"))
        for i in range(m.ngeom):  # speed: the ball only collides with the catcher and the floor
            n = m.geom(i).name
            if n.endswith("_col") and not n.startswith("cup_col"):
                m.geom_contype[i] = 0; m.geom_conaffinity[i] = 0
        # speed: joint friction adds 7 always-active constraints, so the solver would run every step; the
        # position servos dominate joint behaviour anyway. Contacts (ball vs catcher) still get solved.
        m.dof_frictionloss[:] = 0.0
        m.geom_condim[:] = condim   # 1 = frictionless contacts: 1 solver row per contact instead of 4
        m.opt.iterations, m.opt.ls_iterations = 8, 10
        self.mj_model = m
        self.mx = mjx.put_model(m)
        self.n_sub = int(round(ctrl_dt / m.opt.timestep))
        self.ctrl_dt = ctrl_dt
        self.vmax = jp.array(m.numeric("joint_max_vel").data)
        self.lo, self.hi = jp.array(m.jnt_range[:7, 0]), jp.array(m.jnt_range[:7, 1])
        self.adr, self.vadr = int(m.joint("ball").qposadr[0]), int(m.joint("ball").dofadr[0])
        self.ball_body = int(m.body("ball").id)
        self.site = int(m.site("cup_center").id)
        self.radius = float(m.geom("ball").size[0])
        self.mass = float(m.body("ball").mass[0])
        self.randomize = randomize
        self.unroll = unroll
        self.rx, self.ry, self.rz = release_x, release_y, release_z
        self.tx, self.ty, self.tz, self.ft = target_x, target_y, target_z, flight_time

    # ------------------------------------------------------------------ properties required by brax
    @property
    def observation_size(self):
        return 48

    @property
    def action_size(self):
        return 7

    @property
    def backend(self):
        return "mjx"

    # ------------------------------------------------------------------ helpers
    def _drag_c(self, cd):
        return 0.5 * RHO * cd * jp.pi * self.radius ** 2 / self.mass

    def _sample_throw(self, rng):
        k = jax.random.split(rng, 8)
        u = lambda key, r: jax.random.uniform(key, (), minval=r[0], maxval=r[1])
        p0 = jp.array([u(k[0], self.rx), u(k[1], self.ry), u(k[2], self.rz)])
        pt = jp.array([u(k[3], self.tx), u(k[4], self.ty), u(k[5], self.tz)])
        T = u(k[6], self.ft)
        cd = u(k[7], (0.50, 0.65))
        v0 = (pt - p0 - 0.5 * G * T ** 2) / T
        c = self._drag_c(cd)
        v0 = v0 + c * jp.linalg.norm(v0) * v0 * T / 2      # first-order drag compensation
        return p0, v0, T, cd

    def _predict(self, p, v, c):
        """Closest approach of the (drag-free) ballistic path to point c over the next 1.6 s."""
        ts = jp.linspace(0.0, 1.6, 64)
        P = p[None] + v[None] * ts[:, None] + 0.5 * G[None] * ts[:, None] ** 2
        d = jp.linalg.norm(P - c[None], axis=1)
        i = jp.argmin(d)
        return P[i], ts[i], v + G * ts[i], d[i]

    def _cup(self, data):
        R = data.site_xmat[self.site].reshape(3, 3)
        return data.site_xpos[self.site], R[:, 2], R[:, 0]

    def _obs(self, data, info):
        hist = info["c_hist"]
        idx = HIST - 1 - info["c_delay"]
        est = hist[idx]
        k1, k2 = jax.random.split(info["c_noise_key"])
        bp = est[:3] + jax.random.normal(k1, (3,)) * info["c_pos_noise"]
        bv = est[3:] + jax.random.normal(k2, (3,)) * info["c_vel_noise"]
        c, z, x = self._cup(data)
        P, t, vP, miss = self._predict(bp, bv, c)
        q, qd = data.qpos[:7], data.qvel[:7]
        return jp.concatenate([q, qd * 0.2, info["c_target"], c, z, x, bp - c, bv * 0.2, bp,
                               jp.array([data.time]), P - c, jp.array([t]), vP * 0.2, jp.array([miss])])

    # ------------------------------------------------------------------ API
    def reset(self, rng: jax.Array) -> base.State:
        rng, k_q, k_throw, k_cam, k_noise = jax.random.split(rng, 5)
        q0 = jp.clip(Q_READY + 0.05 * jax.random.normal(k_q, (7,)), self.lo, self.hi)
        p0, v0, T, cd = self._sample_throw(k_throw)
        data = mjx.make_data(self.mx)
        qpos = data.qpos.at[:7].set(q0).at[self.adr:self.adr + 3].set(p0).at[self.adr + 3:self.adr + 7].set(
            jp.array([1.0, 0, 0, 0]))
        qvel = data.qvel.at[self.vadr:self.vadr + 3].set(v0)
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=q0)
        data = mjx.forward(self.mx, data)
        kc = jax.random.split(k_cam, 3)
        if self.randomize:
            delay = jax.random.randint(kc[0], (), 2, 7)
            pos_noise = jax.random.uniform(kc[1], (), minval=0.001, maxval=0.006)
            vel_noise = jax.random.uniform(kc[2], (), minval=0.02, maxval=0.15)
        else:
            delay, pos_noise, vel_noise = jp.array(4), jp.array(0.003), jp.array(0.08)
        ball = jp.concatenate([data.qpos[self.adr:self.adr + 3], data.qvel[self.vadr:self.vadr + 3]])
        c, _, _ = self._cup(data)
        info = {"c_rng": rng, "c_target": q0, "c_hist": jp.tile(ball, (HIST, 1)), "c_delay": delay,
                "c_pos_noise": pos_noise, "c_vel_noise": vel_noise, "c_noise_key": k_noise, "c_cd": cd,
                "c_T": T, "c_prev_a": jp.zeros(7), "c_hold": jp.array(0), "c_prev_cup": c,
                "c_reached": jp.array(False)}
        obs = self._obs(data, info)
        metrics = {"caught": jp.array(0.0), "reached": jp.array(0.0), "intercept_r": jp.array(0.0),
                   "hold_r": jp.array(0.0)}
        return base.State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: base.State, action: jax.Array) -> base.State:
        info = dict(state.info)
        a = jp.clip(action, -1.0, 1.0)
        target = jp.clip(info["c_target"] + a * self.vmax * self.ctrl_dt, self.lo, self.hi)
        c_drag = self._drag_c(info["c_cd"])

        def sub(data, _):
            v = data.qvel[self.vadr:self.vadr + 3]
            f = -self.mass * c_drag * jp.linalg.norm(v) * v
            data = data.replace(ctrl=target, xfrc_applied=data.xfrc_applied.at[self.ball_body, :3].set(f))
            return mjx.step(self.mx, data), None

        if self.unroll:
            data = state.pipeline_state
            for _ in range(self.n_sub):
                data, _ = sub(data, None)
        else:
            data, _ = jax.lax.scan(sub, state.pipeline_state, None, length=self.n_sub)

        bp, bv = data.qpos[self.adr:self.adr + 3], data.qvel[self.vadr:self.vadr + 3]
        ball = jp.concatenate([bp, bv])
        info["c_hist"] = jp.concatenate([info["c_hist"][1:], ball[None]], axis=0)
        info["c_noise_key"] = jax.random.split(info["c_noise_key"])[0]
        info["c_target"] = target

        c, z, _ = self._cup(data)
        cup_v = (c - info["c_prev_cup"]) / self.ctrl_dt
        info["c_prev_cup"] = c
        dist = jp.linalg.norm(bp - c)
        held = (dist < 0.035) & (jp.linalg.norm(bv - cup_v) < 0.4)
        hold = jp.where(held, info["c_hold"] + 1, 0)
        info["c_hold"] = hold

        _, t_star, v_star, miss = self._predict(bp, bv, c)     # privileged (true-state) shaping
        in_flight = (t_star > 0.0) & (~held)
        r_intercept = 0.5 * jp.exp(-(miss / 0.08) ** 2) * in_flight
        r_near = 0.3 * jp.exp(-(dist / 0.15) ** 2)
        vhat = v_star / (jp.linalg.norm(v_star) + 1e-6)
        r_align = 0.2 * jp.maximum(0.0, z @ (-vhat)) * jp.exp(-(miss / 0.15) ** 2) * (~held)
        r_hold = 2.0 * held
        p_act = 0.01 * jp.sum((a - info["c_prev_a"]) ** 2)
        p_vel = 0.0005 * jp.sum(data.qvel[:7] ** 2)
        p_low = jp.where(c[2] < 0.15, 1.0, 0.0)
        reward = r_intercept + r_near + r_align + r_hold - p_act - p_vel - p_low
        info["c_prev_a"] = a

        bad = jp.any(~jp.isfinite(data.qpos)) | jp.any(~jp.isfinite(data.qvel))
        hit_floor = bp[2] < self.radius + 0.01
        flew_off = (jp.linalg.norm(bp[:2]) > 2.5) & (data.time > info["c_T"])
        done = (hit_floor | flew_off | bad).astype(jp.float32)
        reward = jp.where(bad, 0.0, reward)

        obs = self._obs(data, info)
        obs = jp.where(jp.isfinite(obs), obs, 0.0)
        # per-step metrics; brax sums them over the episode -> caught / reached are 0 or 1 per episode
        first_reach = (dist < 0.06) & (~info["c_reached"])
        info["c_reached"] = info["c_reached"] | (dist < 0.06)
        metrics = {"caught": (hold == 50).astype(jp.float32), "reached": first_reach.astype(jp.float32),
                   "intercept_r": r_intercept, "hold_r": r_hold}
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done, metrics=metrics, info=info)


class FreshAutoReset(bw.Wrapper):
    """Like brax AutoResetWrapper, but each finished episode restarts with a NEW random throw."""

    def reset(self, rng):
        state = self.env.reset(rng)
        state.info["fresh_rng"] = jax.random.split(rng)[0] if rng.ndim == 1 else jax.vmap(lambda r: jax.random.split(r)[0])(rng)
        return state

    def step(self, state, action):
        if "steps" in state.info:
            steps = jp.where(state.done, jp.zeros_like(state.info["steps"]), state.info["steps"])
            state.info.update(steps=steps)
        state = state.replace(done=jp.zeros_like(state.done))
        state = self.env.step(state, action)
        keys = jax.vmap(lambda r: jax.random.split(r, 2))(state.info["fresh_rng"])
        new = self.env.reset(keys[:, 0])
        done = state.done

        def pick(x, y):
            d = jp.reshape(done, [x.shape[0]] + [1] * (x.ndim - 1))
            return jp.where(d, x, y)

        pipeline_state = jax.tree.map(pick, new.pipeline_state, state.pipeline_state)
        obs = jax.tree.map(pick, new.obs, state.obs)   # obs may be a dict (privileged critic)
        info = dict(state.info)
        for k, v in new.info.items():
            if k.startswith("c_"):
                info[k] = pick(v, state.info[k])
        info["fresh_rng"] = keys[:, 1]
        return state.replace(pipeline_state=pipeline_state, obs=obs, info=info)


def wrap_fresh(env, episode_length=260, action_repeat=1, randomization_fn=None):
    env = bw.EpisodeWrapper(env, episode_length, action_repeat)
    env = bw.VmapWrapper(env)
    return FreshAutoReset(env)


class LightEpisodeWrapper(bw.Wrapper):
    """Episode step counting / truncation like brax's EpisodeWrapper, but without its lax.scan
    (an extra loop level around the physics is very slow on this GPU setup). action_repeat must be 1."""

    def __init__(self, env, episode_length):
        super().__init__(env)
        self.episode_length = episode_length

    def reset(self, rng):
        state = self.env.reset(rng)
        z = jp.zeros(rng.shape[:-1])
        state.info["steps"] = z
        state.info["truncation"] = z
        state.info["episode_done"] = z
        state.info["episode_metrics"] = {"sum_reward": z, "length": z, **{k: z for k in state.metrics}}
        return state

    def step(self, state, action):
        state = self.env.step(state, action)
        steps = state.info["steps"] + 1
        over = steps >= self.episode_length
        done = jp.where(over, jp.ones_like(state.done), state.done)
        state.info["truncation"] = jp.where(over, 1 - state.done, jp.zeros_like(state.done))
        state.info["steps"] = steps
        prev = 1 - state.info["episode_done"]
        em = dict(state.info["episode_metrics"])
        em["sum_reward"] = em["sum_reward"] * prev + state.reward
        em["length"] = em["length"] * prev + 1
        for k, v in state.metrics.items():
            em[k] = em[k] * prev + v
        state.info["episode_metrics"] = em
        state.info["episode_done"] = done
        return state.replace(done=done)


def wrap_fresh_light(env, episode_length=260, action_repeat=1, randomization_fn=None):
    assert action_repeat == 1
    return FreshAutoReset(bw.VmapWrapper(LightEpisodeWrapper(env, episode_length)))
