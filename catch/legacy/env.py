"""Gymnasium environment: catch an underhand-tossed tennis ball with the Nero arm.

Observation (what the policy sees), 41 values:
    joint angles (7), joint velocities (7), current joint targets (7),
    catcher position (3) + orientation (bowl axis 3, hood/x axis 3),
    ball position relative to the catcher (3) and ball velocity (3) -- DELAYED and NOISY like a real camera,
    ball position in the arm frame (3), time since release (1), steps since last camera update (1),
    (the previous action is folded into the targets).
Action (7, in [-1, 1]): change of each joint target per control step, scaled by that joint's max speed,
    so commands always respect the real controller's speed limits. Control rate 100 Hz.
Reward (per step):
    + closeness of ball to the catcher's rest point (shaped, small)
    + bowl opening facing the incoming ball while it approaches (small)
    + HOLD: ball sitting in the catcher, moving with it  (+2 per step; dominates)
    - jerky actions, fast joints, catcher near the floor (small)
Episode: one throw; ends 1.2 s after the ball's planned arrival, or when the ball hits the floor / flies off.
Success = ball still held at the end.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from catch.throws import ThrowConfig, drag_accel, sample_throw

ROOT = Path(__file__).resolve().parents[2]
Q_READY = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])


class CatchEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, catcher: str = "v1", ctrl_hz: int = 100, randomize: bool = True,
                 throw_cfg: ThrowConfig | None = None, seed: int | None = None):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / f"models/scene_{catcher}.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n_sub = int(round(1.0 / (ctrl_hz * m.opt.timestep)))
        self.dt = self.n_sub * m.opt.timestep
        self.vmax = np.array(m.numeric("joint_max_vel").data)
        self.lo, self.hi = m.jnt_range[:7, 0].copy(), m.jnt_range[:7, 1].copy()
        self.adr, self.vadr = m.joint("ball").qposadr[0], m.joint("ball").dofadr[0]
        self.ball_body, self.ball_geom = m.body("ball").id, m.geom("ball").id
        self.site = m.site("cup_center").id
        self.cup_body = m.body("cup").id
        self.cup_geoms = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith("cup_col")])
        self.nominal_solref = m.geom_solref[self.ball_geom].copy()
        self.randomize = randomize
        self.cfg = throw_cfg or ThrowConfig()
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (41,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (7,), np.float32)
        self._hist = deque(maxlen=20)

    # ------------------------------------------------------------------ helpers
    def _cup_state(self):
        d = self.data
        R = d.site_xmat[self.site].reshape(3, 3)
        return d.site_xpos[self.site].copy(), R[:, 2].copy(), R[:, 0].copy()

    def _ball_true(self):
        return self.data.qpos[self.adr:self.adr + 3].copy(), self.data.qvel[self.vadr:self.vadr + 3].copy()

    def _camera(self):
        """Delayed, noisy ball estimate; updates at the camera rate only."""
        if self.k % self.cam_every == 0 or self.cam_est is None:
            idx = max(0, len(self._hist) - 1 - self.delay_steps)
            p, v = self._hist[idx]
            self.cam_est = (p + self.rng.normal(0, self.pos_noise, 3), v + self.rng.normal(0, self.vel_noise, 3))
            self.since_cam = 0
        else:
            self.since_cam += 1
        return self.cam_est

    def _obs(self):
        d = self.data
        q, qd = d.qpos[:7], d.qvel[:7]
        c, z, x = self._cup_state()
        bp, bv = self._camera()
        return np.concatenate([q, qd * 0.2, self.target, c, z, x, bp - c, bv * 0.2, bp,
                               [d.time, self.since_cam / max(1, self.cam_every)]]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, r = self.model, self.data, self.rng
        mujoco.mj_resetData(m, d)
        q0 = np.clip(Q_READY + r.normal(0, 0.05, 7), self.lo, self.hi)
        d.qpos[:7] = q0; d.ctrl[:] = q0; self.target = q0.copy()
        th = sample_throw(r, self.cfg)
        self.th = th
        m.geom_size[self.ball_geom][0] = th["radius"]
        m.body_mass[self.ball_body] = th["mass"]
        if self.randomize:   # bounciness, camera latency/noise/rate
            m.geom_solref[self.ball_geom] = [self.nominal_solref[0], self.nominal_solref[1] * r.uniform(0.85, 1.2)]
            self.delay_steps = int(r.integers(2, 7))        # 20-60 ms
            self.pos_noise, self.vel_noise = r.uniform(0.001, 0.006), r.uniform(0.02, 0.15)
            self.cam_every = int(r.choice([1, 1, 2]))       # 100 or 50 Hz camera
        else:
            self.delay_steps, self.pos_noise, self.vel_noise, self.cam_every = 4, 0.003, 0.08, 1
        d.qpos[self.adr:self.adr + 3] = th["p0"]; d.qpos[self.adr + 3:self.adr + 7] = [1, 0, 0, 0]
        d.qvel[self.vadr:self.vadr + 3] = th["v0"]
        mujoco.mj_forward(m, d)
        self._hist.clear()
        for _ in range(self.delay_steps + 1):
            self._hist.append(self._ball_true())
        self.k, self.cam_est, self.since_cam = 0, None, 0
        self.prev_a = np.zeros(7)
        self.hold_steps = 0
        self.t_end = th["T"] + 1.2
        return self._obs(), {}

    def step(self, action):
        m, d, th = self.model, self.data, self.th
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.target = np.clip(self.target + a * self.vmax * self.dt, self.lo, self.hi)
        d.ctrl[:] = self.target
        for _ in range(self.n_sub):
            v = d.qvel[self.vadr:self.vadr + 3]
            d.xfrc_applied[self.ball_body, :3] = th["mass"] * drag_accel(v, th["cd"], th["radius"], th["mass"])
            mujoco.mj_step(m, d)
        self.k += 1
        self._hist.append(self._ball_true())

        bp, bv = self._ball_true()
        c, z, _ = self._cup_state()
        cup_v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.site, cup_v, 0)
        dist = np.linalg.norm(bp - c)
        rel_speed = np.linalg.norm(bv - cup_v[3:])
        held = dist < 0.035 and rel_speed < 0.4
        self.hold_steps = self.hold_steps + 1 if held else 0

        r_near = 0.3 * np.exp(-(dist / 0.15) ** 2)
        speed = np.linalg.norm(bv)
        r_align = 0.2 * max(0.0, float(z @ (-bv / max(speed, 1e-6)))) * np.exp(-(dist / 0.3) ** 2) if not held else 0.0
        r_hold = 2.0 if held else 0.0
        p_act = 0.01 * np.sum((a - self.prev_a) ** 2)
        p_vel = 0.0005 * np.sum(d.qvel[:7] ** 2)
        p_low = 1.0 if c[2] < 0.15 else 0.0
        reward = r_near + r_align + r_hold - p_act - p_vel - p_low
        self.prev_a = a

        hit_floor = bp[2] < th["radius"] + 0.01
        flew_off = np.linalg.norm(bp[:2]) > 2.5 and d.time > th["T"]
        terminated = bool(hit_floor or flew_off)
        truncated = bool(d.time >= self.t_end)
        info = {}
        if terminated or truncated:
            info["is_success"] = bool(self.hold_steps * self.dt >= 0.5)
            info["touched"] = bool(dist < 0.06)
        return self._obs(), float(reward), terminated, truncated, info

    def render_frame(self, renderer, camera):
        renderer.update_scene(self.data, camera=camera)
        return renderer.render()
