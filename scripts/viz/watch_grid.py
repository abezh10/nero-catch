"""Grid view: the newest trained policy playing many throws side by side (default 3x3 = 9 at once).

    python scripts/viz/watch_grid.py --run v2t_gpu                              # live window (needs opencv-python)
    python scripts/viz/watch_grid.py --run v2t_gpu --video runs/v2t_grid.mp4 --seconds 30   # record instead

Each tile runs its own throw and starts a new one when it ends. Border: grey = in flight, GREEN = caught
(ball held for 0.5 s), RED = missed. Top bar: checkpoint and running catch count.
Physics runs in regular CPU MuJoCo on the same model the GPU trains on; observations are computed exactly
like catch/mjx_env.py, so the policy sees the same inputs it was trained on. Checkpoints reload every 30 s.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")   # WSL: GPU-accelerated OpenGL (Intel iGPU) instead of CPU llvmpipe

import argparse
import sys
import time
from pathlib import Path

import jax
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.mjx_env import HIST, CatchMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
from watch_throws import draw_extras  # noqa: E402

G = np.array([0.0, 0.0, -9.81])
Q_READY = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])
EP_LEN = 260


class Tile:
    """One throw, simulated with CPU MuJoCo, mirroring CatchMJX's reset/step/obs."""

    def __init__(self, env: CatchMJX, rng):
        self.env, self.m, self.rng = env, env.mj_model, rng
        self.d = mujoco.MjData(self.m)
        self.rec = None   # set to a list to record qpos after every physics substep (best_reel.py)
        self.result, self.result_t = None, 0.0
        self.reset()

    def reset(self):
        e, m, d, r = self.env, self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)
        lo, hi = np.asarray(e.lo), np.asarray(e.hi)
        q0 = np.clip(Q_READY + 0.05 * r.normal(size=7), lo, hi)
        u = lambda rr: r.uniform(*rr)
        p0 = np.array([u(e.rx), u(e.ry), u(e.rz)]); pt = np.array([u(e.tx), u(e.ty), u(e.tz)])
        T, self.cd = u(e.ft), u((0.50, 0.65))
        v0 = (pt - p0 - 0.5 * G * T ** 2) / T
        self.c_drag = 0.5 * 1.225 * self.cd * np.pi * e.radius ** 2 / e.mass
        v0 = v0 + self.c_drag * np.linalg.norm(v0) * v0 * T / 2
        d.qpos[:7] = q0; d.ctrl[:] = q0
        d.qpos[e.adr:e.adr + 3] = p0; d.qpos[e.adr + 3:e.adr + 7] = [1, 0, 0, 0]
        d.qvel[e.vadr:e.vadr + 3] = v0
        mujoco.mj_forward(m, d)
        self.T, self.target, self.steps, self.hold = T, q0.copy(), 0, 0
        self.delay = int(r.integers(2, 7))
        self.pos_noise, self.vel_noise = r.uniform(0.001, 0.006), r.uniform(0.02, 0.15)
        ball = np.concatenate([d.qpos[e.adr:e.adr + 3], d.qvel[e.vadr:e.vadr + 3]])
        self.hist = np.tile(ball, (HIST, 1))
        self.prev_cup = self.cup()[0]
        self.trail, self.p0, self.caught = [], p0, False

    def cup(self):
        s = self.env.site
        R = self.d.site_xmat[s].reshape(3, 3)
        return self.d.site_xpos[s].copy(), R[:, 2].copy(), R[:, 0].copy()

    def obs(self):
        est = self.hist[HIST - 1 - self.delay]
        bp = est[:3] + self.rng.normal(size=3) * self.pos_noise
        bv = est[3:] + self.rng.normal(size=3) * self.vel_noise
        c, z, x = self.cup()
        ts = np.linspace(0.0, 1.6, 64)
        P = bp[None] + bv[None] * ts[:, None] + 0.5 * G[None] * ts[:, None] ** 2
        dd = np.linalg.norm(P - c[None], axis=1); i = int(np.argmin(dd))
        q, qd = self.d.qpos[:7], self.d.qvel[:7]
        return np.concatenate([q, qd * 0.2, self.target, c, z, x, bp - c, bv * 0.2, bp, [self.d.time],
                               P[i] - c, [ts[i]], (bv + G * ts[i]) * 0.2, [dd[i]]]).astype(np.float32)

    def step(self, a):
        e, m, d = self.env, self.m, self.d
        a = np.clip(a, -1, 1)
        self.target = np.clip(self.target + a * np.asarray(e.vmax) * e.ctrl_dt, np.asarray(e.lo), np.asarray(e.hi))
        d.ctrl[:] = self.target
        for _ in range(e.n_sub):
            v = d.qvel[e.vadr:e.vadr + 3]
            d.xfrc_applied[e.ball_body, :3] = -e.mass * self.c_drag * np.linalg.norm(v) * v
            mujoco.mj_step(m, d)
            if self.rec is not None:
                self.rec.append(d.qpos.copy())
        self.steps += 1
        bp, bv = d.qpos[e.adr:e.adr + 3].copy(), d.qvel[e.vadr:e.vadr + 3].copy()
        self.hist = np.concatenate([self.hist[1:], np.concatenate([bp, bv])[None]], 0)
        c = self.cup()[0]
        cup_v = (c - self.prev_cup) / e.ctrl_dt; self.prev_cup = c
        held = np.linalg.norm(bp - c) < 0.035 and np.linalg.norm(bv - cup_v) < 0.4
        self.hold = self.hold + 1 if held else 0
        self.caught |= self.hold >= 50
        if self.steps % 2 == 0:
            self.trail.append(bp)
        floor = bp[2] < e.radius + 0.01
        off = np.linalg.norm(bp[:2]) > 2.5 and d.time > self.T
        return floor or off or self.steps >= EP_LEN or not np.all(np.isfinite(d.qpos))


def border(img, color, w=6):
    img[:w], img[-w:], img[:, :w], img[:, -w:] = color, color, color, color
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2t_gpu")
    ap.add_argument("--params", default="latest", choices=["latest", "best"])
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--video", default=None)
    ap.add_argument("--seconds", type=float, default=30.0, help="video length (simulated seconds)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run_dir = ROOT / "runs/rl" / a.run
    env = CatchMJX(a.run.split("_")[0], randomize=True)
    rng = np.random.default_rng(a.seed)
    n = a.rows * a.cols
    tiles = [Tile(env, np.random.default_rng(rng.integers(1 << 31))) for _ in range(n)]
    tw, th = 320, 200
    renderer = mujoco.Renderer(env.mj_model, th, tw, max_geom=3000)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [1.0, 0, 0.75]; cam.distance = 2.9; cam.azimuth = 90; cam.elevation = -6

    path, label = None, None
    while path is None:
        path, label = newest_params(run_dir, a.params)
        if path is None:
            print("waiting for a checkpoint ...", flush=True); time.sleep(10)
    policy = load_policy(path, env.observation_size, env.action_size)
    print(f"loaded policy: {label}", flush=True)
    last_reload, key = time.time(), jax.random.PRNGKey(a.seed)
    total, caught_n = 0, 0

    frames, writer_fps = [], 20   # render every 5th control step (100 Hz) -> real time at 20 fps
    win = None
    if not a.video:
        import cv2
        win = cv2
        cv2.namedWindow("catch grid", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("catch grid", tw * a.cols, th * a.rows + 40)
    k = 0
    t_start = time.time()
    t_live = time.time()
    while True:
        if not a.video and time.time() - last_reload > 30:
            new_path, new_label = newest_params(run_dir, a.params)
            if new_path != path:
                path, label = new_path, new_label
                policy = load_policy(path, env.observation_size, env.action_size)
                total, caught_n = 0, 0
                print(f"loaded policy: {label}", flush=True)
                k, t_live = 0, time.time()
            last_reload = time.time()
        obs = np.stack([t.obs() for t in tiles])
        key, sk = jax.random.split(key)
        act, _ = policy(obs, sk)
        act = np.asarray(act)
        for i, t in enumerate(tiles):
            if t.step(act[i]):
                total += 1; caught_n += t.caught
                t.result, t.result_t = ("caught" if t.caught else "missed"), time.time()
                t.reset()
        k += 1
        if not a.video:   # live: keep to real time
            lag = k * env.ctrl_dt - (time.time() - t_live)
            if lag > 0:
                time.sleep(lag)
        if k % 5:
            continue
        imgs = []
        for t in tiles:
            renderer.update_scene(t.d, camera=cam)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            draw_extras(renderer.scene, type("V", (), {"th": {"p0": t.p0}, "trail": t.trail})())
            img = renderer.render().copy()
            if t.caught:
                color = (40, 200, 40)
            elif t.result == "caught" and t.steps < 25:
                color = (40, 200, 40)
            elif t.result == "missed" and t.steps < 25:
                color = (220, 40, 40)
            else:
                color = (90, 90, 90)
            imgs.append(border(img, color))
        grid = np.concatenate([np.concatenate(imgs[r * a.cols:(r + 1) * a.cols], 1) for r in range(a.rows)], 0)
        bar = np.full((40, grid.shape[1], 3), 20, np.uint8)
        text = f"{a.run}  policy {label}   caught {caught_n}/{total}" + (f" ({100*caught_n/total:.0f}%)" if total else "")
        if win is not None:
            import cv2
            cv2.putText(bar, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("catch grid", cv2.cvtColor(np.concatenate([bar, grid], 0), cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        else:
            try:
                import cv2
                cv2.putText(bar, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            except ImportError:
                pass
            frames.append(np.concatenate([bar, grid], 0))
            if k * env.ctrl_dt >= a.seconds:
                break
    if a.video:
        import imageio.v3 as iio
        iio.imwrite(a.video, np.stack(frames), fps=writer_fps)
        print(f"wrote {a.video}  ({caught_n}/{total} caught); {a.seconds:.0f} s of play took {time.time()-t_start:.0f} s to make")


if __name__ == "__main__":
    main()
