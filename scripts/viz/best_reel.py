"""Highlight reel: caught throws from a trained policy, each shown in real time and then a slow-motion replay
of the catch. Left panel = wide side view of the whole toss, right panel = close-up of the catcher.

    python scripts/viz/best_reel.py --run v2t_gpu --params best --n 5 --video runs/rl/v2t_gpu/best_reel.mp4

The policy only picks the caught throws for the reel; the top bar says how many throws it took to get them,
so the reel is a highlight, not a success rate (use watch_grid.py for that).
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")

import argparse
import sys
from pathlib import Path

import jax
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.mjx_env import CatchMJX  # noqa: E402
from watch_grid import EP_LEN, Tile  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
from watch_throws import draw_extras  # noqa: E402

W, H, BAR = 640, 480, 48


def run_throw(tile, policy, key):
    """Simulate one throw; return (recorded qpos per substep, caught, impact substep index)."""
    tile.reset()
    tile.rec = [tile.d.qpos.copy()]
    for _ in range(EP_LEN):
        act, _ = policy(tile.obs()[None], key)
        if tile.step(np.asarray(act)[0]):
            break
    rec = np.array(tile.rec)
    tile.rec = None
    e = tile.env
    # impact = first substep where the ball is within 6 cm of the catcher's rest point
    d = mujoco.MjData(tile.m)
    impact = None
    for i in range(0, len(rec), 2):
        d.qpos[:] = rec[i]
        mujoco.mj_kinematics(tile.m, d)
        if np.linalg.norm(rec[i, e.adr:e.adr + 3] - d.site_xpos[e.site]) < 0.06:
            impact = i
            break
    return rec, tile.caught, impact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2t_gpu")
    ap.add_argument("--params", default="best", choices=["latest", "best"])
    ap.add_argument("--n", type=int, default=5, help="caught throws to show")
    ap.add_argument("--max_tries", type=int, default=200)
    ap.add_argument("--video", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    run_dir = ROOT / "runs/rl" / a.run
    env = CatchMJX(a.run.split("_")[0], randomize=True)
    path, label = newest_params(run_dir, a.params)
    policy = load_policy(path, env.observation_size, env.action_size)
    print(f"policy {label}", flush=True)
    tile = Tile(env, np.random.default_rng(a.seed))
    key = jax.random.PRNGKey(0)

    clips, tries = [], 0
    while len(clips) < a.n and tries < a.max_tries:
        rec, caught, impact = run_throw(tile, policy, key)
        tries += 1
        if caught and impact is not None:
            clips.append((rec, tile.p0.copy(), impact))
            print(f"  caught throw #{len(clips)} (try {tries})", flush=True)
    print(f"{len(clips)} caught in {tries} throws", flush=True)

    m = env.mj_model
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=3000)
    wide = mujoco.MjvCamera(); wide.lookat[:] = [2.0, 0, 0.8]; wide.distance = 5.2; wide.azimuth = 90; wide.elevation = -6
    close = mujoco.MjvCamera(); close.lookat[:] = [0.30, 0, 0.60]; close.distance = 1.35; close.azimuth = 125; close.elevation = -24
    import cv2
    frames = []
    sub_dt = m.opt.timestep

    def frame(qpos_hist, i, p0, text):
        d.qpos[:] = qpos_hist[i]
        mujoco.mj_forward(m, d)
        trail = qpos_hist[: i + 1: 10, env.adr:env.adr + 3]
        view = type("V", (), {"th": {"p0": p0}, "trail": list(trail)})()
        panels = []
        for cam in (wide, close):
            r.update_scene(d, camera=cam)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            draw_extras(r.scene, view)
            panels.append(r.render().copy())
        img = np.concatenate(panels, 1)
        bar = np.full((BAR, img.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return np.concatenate([bar, img], 0)

    head = f"{a.run}  {label}  |  {len(clips)} catches shown, picked from {tries} throws"
    for k, (rec, p0, impact) in enumerate(clips, 1):
        end = len(rec) - 1
        for i in range(0, end + 1, 10):                       # real time: 20 ms per frame at 50 fps
            frames.append(frame(rec, i, p0, f"{head}  |  catch {k}: real time  t={i*sub_dt:.2f}s"))
        lo, hi = max(0, impact - 50), min(end, impact + 200)   # 0.1 s before to 0.4 s after first touch
        for i in range(lo, hi + 1, 2):                         # 4 ms per frame at 50 fps = 5x slow motion
            frames.append(frame(rec, i, p0, f"{head}  |  catch {k}: 5x SLOW MOTION  t={i*sub_dt:.3f}s"))
        frames.extend([frames[-1]] * 25)                       # hold 0.5 s
    import imageio.v3 as iio
    iio.imwrite(a.video, np.stack(frames), fps=50)
    print(f"wrote {a.video} ({len(frames)/50:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
