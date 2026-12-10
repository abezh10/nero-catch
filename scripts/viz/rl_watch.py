"""Evaluate trained catching policies on fresh throws and record wide side-view videos.

    python scripts/viz/rl_watch.py --run v2_ppo --which best --n 300 --video runs/rl_v2_best.mp4
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.legacy.env import CatchEnv  # noqa: E402
from watch_throws import draw_extras, side_camera  # noqa: E402


class _TossView:  # adapter so draw_extras can draw the thrower + trail
    def __init__(self, th):
        self.th, self.trail = th, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2_ppo")
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--video", default=None)
    ap.add_argument("--video_n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    rdir = ROOT / "runs/rl" / a.run
    catcher = a.run.split("_")[0]
    venv = DummyVecEnv([lambda: CatchEnv(catcher, randomize=True, seed=a.seed)])
    venv = VecNormalize.load(str(rdir / f"vecnormalize_{a.which}.pkl"), venv)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(str(rdir / f"{a.which}_model.zip"), device="cpu")
    env = venv.venv.envs[0]

    renderer = mujoco.Renderer(env.model, 720, 1280, max_geom=3000) if a.video else None
    cam, frames = side_camera(), []
    caught = touched = reached = 0
    obs = venv.reset()
    view = _TossView(env.th)
    for ep in range(a.n):
        record = renderer is not None and ep < a.video_n
        view = _TossView(env.th)
        dmin = 1e9
        while True:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(act)
            if not done[0]:
                dmin = min(dmin, float(np.linalg.norm(env.data.qpos[env.adr:env.adr + 3] - env.data.site_xpos[env.site])))
            if record and not done[0]:
                view.trail.append(env.data.qpos[env.adr:env.adr + 3].copy())
                if env.k % 2 == 0:   # 100 Hz control -> 50 fps real time
                    renderer.update_scene(env.data, camera=cam); draw_extras(renderer.scene, view)
                    frames.append(renderer.render())
            if done[0]:
                caught += info[0].get("is_success", False)
                touched += info[0].get("touched", False)
                reached += dmin < 0.06
                if record:
                    print(f"  video throw {ep+1}: {'CAUGHT' if info[0].get('is_success') else 'missed'}")
                break
    print(f"[{a.run} {a.which}] {a.n} fresh throws: caught {caught} ({100*caught/a.n:.1f}%), "
          f"ball reached the catcher (within 6 cm of its centre at some point) {reached} ({100*reached/a.n:.1f}%)")
    if a.video:
        import imageio.v3 as iio
        iio.imwrite(a.video, np.stack(frames), fps=50)
        print("wrote", a.video)


if __name__ == "__main__":
    main()
