"""How sensitive is a trained policy to the catcher's mass? Re-evaluates it (no retraining) with the
catcher body's mass and inertia scaled.

    python scripts/eval/mass_sweep.py --run v2t_gpu --masses 0.10 0.15 0.18 0.25 --n 300
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, sys
from pathlib import Path
import jax, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.mjx_env import CatchMJX  # noqa: E402
from watch_grid import Tile  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402


def evaluate(env, policy, n, seed, batch=50):
    tiles = [Tile(env, np.random.default_rng(seed * 1000 + i)) for i in range(batch)]
    key, done_n, caught, reached = jax.random.PRNGKey(0), 0, 0, 0
    near = [False] * batch
    while done_n < n:
        act = np.asarray(policy(np.stack([t.obs() for t in tiles]), key)[0])
        for i, t in enumerate(tiles):
            ended = t.step(act[i])
            near[i] |= bool(np.linalg.norm(t.d.qpos[env.adr:env.adr + 3] - t.cup()[0]) < 0.06)
            if ended:
                done_n += 1; caught += t.caught; reached += near[i]; near[i] = False
                t.reset()
    return caught / done_n, reached / done_n, done_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2t_gpu")
    ap.add_argument("--masses", type=float, nargs="+", default=[0.10, 0.15, 0.18, 0.25])
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    env = CatchMJX(a.run.split("_")[0], randomize=True)
    m = env.mj_model
    b = m.body("cup").id
    m0, I0 = float(m.body_mass[b]), m.body_inertia[b].copy()
    path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
    policy = load_policy(path, env.observation_size, env.action_size)
    print(f"{a.run} {label}; trained with catcher mass {m0*1000:.0f} g", flush=True)
    for mass in a.masses:
        m.body_mass[b] = mass; m.body_inertia[b] = I0 * mass / m0
        c, r, n = evaluate(env, policy, a.n, seed=1)
        print(f"  catcher {mass*1000:4.0f} g:  caught {c*100:5.1f}%  reached {r*100:5.1f}%  ({n} throws)", flush=True)


if __name__ == "__main__":
    main()
