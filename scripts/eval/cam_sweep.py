"""Catch rate of a webcam-trained policy at several difficulty levels (0 = ideal webcam + nominal arm,
1 = full pessimistic realism). Runs on the CPU so it doesn't disturb GPU training.

    python scripts/eval/cam_sweep.py --run v2t_cam_mix                 # newest checkpoint
    python scripts/eval/cam_sweep.py --run v2t_cam_mix --params best --n 512
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402


def evaluate(env, policy, n, seed=0):
    def episode(key):
        st = env.reset(key)

        def body(c, k):
            st, alive = c
            a, _ = policy(st.obs[None], k)
            st2 = env.step(st, a[0])
            return (st2, alive & (st2.done < 0.5)), (st2.metrics["caught"] * alive, st2.metrics["reached"] * alive)
        _, (c, r) = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, 260))
        return c.sum() > 0, r.sum() > 0
    c, r = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(seed), n))
    return float(np.mean(c)), float(np.mean(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2t_cam_mix")
    ap.add_argument("--params", default="latest", choices=["latest", "best"])
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--cams", type=int, default=2)
    a = ap.parse_args()
    path, label = newest_params(ROOT / "runs/rl" / a.run, a.params)
    env0 = CatchCamMJX("v2t", n_cams=a.cams, incup_latch=True)
    policy = load_policy(path, env0.observation_size, env0.action_size)
    print(f"{a.run} {label}", flush=True)
    for d in a.levels:
        c, r = evaluate(CatchCamMJX("v2t", difficulty=str(d), n_cams=a.cams, incup_latch=True), policy, a.n)
        print(f"  difficulty {d:4.2f}: caught {c*100:5.1f}%  reached {r*100:5.1f}%  ({a.n} throws)", flush=True)


if __name__ == "__main__":
    main()
