"""Watch a GPU-trained catching policy live, reloading the newest checkpoint as training saves them.

    python scripts/viz/watch_policy.py --run v2t_gpu                 # live window, newest checkpoint
    python scripts/viz/watch_policy.py --run v1_gpu --params best
    python scripts/viz/watch_policy.py --run v2t_gpu --video runs/v2t_gpu_latest.mp4 --n 6   # record instead

Runs on the CPU (JAX_PLATFORMS=cpu) so it doesn't slow the training on the GPU.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import mujoco.viewer
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.mjx_env import CatchMJX  # noqa: E402
from watch_throws import draw_extras, side_camera  # noqa: E402


class View:
    def __init__(self, p0):
        self.th, self.trail = {"p0": p0}, []


def best_from_metrics(run_dir):
    """(step, eval catch rate) of the best evaluated checkpoint, read from metrics.csv."""
    import csv
    f = run_dir / "metrics.csv"
    if not f.exists():
        return None, None
    best = (None, -1.0)
    for row in csv.DictReader(f.open()):
        ev = row.get("eval/episode_caught", "")
        step = int(float(row["step"]))
        if ev not in ("", None) and step > 0 and (run_dir / f"params_{step:012d}.pkl").exists() and float(ev) >= best[1]:
            best = (step, float(ev))
    return best


def newest_params(run_dir, which):
    if which == "best":
        # params_best.pkl from early runs was written before its eval (brax calls the checkpoint hook first),
        # so pick the best evaluated step from metrics.csv instead.
        step, ev = best_from_metrics(run_dir)
        if step is not None:
            return run_dir / f"params_{step:012d}.pkl", f"best: step {step:,} (eval {ev*100:.1f}%)"
    ps = sorted(run_dir.glob("params_0*.pkl"))
    if which != "best" and ps:
        return ps[-1], f"step {int(ps[-1].stem.split('_')[1]):,}"
    # A git clone has only params_best.pkl; the step checkpoints are on Hugging Face.
    best = run_dir / "params_best.pkl"
    return (best, "params_best.pkl") if best.exists() else (None, None)


def load_policy(path, obs_size, act_size):
    with path.open("rb") as f:
        params = pickle.load(f)
    norm = params[0]
    if isinstance(norm.mean, dict):   # trained with the privileged critic (--priv): the policy uses the "state" stats
        params = (norm.replace(mean=norm.mean["state"], std=norm.std["state"],
                               summed_variance=norm.summed_variance["state"]),) + tuple(params[1:])
    nets = ppo_networks.make_ppo_networks(obs_size, act_size,
                                          preprocess_observations_fn=running_statistics.normalize,
                                          policy_hidden_layer_sizes=(256, 256, 256),
                                          value_hidden_layer_sizes=(256, 256, 256))
    return jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2t_gpu")
    ap.add_argument("--params", default="latest", choices=["latest", "best"])
    ap.add_argument("--video", default=None)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run_dir = ROOT / "runs/rl" / a.run
    env = CatchMJX(a.run.split("_")[0], randomize=True)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    m = env.mj_model
    mj_data = mujoco.MjData(m)
    key = jax.random.PRNGKey(a.seed)

    path, label, policy = None, None, None
    print(f"waiting for a checkpoint in {run_dir} ...", flush=True)
    while path is None:
        path, label = newest_params(run_dir, a.params)
        if path is None:
            time.sleep(10)

    def episodes():
        nonlocal key, path, label, policy
        n = 0
        while True:
            new_path, new_label = newest_params(run_dir, a.params)
            if policy is None or new_path != path:
                path, label = new_path, new_label
                policy = load_policy(path, env.observation_size, env.action_size)
                print(f"loaded policy: {label}", flush=True)
            key, k_reset = jax.random.split(key)
            st = reset(k_reset)
            view = View(np.asarray(st.pipeline_state.qpos[env.adr:env.adr + 3]))
            caught = False
            for t in range(260):
                key, k_act = jax.random.split(key)
                act, _ = policy(st.obs, k_act)
                st = step(st, act)
                mjx.get_data_into(mj_data, m, st.pipeline_state)
                view.trail.append(mj_data.qpos[env.adr:env.adr + 3].copy())
                caught |= bool(st.metrics["caught"] > 0)
                yield view, t
                if bool(st.done):
                    break
            n += 1
            print(f"throw {n} ({label}): {'CAUGHT' if caught else 'missed'}", flush=True)
            yield None, None

    if a.video:
        import imageio.v3 as iio
        r = mujoco.Renderer(m, 720, 1280, max_geom=3000)
        cam, frames, done_eps = side_camera(), [], 0
        for view, t in episodes():
            if view is None:
                done_eps += 1
                if done_eps >= a.n:
                    break
                continue
            if t % 2 == 0:
                r.update_scene(mj_data, camera=cam); draw_extras(r.scene, view); frames.append(r.render())
        iio.imwrite(a.video, np.stack(frames), fps=50)
        print("wrote", a.video)
        return

    with mujoco.viewer.launch_passive(m, mj_data) as viewer:
        viewer.cam.lookat[:] = [2.1, 0, 0.9]; viewer.cam.distance = 6.0; viewer.cam.azimuth = 90; viewer.cam.elevation = -8
        for view, t in episodes():
            if not viewer.is_running():
                break
            if view is None:
                time.sleep(0.5)
                continue
            t0 = time.time()
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                draw_extras(viewer.user_scn, view)
            viewer.sync()
            time.sleep(max(0.0, env.ctrl_dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
