"""Manufacturing robustness: catch rate of a policy on its design vs randomly perturbed copies of the design.
A code perturbation of sigma 0.02 is ~1 mm of wall radius and ~3 mm of rim height (print / assembly error).

    python scripts/eval/star_robust.py --run star_spec_s --design design/star/designs/r2_best.json --k 8 --n 128
"""
import argparse, json, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
import star_search as ss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="star_spec_s"); ap.add_argument("--design", default="design/star/designs/r2_best.json")
ap.add_argument("--k", type=int, default=8); ap.add_argument("--n", type=int, default=128)
ap.add_argument("--sigmas", default="0.02,0.05")
a = ap.parse_args()
u0 = np.array(json.loads(Path(a.design).read_text())["u"])
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
run = ss.make_eval(env, load_policy(path, env.observation_size, env.action_size))
rng = np.random.default_rng(0)
keys = jax.random.split(jax.random.PRNGKey(31), a.n)
print(f"policy {label}", flush=True)
for s in [0.0] + [float(x) for x in a.sigmas.split(",")]:
    U = np.clip(u0[None] + s * rng.normal(size=(1 if s == 0 else a.k, u0.size)), 0, 1)
    c = np.asarray(run(keys, jp.asarray(U, jp.float32)))
    print(f"sigma {s:.2f}: catch mean {c.mean()*100:5.1f}%  min {c.min()*100:5.1f}%  per copy {np.round(c*100).astype(int).tolist()}", flush=True)
