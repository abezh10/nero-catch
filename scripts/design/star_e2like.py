"""Sanity check: a star cup shaped roughly like e2, flown by the 60 fps e2 policy (shape inputs at zero weight)."""
import pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch import star_cup as SC  # noqa: E402
from catch.cam_env import CatchCamMJX  # noqa: E402
from catch.train_mjx import extend_obs_restore  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics  # noqa: E402
import star_search as ss  # noqa: E402
n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
p = extend_obs_restore(pickle.load(open(ROOT / "runs/rl/e2_60m_s/params_best.pkl", "rb")), env.observation_size, "chk")
net = ppo_networks.make_ppo_networks(env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize, policy_hidden_layer_sizes=(256,) * 3,
                                     value_hidden_layer_sizes=(256,) * 3)
policy = ppo_networks.make_inference_fn(net)(p[:2], deterministic=True)
R = np.tile(np.array([0.5, 0.75, 0.8, 0.8, 0.75, 0.55]), (8, 1)).ravel()     # ~ e2: r 63-79 mm, lip to ~66 mm
H = np.full(8, 0.19); H[0] = H[1] = H[7] = 0.25                                # rim ~74 mm, a bit higher at the back
designs = {"e2-like": np.concatenate([R, H, [0.69]]),
           "e2-like, rim 120": np.concatenate([R, np.full(8, 0.48), [0.69]]),
           "middle (all 0.5)": np.full(SC.N_CODE, 0.5)}
run = ss.make_eval(env, policy)
keys = jax.random.split(jax.random.PRNGKey(5), n)
t = time.time()
c = np.asarray(run(keys, jp.asarray(np.stack(list(designs.values())), jp.float32)))
for (k, u), ci in zip(designs.items(), c):
    print(f"{k:18s} catch {ci*100:5.1f}%  mass {float(SC.mass_g(jp.asarray(u), 1.0058)):.0f} g")
print(f"{time.time()-t:.0f}s, n={n}")
