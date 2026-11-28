import pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX  # noqa: E402
from catch.train_mjx import extend_obs_restore  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.acme import running_statistics  # noqa: E402
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
e0 = CatchCamMJX("e2", difficulty="full", **kw)
e1 = CatchCamMJX("e2", difficulty="full", shape_amp=8.0, **kw)
print("obs", e0.observation_size, "->", e1.observation_size, "| mx has geom_aabb", hasattr(e1.mx, "geom_aabb"))
keys = jax.random.split(jax.random.PRNGKey(0), 4)
t = time.time()
s1 = jax.jit(jax.vmap(e1.reset))(keys); s0 = jax.jit(jax.vmap(e0.reset))(keys)
print(f"reset {time.time()-t:.0f}s | tile pos spread across envs (mm): {np.asarray(jp.std(s1.info['c_gpos'], axis=0)).max()*1000:.1f}")
rs = pickle.load(open(ROOT / "runs/rl/e2_stereo_ft_s/params_000052428800.pkl", "rb"))
rx = extend_obs_restore(rs, e1.observation_size, "check")
mk = lambda n: ppo_networks.make_inference_fn(ppo_networks.make_ppo_networks(n, e0.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(256,) * 3, value_hidden_layer_sizes=(256,) * 3))
p0 = mk(e0.observation_size)(rs[:2], deterministic=True); p1 = mk(e1.observation_size)(rx[:2], deterministic=True)
a0, _ = p0(s0.obs, jax.random.PRNGKey(1)); a1, _ = p1(s1.obs, jax.random.PRNGKey(1))
same = np.allclose(np.asarray(s0.obs), np.asarray(s1.obs)[:, :e0.observation_size])
print("base part of obs identical:", same, "| max action diff (should be ~0):", float(jp.abs(a0 - a1).max()))
st = jax.jit(jax.vmap(e1.step))
s = s1
for i in range(3):
    s = st(s, a1)
print("step ok, finite obs:", bool(jp.all(jp.isfinite(s.obs))))
