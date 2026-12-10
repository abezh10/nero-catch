import os; os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, pickle, functools, time; sys.path[:0] = ["."]
import jax, jax.numpy as jp, numpy as np
import catch.train_mjx as T   # applies the device_put_replicated shim
from catch.cam_env import CatchCamMJX
from catch.mjx_env import wrap_fresh_light
from brax.training.agents.ppo import train as ppo, networks as ppo_networks
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", priv=True)
env = CatchCamMJX("v3", difficulty="mixed", dpow=0.5, **kw)
st = jax.jit(env.reset)(jax.random.PRNGKey(0))
print("obs shapes", {k: v.shape for k, v in st.obs.items()}, "declared", env.observation_size)
assert st.obs["privileged_state"].shape[0] == env.observation_size["privileged_state"][0]
st2 = jax.jit(env.step)(st, jp.zeros(7)); print("step ok, finite", bool(np.isfinite(st2.obs["privileged_state"]).all()))
plain = CatchCamMJX("v3", difficulty="mixed", dpow=0.5, **{**kw, "priv": False})
s3 = jax.jit(plain.reset)(jax.random.PRNGKey(0)); print("plain env obs", s3.obs.shape, "same as priv state:", bool(np.allclose(s3.obs, st.obs["state"])))
restore = pickle.load(open("runs/rl/v2t_stereo_v2b/params_best.pkl", "rb"))
t0 = time.time(); r2 = T.priv_restore(env, restore, "smoke", n_envs=8, n_steps=30); print(f"priv_restore {time.time()-t0:.0f}s")
nf = functools.partial(ppo_networks.make_ppo_networks, policy_hidden_layer_sizes=(256, 256, 256), value_hidden_layer_sizes=(256, 256, 256),
                       policy_obs_key="state", value_obs_key="privileged_state")
ev = CatchCamMJX("v3", difficulty="full", **kw)
def prog(step, m): print("  progress", step, {k: round(float(v), 3) for k, v in m.items() if "caught" in k or "value" in k or "loss" in k}, flush=True)
t0 = time.time()
mi, params, _ = ppo.train(environment=env, eval_env=ev, wrap_env_fn=wrap_fresh_light, num_timesteps=8 * 20 * 4 * 2, episode_length=260,
    num_envs=8, num_eval_envs=8, num_evals=2, deterministic_eval=True, learning_rate=3e-4, entropy_cost=5e-3,
    restore_params=r2, restore_value_fn=False, discounting=0.99, unroll_length=20, batch_size=8, num_minibatches=1,
    num_updates_per_batch=1, normalize_observations=True, network_factory=nf, seed=0, progress_fn=prog)
print(f"ppo.train ok in {time.time()-t0:.0f}s; policy params identical to restored before training? n/a")
# the trained policy must still run on plain 70-dim obs with the 'state' normalizer
pol = mi(params, deterministic=True); a, _ = pol(st.obs, jax.random.PRNGKey(1)); print("inference on dict obs ok", a.shape)
print("SMOKE OK")
