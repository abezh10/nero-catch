import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import pickle, jax, jax.numpy as jp, numpy as np
from pathlib import Path
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from catch.cam_env import CatchCamMJX
env = CatchCamMJX("v2t", difficulty="mixed")
nets = ppo_networks.make_ppo_networks(48, 7, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(256,)*3, value_hidden_layer_sizes=(256,)*3)
st = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 64))
step = jax.jit(jax.vmap(env.step))
obs = []
for t in range(80):
    st = step(st, jp.zeros((64, 7))); obs.append(st.obs)
obs = jp.concatenate(obs)
for name in ["runs/rl/v2t_gpu/params_000000000000.pkl", "runs/rl/v2t_gpu/params_000112066560.pkl", "runs/rl/v2t_cam_mix/params_000039321600.pkl"]:
    p = pickle.load(open(name, "rb"))
    logits = nets.policy_network.apply(p[0], p[1], obs)
    scale = jax.nn.softplus(logits[:, 7:]) + 0.001
    print(f"{name.split('/')[-2]:12s} {name.split('_')[-1][:-4]:>14s}: action noise std median {float(jp.median(scale)):.3f}  (actions are -1..1)", flush=True)
