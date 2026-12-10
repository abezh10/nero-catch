import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from pathlib import Path
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)

def run(perfect, nominal_dyn, n=192):
    env = CatchCamMJX("v2t")
    if perfect:
        orig = env._ball_now
        def obs_true(data, info):
            info = dict(info)
            bp, bv = data.qpos[env.adr:env.adr+3], data.qvel[env.vadr:env.vadr+3]
            info["c_x"] = jp.concatenate([bp, bv]); info["c_tx"] = data.time
            return CatchCamMJX._obs(env, data, info)
        env._obs = obs_true
    def episode(key):
        st = env.reset(key)
        if nominal_dyn:
            i = dict(st.info)
            i.update(c_kp=jp.ones(7), c_kv=jp.ones(7), c_dd=jp.full(7, 0.1), c_adelay=jp.array(0), c_vscale=jp.array(1.0),
                     c_spin=jp.zeros(3), c_sr=jp.array(env.sr0), c_mc=jp.array(env.m_cup0))
            st = st.replace(info=i)
        def body(c, k):
            st, alive = c
            a, _ = POL(st.obs[None], k)
            st2 = env.step(st, a[0])
            return (st2, alive & (st2.done < 0.5)), (st2.metrics["caught"] * alive, st2.metrics["reached"] * alive)
        _, (c, r) = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, 260))
        return c.sum() > 0, r.sum() > 0
    c, r = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(11), n))
    print(f"perfect_ball={perfect!s:5} nominal_dynamics={nominal_dyn!s:5}: caught {np.mean(c)*100:5.1f}%  reached {np.mean(r)*100:5.1f}%", flush=True)

for p, d in [(True, True), (True, False), (False, True), (False, False)]:
    run(p, d)
