import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from pathlib import Path
from catch.cam_env import CatchCamMJX, CAM_KEYS
from watch_policy import load_policy, newest_params
path, label = newest_params(Path("runs/rl/v2t_stereo"), "latest")
POL = load_policy(path, 48, 7)
print("policy", label, flush=True)
env0 = CatchCamMJX("v2t", difficulty="0.0", n_cams=2, incup_latch=True)
env1 = CatchCamMJX("v2t", difficulty="1.0", n_cams=2, incup_latch=True)
CAM = list(CAM_KEYS) + ["c_rball"]
DYN = ["c_kp", "c_kv", "c_dd", "c_sr", "c_vscale", "c_adelay", "c_spin"]
for name, keys in [("nothing (ideal)", []), ("cameras at full realism", CAM), ("arm randomization at full", DYN), ("both (full difficulty)", CAM + DYN)]:
    def episode(key):
        st = env0.reset(key); s1 = env1.reset(key)
        info = dict(st.info)
        for k in keys: info[k] = s1.info[k]
        st = st.replace(info=info)
        def body(c, k):
            st, alive = c
            a, _ = POL(st.obs[None], k)
            st2 = env0.step(st, a[0])
            return (st2, alive & (st2.done < 0.5)), (st2.metrics["caught"] * alive, st2.metrics["reached"] * alive)
        _, (c, r) = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, 260))
        return c.sum() > 0, r.sum() > 0
    c, r = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(4), 256))
    print(f"{name:30s}: caught {np.mean(c)*100:5.1f}%  reached {np.mean(r)*100:5.1f}%", flush=True)
