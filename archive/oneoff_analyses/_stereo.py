import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from pathlib import Path
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from cam_sweep import evaluate
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
for nc in [1, 2]:
    for diff in ["0.0", "0.5", "1.0"]:
        env = CatchCamMJX("v2t", difficulty=diff, n_cams=nc)
        def episode(key):
            st = env.reset(key)
            def body(st, _):
                st = env.step(st, jp.zeros(7))
                d = st.pipeline_state
                bp = d.qpos[env.adr:env.adr+3]
                return st, (env._ball_now(st.info, d.time)[0] - bp, bp, d.time)
            _, out = jax.lax.scan(body, st, None, length=130)
            return out
        e, bp, tt = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(9), 256))]
        v = []
        for i in range(256):
            idx = np.where(bp[i, :, 0] < 0.35)[0]
            if len(idx):
                j = np.argmin(np.abs(tt[i] - (tt[i, idx[0]] - 0.2))); v.append(np.linalg.norm(e[i, j]))
        c, r = evaluate(env, POL, 256)
        print(f"{nc} webcam(s), difficulty {diff}: tracker error 200 ms before arrival median {np.median(v)*100:4.1f} cm (p90 {np.percentile(v,90)*100:4.1f})"
              f" | old policy caught {c*100:4.1f}% reached {r*100:4.1f}%", flush=True)
