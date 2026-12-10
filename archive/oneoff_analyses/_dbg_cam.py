import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX, project, BALL_R
env = CatchCamMJX("v2t")
reset, step = jax.jit(env.reset), jax.jit(env.step)
st = reset(jax.random.PRNGKey(5))
i = st.info
print("cam true pos", np.round(i["c_cpos"],3), "f", float(i["c_cf"]), "lat", float(i["c_lat"]), "T", float(i["c_T"]))
for k in range(120):
    st = step(st, jp.zeros(7))
    d = st.pipeline_state; i = st.info
    bp = np.asarray(d.qpos[env.adr:env.adr+3]); est = np.asarray(env._ball_now(i, d.time)[0])
    dbg = np.asarray(i["c_dbg"])
    if dbg[4] > 0:
        print(f"t={float(d.time):.2f} vis={int(dbg[0])} nis={dbg[1]:8.1f} acc={int(dbg[2])} init={int(dbg[3])} "
              f"meas=({dbg[5]:6.0f},{dbg[6]:5.0f},{dbg[7]:5.1f}) true=({dbg[8]:6.0f},{dbg[9]:5.0f},{dbg[10]:5.1f}) "
              f"ball={np.round(bp,2)} err={np.linalg.norm(est-bp)*100:5.1f}cm nrej={int(i['c_nrej'])}")
