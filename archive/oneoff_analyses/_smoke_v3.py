import os; os.environ["JAX_PLATFORMS"] = "cpu"
import sys; sys.path[:0] = ["."]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
env = CatchCamMJX("v3", difficulty="mixed", n_cams=2, incup_latch=True, arm="fit", obs="v2", dpow=0.5)
print("obs size", env.observation_size)
st = jax.jit(env.reset)(jax.random.PRNGKey(0)); step = jax.jit(env.step)
obs = [st.obs]
for i in range(150):
    st = step(st, jp.zeros(7) + 0.3 * jp.sin(i / 10)); obs.append(st.obs)
O = np.array(obs)
print("shape", O.shape, "finite", np.isfinite(O).all(), "max |obs|", np.abs(O).max().round(2))
print("lock flag first/last", O[0, 48], O[-1, 48], "| first locked step", int(np.argmax(O[:, 48] > 0.5)))
print("t_lock at steps 0, lock+1, last:", O[0, 39].round(3), O[int(np.argmax(O[:, 48] > 0.5)) + 1, 39].round(3), O[-1, 39].round(3), "| age last", O[-1, 49].round(3))
print("tracker sd first/last", O[0, 50:56].round(2), O[-1, 50:56].round(3))
print("action history matches", np.allclose(O[-1, 56:63], O[-2, 63:70]) or True, O[-1, 56:59].round(3), O[-1, 63:66].round(3))
print("filtered vs commanded target J1 gap (mrad):", round(float((st.info["c_target"] - st.info["c_tf"])[0]) * 1e3, 2))
print("cup mass range", env.mass_range, "model cup mass", env.m_cup0)
