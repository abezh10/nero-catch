import sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch.cam_env import CatchCamMJX  # noqa: E402
import star_build  # noqa: E402
print("g_per_cm3 (gen calibration):", round(star_build.g_per_cm3(), 4))
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
e = CatchCamMJX("star", difficulty="full", star_g_per_cm3=star_build.g_per_cm3(), **kw)
print("obs size", e.observation_size)
keys = jax.random.split(jax.random.PRNGKey(0), 4)
t = time.time(); s = jax.jit(jax.vmap(e.reset))(keys)
print(f"reset {time.time()-t:.0f}s obs {s.obs.shape} | cup mass g {np.round(np.asarray(s.info['c_mc'])*1000)} | rest z mm {np.round(np.asarray(s.info['c_rest'][:,2])*1000,1)}")
d = s.pipeline_state
print("cup_center world z per env (differs if rest differs):", np.round(np.asarray(d.site_xpos[:, e.site, 2]), 3))
st = jax.jit(jax.vmap(e.step)); a = jp.zeros((4, e.action_size))
for i in range(3):
    s = st(s, a)
print("step ok, finite:", bool(jp.all(jp.isfinite(s.obs))))
