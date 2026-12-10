# In-frame check: share of the ball's flight inside each nominal camera's portrait frame, per baseline.
import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=["."]
import jax, jax.numpy as jp, numpy as np
from catch import cam_env as CE
env = CE.CatchCamMJX("v2t", difficulty="full", n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
def episode(key):
    st = env.reset(key)
    def body(st, _):
        st = env.step(st, jp.zeros(7)); d = st.pipeline_state
        return st, (d.qpos[env.adr:env.adr+3], jp.linalg.norm(d.qpos[env.adr:env.adr+3] - env._cup(d)[0]))
    return jax.lax.scan(body, st, None, length=130)[1]
P, D = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(7), 256))]
fl = (D > 0.05) & (P[..., 2] > 0.1)
f = (CE.W_PX / 2) / np.tan(CE.HFOV / 2)
for cy in (0.6, 0.9, 1.2, 1.5):
    az = np.arctan2(cy, 0.9 - CE.CAM_POS[0]); res = []
    for s in (-1, 1):
        pos = np.array([CE.CAM_POS[0], s * cy, CE.CAM_POS[2]]); R = np.asarray(CE.look_rot(-s * az, CE.CAM_EL, CE.CAM_ROLL))
        pc = (P - pos) @ R; u = CE.W_PX / 2 + f * pc[..., 0] / pc[..., 2]; v = CE.H_PX / 2 + f * pc[..., 1] / pc[..., 2]
        inn = (pc[..., 2] > 0.2) & (u > 0) & (u < CE.W_PX) & (v > 0) & (v < CE.H_PX)
        near = fl & (D < 0.5)
        res.append(f"whole flight {inn[fl].mean()*100:3.0f}%, last 0.5 m {inn[near].mean()*100:3.0f}%")
        both = None
    print(f"baseline {2*cy:.1f} m (aim {np.degrees(az):.0f} deg): cam A {res[0]} | cam B {res[1]}", flush=True)
