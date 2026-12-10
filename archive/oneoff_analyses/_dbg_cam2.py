import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
env = CatchCamMJX("v2t")
def episode(key):
    st = env.reset(key)
    def body(st, _):
        st = env.step(st, jp.zeros(7))
        d = st.pipeline_state
        bp = d.qpos[env.adr:env.adr+3]
        est = env._ball_now(st.info, d.time)[0]
        c = env._cup(d)[0]
        return st, (jp.linalg.norm(est-bp), jp.linalg.norm(bp-c), st.info["c_dbg"], d.time, bp)
    _, out = jax.lax.scan(body, st, None, length=130)
    i = st.info
    return out, (i["c_cpos"], i["c_cf"], i["c_lat"]-i["c_lat_b"], i["c_rbias"], i["c_rball"], i["c_pdrop"], i["c_sig_r"], i["c_T"], i["c_exp"])
out, par = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(7), 256))
err, dist, dbg, tt, bp = [np.asarray(x) for x in out]
par = [np.asarray(p) for p in par]
# error when the ball is 0.3-0.6 m from the cup on the way in (first time)
rows = []
for e in range(256):
    idx = np.where((dist[e] < 0.6) & (dist[e] > 0.3))[0]
    if len(idx) == 0: continue
    k = idx[0]
    newf = dbg[e,:k,4] > 0
    vis = dbg[e,:k,0][newf].mean() if newf.any() else 0
    inits = dbg[e,:k,3].sum()
    rej = ((dbg[e,:k,2] == 0) & (dbg[e,:k,0] > 0)).sum()
    rows.append((err[e,k], vis, inits, rej, par[2][e]*1000, par[3][e], par[4][e]*1000, par[5][e], par[7][e], tt[e,k], e))
rows = np.array(rows)
print("n", len(rows), "median err", np.median(rows[:,0])*100, "cm; p90", np.percentile(rows[:,0],90)*100)
print("worst 12: err_cm vis_frac inits rejected lat_err_ms rbias_px rball_mm pdrop T t")
for r in rows[np.argsort(-rows[:,0])][:12]:
    print(f"{r[0]*100:6.1f} {r[1]:.2f} {int(r[2])} {int(r[3])} {r[4]:5.1f} {r[5]:5.2f} {r[6]:5.1f} {r[7]:.2f} {r[8]:.2f} {r[9]:.2f}")
good = rows[rows[:,0] < 0.1]; bad = rows[rows[:,0] > 0.3]
print("good vs bad: vis", good[:,1].mean(), bad[:,1].mean(), "inits", good[:,2].mean(), bad[:,2].mean(), "rej", good[:,3].mean(), bad[:,3].mean())
