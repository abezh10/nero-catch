"""How do individual designs from the training prior fare with a star policy checkpoint? (CPU-friendly)"""
import sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch import star_cup as SC  # noqa: E402
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy  # noqa: E402
import star_search as ss  # noqa: E402
ckpt, nd, n = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
policy = load_policy(ckpt, env.observation_size, env.action_size)
U = np.stack([np.asarray(SC.random_code(k)) for k in jax.random.split(jax.random.PRNGKey(11), nd)])
run = ss.make_eval(env, policy)
t = time.time()
c = np.asarray(run(jax.random.split(jax.random.PRNGKey(2), n), jp.asarray(U, jp.float32)))
R, H, rf = [], [], []
for u in U:
    r, h, f = [np.asarray(a) for a in SC.split(jp.asarray(u))]; R.append(r.mean()); H.append(h.mean()); rf.append(f)
o = np.argsort(-c)
print(f"{ckpt.name}: {nd} random designs x {n} throws, mean {c.mean()*100:.1f}%  [{time.time()-t:.0f}s]")
print("catch % sorted:", np.round(c[o] * 100).astype(int).tolist())
for i in o[:5]:
    print(f"  top: catch {c[i]*100:.0f}%  mean wall r {R[i]*1000:.0f} mm  mean rim {H[i]*1000:.0f} mm  floor r {rf[i]*1000:.0f} mm  front rim {float(SC.split(jp.asarray(U[i]))[1][4])*1000:.0f} mm")
print("corr(catch, mean wall r)", np.corrcoef(c, R)[0, 1].round(2), " corr(catch, mean rim)", np.corrcoef(c, H)[0, 1].round(2))
np.save(ROOT / "runs/star_search/spread_U.npy", U); np.save(ROOT / "runs/star_search/spread_c.npy", c)
