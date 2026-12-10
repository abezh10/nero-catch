"""How much does the arm cushion the ball? At the moment the ball enters the cup: ball speed, cup speed along the
ball's direction (moving with it = cushioning), relative impact speed; and the cup's motion over the next 0.2 s.
Outcome split: caught vs bounced out (entered but not caught).

    python scripts/eval/cushion_diag.py --run star_spec3_s --design design/star/designs/r3_best.json --n 512
"""
import argparse, json, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX  # noqa: E402
from catch import star_cup as SC  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="star_spec3_s"); ap.add_argument("--design", default="design/star/designs/r3_best.json")
ap.add_argument("--n", type=int, default=512); ap.add_argument("--ckpt", default=None, help="explicit params_*.pkl (default: run best)")
a = ap.parse_args()
u = jp.asarray(json.loads(Path(a.design).read_text())["u"], jp.float32)
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
path, label = (Path(a.ckpt), Path(a.ckpt).name) if a.ckpt else newest_params(ROOT / "runs/rl" / a.run, "best")
pol = load_policy(path, env.observation_size, env.action_size)


def ep(key):
    st = env.reset(key, star_u=u)

    def body(c, k):
        s, alive = c
        act, _ = pol(s.obs[None], k); s2 = env.step(s, act[0]); d = s2.pipeline_state
        bp, bv = d.qpos[env.adr:env.adr + 3], d.qvel[env.vadr:env.vadr + 3]
        Xc = d.xmat[env.cup_body].T @ (bp - d.xpos[env.cup_body])
        return (s2, alive & (s2.done < 0.5)), (SC.inside(u, Xc) & alive, bv, s2.info["c_cupv"], s2.metrics["caught"] * alive,
                                               d.qvel[:7])
    _, o = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, 260))
    return o
ins, bv, cv, ca, qd = [np.asarray(x) for x in jax.jit(jax.vmap(ep))(jax.random.split(jax.random.PRNGKey(2024), a.n))]
caught = ca.sum(1) > 0
rows = []
for i in range(a.n):
    if not ins[i].any():
        continue
    j = int(np.argmax(ins[i])); j0 = max(j - 1, 0)          # step before entry = arriving velocity
    v = bv[i, j0]; c = cv[i, j0]; dhat = v / (np.linalg.norm(v) + 1e-9)
    after = [float(cv[i, min(j + k, 259)] @ dhat) for k in (0, 5, 10, 20)]
    rows.append(dict(caught=bool(caught[i]), v_ball=float(np.linalg.norm(v)), v_cup_along=float(c @ dhat),
                     v_cup=float(np.linalg.norm(c)), v_rel=float(np.linalg.norm(v - c)), after=after,
                     qd_max=float(np.abs(qd[i, max(j - 10, 0):j + 20]).max())))
R = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "after"}
A = np.array([r["after"] for r in rows])
print(f"policy {label}: {len(rows)}/{a.n} throws entered the cup; caught {R['caught'].sum()}, bounced out {(~R['caught']).sum()}")
for name, m in (("caught", R["caught"]), ("bounced out", ~R["caught"])):
    if m.sum() == 0:
        continue
    print(f"  {name:11s}: ball {np.median(R['v_ball'][m]):.2f} m/s | cup speed {np.median(R['v_cup'][m]):.2f} m/s, along the ball's path "
          f"{np.median(R['v_cup_along'][m]):+.2f} m/s | relative impact {np.median(R['v_rel'][m]):.2f} m/s (p90 {np.percentile(R['v_rel'][m], 90):.2f})"
          f" | cup along path at +0/+50/+100/+200 ms: {np.round(np.median(A[m], 0), 2).tolist()}")
fr = R["v_cup_along"] / R["v_ball"]
print(f"  fraction of the ball's speed the cup matches at entry: median {np.median(fr)*100:.0f}%, p90 {np.percentile(fr, 90)*100:.0f}%")
for lo, hi in ((0, 3), (3, 4), (4, 5), (5, 6), (6, 9)):
    m = (R["v_rel"] >= lo) & (R["v_rel"] < hi)
    if m.sum():
        print(f"  relative impact {lo}-{hi} m/s: {m.sum():3d} throws, kept {R['caught'][m].mean()*100:5.1f}%")
print(f"  max joint speed around impact: median {np.median(R['qd_max']):.2f} rad/s (limit 3.14-3.92)")
