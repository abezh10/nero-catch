"""Re-score the strongest designs of a search log on fresh throws and save the top k as JSON (CPU-friendly).

    python scripts/design/star_top.py --tag r1 --run star_sc1_s --params_step 26214400 --cand 7 --n 256 --k 3
"""
import argparse, json, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
import star_search as ss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="r1"); ap.add_argument("--run", default="star_sc1_s")
ap.add_argument("--cand", type=int, default=7); ap.add_argument("--n", type=int, default=256); ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()
out = ROOT / "runs/star_search"
recs = [json.loads(l) for l in open(out / f"{a.tag}.jsonl")]
recs.sort(key=lambda r: -r["f"])
best = json.loads((out / f"{a.tag}_best.json").read_text())
cands, U = [], []
for r in [dict(u=best["u"], mass_g=best["mass_g"], src="search winner (held-out)")] + recs:
    u = np.array(r["u"])
    if r.get("mass_g", 0) > 250 or any(np.linalg.norm(u - v) < 0.15 for v in U):
        continue
    U.append(u); cands.append(dict(u=u.tolist(), mass_g=r["mass_g"], src=r["src"] if "src" in r else f"gen {r['gen']} sample ({r['catch']*100:.0f}% in search)"))
    if len(U) == a.cand:
        break
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
run = ss.make_eval(env, load_policy(path, env.observation_size, env.action_size))
keys = jax.random.split(jax.random.PRNGKey(777), a.n)
c = np.concatenate([np.asarray(run(keys[i::4], jp.asarray(np.stack(U), jp.float32)))[None] for i in range(4)]).mean(0)
o = np.argsort(-c)
for rank, i in enumerate(o):
    print(f"{rank+1}. catch {c[i]*100:5.1f}%  mass {cands[i]['mass_g']:.0f} g  ({cands[i]['src']})", flush=True)
for rank, i in enumerate(o[:a.k]):
    (out / f"{a.tag}_top{rank+1}.json").write_text(json.dumps(dict(cands[i], catch=float(c[i]), n=a.n, policy=label)))
