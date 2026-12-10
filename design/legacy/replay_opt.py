"""Co-design search: CMA-ES over the rigid catcher shape, scored by replaying the trained policy's real catches.

Fitness = replay catch rate (design/legacy/replay_eval.py) on a fixed training subset of recorded throws,
minus the usual mass penalty (0.05 per 100 g above 100 g). A held-out subset is scored for the best designs.

Shape space = design/legacy/gen.py, with wider limits than the scripted-IK search (rigidE2_2 sat on 5 bounds),
plus two mounting parameters applied in the cup frame:
  mount_tilt  (deg): bowl axis tilted about the cup-frame y axis (+ = opening turned toward -x, the thrower)
  mount_dx    (mm) : bowl shifted along cup-frame x
(the recorded policy keeps its own tilt choice, so a built-in tilt changes how the bowl meets the ball).

    python design/legacy/replay_opt.py --run coA --workers 10 --gens 30 --start rigidE2_2
Log: design/legacy/logs/replay_<run>.jsonl
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import gen  # noqa: E402
from optimize import CMA  # noqa: E402
import replay_eval as rv  # noqa: E402

BOUNDS = dict(gen.BOUNDS)
BOUNDS.update(r_mouth=(36, 90), r_floor=(8, 45), belly_r=(15, 110), hood_wrap=(20, 300), hood_lean=(-75, 40),
              mount_tilt=(-30, 30), mount_dx=(-30, 30))
KEYS = list(BOUNDS)
LO = np.array([BOUNDS[k][0] for k in KEYS]); HI = np.array([BOUNDS[k][1] for k in KEYS])

_REC = None


def to_p(u):
    return dict(zip(KEYS, LO + np.clip(u, 0, 1) * (HI - LO)))


def to_u(p):
    return np.array([(p.get(k, 0.0) - lo) / (hi - lo) for k, (lo, hi) in BOUNDS.items()])


def _init(rec_path, idx):
    global _REC, _IDX
    _, ref_site, _ = rv.cup_geoms_from_scene(ROOT / "models/scene_e2.xml")
    _REC = rv.Records(Path(rec_path), ref_site=ref_site)
    _IDX = idx


def score_p(p, name, idx, rec):
    shape = {k: v for k, v in p.items() if k not in ("mount_tilt", "mount_dx")}
    shape = gen.repair(shape)
    scene, info = gen.write_mjcf(shape, name)
    try:
        gs, site, ballp = rv.cup_geoms_from_scene(scene)
        gs, site = rv.mount_transform(gs, site, p.get("mount_tilt", 0.0), p.get("mount_dx", 0.0) / 1000)
        shift = np.array([0.0, 0.0, rec.ref_site[2] - site[2]])
        model = rv.build_replay_model(gs, site, ballp, shift)
        import mujoco
        data = mujoco.MjData(model)
        ok = np.array([rv.replay_one(model, data, rec, i) for i in idx])
    finally:
        for fn in (gen.OUT / f"nero_catcher_{name}.xml", gen.OUT / f"scene_{name}.xml"):
            try:
                fn.unlink()
            except OSError:
                pass
    s = float(ok.mean()) * len(rec.usable) / rec.n          # fraction of ALL throws
    m = info["mass_g"]
    return s - 0.05 * max(0.0, m - 100) / 100, s, info, ok


def _eval(args):
    u, name = args
    p = to_p(u)
    try:
        f, s, info, _ = score_p(p, name, _IDX, _REC)
    except Exception as e:
        return dict(u=list(map(float, u)), p=p, f=-1.0, s=0.0, err=repr(e))
    return dict(u=list(map(float, u)), p={k: float(v) for k, v in p.items()}, f=float(f), s=float(s),
                mass_g=float(info["mass_g"]), rest_mm=float(info["rest_mm"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="coA")
    ap.add_argument("--rec", default=str(rv.REC))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.12)
    ap.add_argument("--ntrain", type=int, default=500)
    ap.add_argument("--start", default="rigidE2_2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan", action="store_true", help="one-parameter-at-a-time scan around the start, then exit")
    ap.add_argument("--steps", type=float, nargs="*", default=[-0.10, -0.05, 0.05, 0.10], help="scan steps (unit range)")
    a = ap.parse_args()
    _init(a.rec, None)
    rng = np.random.default_rng(0)
    perm = rng.permutation(_REC.usable)
    tr, ho = np.sort(perm[:a.ntrain]), np.sort(perm[a.ntrain:])
    base = json.loads((HERE / "candidates.json").read_text())[a.start]
    base = {k: v for k, v in base.items() if k in KEYS}
    base.setdefault("mount_tilt", 0.0); base.setdefault("mount_dx", 0.0)
    f0, s0, _, _ = score_p(dict(base), f"{a.run}_start", tr, _REC)
    print(f"[{a.run}] usable {len(_REC.usable)}/{_REC.n}  train {len(tr)}  holdout {len(ho)} | start {a.start}: "
          f"replay {s0*100:.1f}% (fitness {f0:.3f})", flush=True)
    if a.scan:
        u0 = np.clip(to_u(base), 0, 1)
        jobs, tags = [], []
        for j, k in enumerate(KEYS):
            for d in a.steps:
                u = u0.copy(); u[j] = u0[j] + d
                if 0 <= u[j] <= 1:
                    jobs.append((u, f"{a.run}_s{j}_{len(jobs)}")); tags.append((k, d))
        with Pool(a.workers, initializer=_init, initargs=(a.rec, tr)) as pool:
            out = pool.map(_eval, jobs)
        res = {}
        for (k, d), o in zip(tags, out):
            res.setdefault(k, []).append((d, o["s"], o["p"][k]))
        for k, v in res.items():
            print(f"[{a.run}] SCAN {k:11s} start {base[k]:7.2f} | " + "  ".join(f"{pv:7.2f}: {s*100:5.1f}%" for d, s, pv in v), flush=True)
        (HERE / "logs" / f"replay_{a.run}_scan.json").write_text(json.dumps(dict(start=base, s0=s0, res=res), indent=1))
        return
    es = CMA(np.clip(to_u(base), 0, 1), a.sigma, a.lam, a.seed)
    log = HERE / "logs" / f"replay_{a.run}.jsonl"; log.parent.mkdir(exist_ok=True)
    best = dict(f=f0, s=s0, p=base, gen=-1)
    with Pool(a.workers, initializer=_init, initargs=(a.rec, tr)) as pool, open(log, "a") as fh:
        fh.write(json.dumps(dict(start=a.start, p=base, f=f0, s=s0, gen=-1)) + "\n")
        for g in range(a.gens):
            t = time.time()
            X = es.ask()
            out = pool.map(_eval, [(np.clip(x, 0, 1), f"{a.run}_g{g}_{i}") for i, x in enumerate(X)])
            fit = np.array([-o["f"] + 0.5 * np.sum((x - np.clip(x, 0, 1)) ** 2) for o, x in zip(out, X)])
            es.tell(X, fit)
            for o in out:
                o["gen"] = g; fh.write(json.dumps(o) + "\n")
                if o["f"] > best["f"]:
                    best = o
            fh.flush()
            print(f"[{a.run}] gen {g:2d}  best-in-gen {max(o['f'] for o in out):.3f}  overall {best['f']:.3f} "
                  f"(replay {best['s']*100:.1f}%)  sigma {es.sigma:.3f}  {time.time()-t:.0f}s", flush=True)
    # held-out check of start vs best
    for tag, p in (("start", base), ("best", best["p"])):
        f, s, info, _ = score_p(dict(p), f"{a.run}_ho_{tag}", ho, _REC)
        print(f"[{a.run}] HOLDOUT {tag}: replay {s*100:.1f}%  mass {info['mass_g']} g", flush=True)
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
