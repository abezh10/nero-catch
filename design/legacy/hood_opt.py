"""CMA-ES over design/legacy/hooded_catcher.py parameters; fitness = scripted catch rate in MuJoCo (CPU only).

Fitness (same protocol as design/legacy/objective.py, realistic 'stiff' ball contact):
  each design is placed by 6-D IK so the ball's predicted path passes through its rest point, window facing the
  thrower, bowl tilted toward the thrower by `tilt`; 30 throws x (tilt 0/15/30/45/60) x (aim -15/0/+15 mm), every
  throw with a 1.5 cm (per axis) aim error; score = mean catch fraction of the best 3 settings
  (the policy can pick the best way to hold it) - mass penalty (0.10 per 100 g above 130 g total, v3's mass).

    python design/legacy/hood_opt.py --run hoodA --workers 6 --gens 30
    python design/legacy/hood_opt.py --run hoodL --start top:hood_hoodB_2 --lip0 6 --errs 1.5 3 --tilts 0 15 30 --sigma 0.2
(Runs hoodA/hoodB were made before the lip knobs existed: their logs can't be --resume'd with this version.)
Log: design/legacy/logs/hood_<run>.jsonl  (one line per design, with every parameter)
"""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hood_gen as hg  # noqa: E402
from hood_gen import hc  # noqa: E402
from optimize import CMA  # noqa: E402

# optimised knobs: name -> (low, high). Heights are fractions of total_height, chained so they stay ordered.
SPACE = {
    "total_height": (120.0, 240.0),
    "funnel_top_at": (0.15, 0.45),
    "g_waist": (0.05, 0.35),          # waist_at = funnel_top_at + g_waist
    "g_belly": (0.05, 0.40),          # belly_at = waist_at + g_belly (<= 0.93)
    "funnel_top_radius": (30.0, 60.0),
    "waist_radius": (36.0, 80.0),
    "belly_radius": (40.0, 85.0),
    "hood_flare": (-0.5, 1.5),
    "dome_exponent": (1.5, 5.0),
    "hood_back_scale": (0.6, 1.6),
    "hood_front_scale": (0.6, 1.6),
    "hood_width_scale": (0.7, 1.5),
    "hood_lean": (-40.0, 30.0),
    "hood_squareness": (2.0, 4.0),
    "opening_sill_at": (0.20, 0.75),
    "g_open": (0.15, 0.75),           # opening_top_at = sill + g_open (clipped below the dome)
    "opening_half_width": (36.0, 120.0),
    "opening_cut_x": (-30.0, 40.0),
    "sill_arch": (-20.0, 30.0),
    "top_arch": (0.0, 40.0),
    "opening_top_corner": (5.0, 40.0),
    "lip_depth": (0.0, 20.0),         # retaining ledge (0 = none); clamped so the ball still passes the hole
    "lip_frac": (0.0, 1.0),           # ledge height: 0 = just above the floor, 1 = just under the window sill
}
KEYS = list(SPACE)
LO = np.array([SPACE[k][0] for k in KEYS]); HI = np.array([SPACE[k][1] for k in KEYS])


def to_params(u):
    v = dict(zip(KEYS, LO + np.clip(u, 0, 1) * (HI - LO)))
    H = v["total_height"]
    # keep control heights just over 5 mm apart (hooded_catcher.check needs > 5 mm), so short catchers stay valid
    hub = hc.Params().hub_height; gap = 5.05 / H
    v["funnel_top_at"] = max(v["funnel_top_at"], hub / H + gap)
    waist = max(v["funnel_top_at"] + v["g_waist"], v["funnel_top_at"] + gap)
    belly = min(max(waist + v["g_belly"], waist + gap), 1 - gap, 0.93)
    top = min(v["opening_sill_at"] + v["g_open"], (H - 3.0 - 1.0) / H)
    kw = {k: v[k] for k in KEYS if not k.startswith("g_") and k not in ("lip_depth", "lip_frac")}
    kw.update(waist_at=waist, belly_at=belly, opening_top_at=top)
    p = hc.Params(**kw)
    if "lip_depth" in v and v["lip_depth"] >= 1.0:
        lo, hi = _lip_range(p)
        p = replace(p, lip_at=(lo + v["lip_frac"] * (hi - lo)) / H)
        r_free = hc.lip_hole_radius(p)                    # hole radius with lip_depth = 0 (inner wall)
        depth = min(v["lip_depth"], r_free - hc.LIP_MIN_HOLE - 0.5)
        if depth >= 1.0:
            p = replace(p, lip_depth=depth)
    return p


def _lip_range(p):
    """Allowed ledge-top heights (mm): above the floor, below the window sill."""
    return p.z_floor + p.wall + 6.0, p.z_sill - p.wall - 1.0


def from_params(p):
    d = asdict(p)
    v = {k: d[k] for k in KEYS if not k.startswith("g_") and k not in ("lip_depth", "lip_frac")}
    v["g_waist"] = p.waist_at - p.funnel_top_at
    v["g_belly"] = p.belly_at - p.waist_at
    v["g_open"] = p.opening_top_at - p.opening_sill_at
    lo, hi = _lip_range(p)
    v["lip_depth"] = p.lip_depth
    v["lip_frac"] = float(np.clip((p.lip_at * p.total_height - lo) / max(hi - lo, 1e-6), 0, 1))
    x = np.array([v[k] for k in KEYS])
    return (x - LO) / (HI - LO)


def score_params(p, name, n=30, tilts=(0, 15, 30, 45, 60), aims=(-15, 0, 15), err=1.5, k_best=3, mass_pen=0.10, seed=7,
                 errs=None):
    """errs: tuple of aim errors (cm) -> score = mean over errors of the top-k settings at that error."""
    from objective import load, evaluate, make_throws, aim_errors
    errs_cm = tuple(errs) if errs else (err,)
    scene, info = hg.write_scene(p, name)
    try:
        model = load(scene, "stiff")
        throws, aerr = make_throws(n, seed), aim_errors(n, seed + 116)
        settings = [(t, a, e) for e in errs_cm for t in tilts for a in aims]
        res = evaluate(model, settings, throws, aerr, "full")
    finally:
        for f in (hg.OUT / f"nero_catcher_{name}.xml", hg.OUT / f"scene_{name}.xml"):
            try:
                f.unlink()
            except OSError:
                pass
    s = float(np.mean([np.mean(sorted((c / nn for (t, a, e), (c, r, nn) in res.items() if e == ec), reverse=True)[:k_best])
                       for ec in errs_cm]))
    return s - mass_pen * max(0.0, info["mass_total_g"] - 130) / 100, s, res, info


def _eval(args):
    u, name, kw = args
    try:
        p = to_params(u)
        f, s, res, info = score_params(p, name, **kw)
        return dict(u=list(map(float, u)), p=asdict(p), f=float(f), s=float(s), mass_g=float(info["mass_total_g"]),
                    rest_mm=float(info["rest_mm"]), res={f"{k[0]:g}/{k[1]:g}/{k[2]:g}": v[0] for k, v in res.items()})
    except Exception as e:  # invalid geometry -> worst score
        return dict(u=list(map(float, u)), f=-1.0, s=0.0, err=repr(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hoodA")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="noroof", help="default | noroof | top:<key in logs/hood_top.json>")
    ap.add_argument("--errs", type=float, nargs="*", default=[1.5], help="aim errors (cm) to score at, averaged")
    ap.add_argument("--tilts", type=float, nargs="*", default=[0, 15, 30, 45, 60])
    ap.add_argument("--lip0", type=float, default=0.0, help="starting lip depth (mm)")
    ap.add_argument("--lipfrac0", type=float, default=0.9, help="starting lip height (0 floor .. 1 sill)")
    ap.add_argument("--freeze", nargs="*", default=[], help="knobs held at the start value (e.g. opening_sill_at g_open)")
    ap.add_argument("--resume", action="store_true", help="replay design/legacy/logs/hood_<run>.jsonl and continue")
    a = ap.parse_args()
    if a.start.startswith("top:"):
        p0 = hc.Params(**json.loads((HERE / "logs" / "hood_top.json").read_text())[a.start[4:]]["p"])
    else:
        p0 = hc.Params() if a.start == "default" else hc.Params(opening_top_at=0.98, opening_top_corner=10.0)
    u0 = from_params(p0)
    u0[KEYS.index("lip_depth")] = (a.lip0 - LO[KEYS.index("lip_depth")]) / (HI - LO)[KEYS.index("lip_depth")]
    u0[KEYS.index("lip_frac")] = a.lipfrac0
    u0 = np.clip(u0, 0, 1)
    free = [i for i, k in enumerate(KEYS) if k not in a.freeze]
    assert all(k in KEYS for k in a.freeze), f"unknown knob in --freeze: {a.freeze}"

    def full(xr):                      # CMA searches the free knobs only; frozen ones stay at the start value
        x = u0.copy(); x[free] = xr
        return x
    es = CMA(u0[free], a.sigma, a.lam, a.seed)
    kw = dict(errs=tuple(a.errs), tilts=tuple(a.tilts))
    log = HERE / "logs" / f"hood_{a.run}.jsonl"; log.parent.mkdir(exist_ok=True)
    best, g0 = None, 0
    if a.resume and log.exists():
        # CMA is deterministic for a given seed: replay every complete logged generation (same asks, logged scores)
        rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        by_gen = {}
        for o in rows:
            by_gen.setdefault(o["gen"], []).append(o)
        while len(by_gen.get(g0, [])) == a.lam:
            Xr = es.ask(); X = [full(x) for x in Xr]; out = by_gen[g0]
            drift = max(np.abs(np.clip(x, 0, 1) - np.array(o["u"])).max() for o, x in zip(out, X))
            if drift > 1e-6:
                raise SystemExit(f"resume: gen {g0} replay does not match the log (max diff {drift:.2e}); wrong seed/lam/start?")
            es.tell(Xr, np.array([-o["f"] + 0.5 * np.sum((x - np.clip(x, 0, 1)) ** 2) for o, x in zip(out, X)]))
            for o in out:
                if best is None or o["f"] > best["f"]:
                    best = o
            g0 += 1
        if any(g >= g0 for g in by_gen):          # drop a partially written generation
            log.write_text("".join(json.dumps(o) + "\n" for o in rows if o["gen"] < g0))
        print(f"[{a.run}] resumed after {g0} generations, best so far {best['f'] if best else float('nan'):.3f}, sigma {es.sigma:.3f}", flush=True)
    with Pool(a.workers) as pool, open(log, "a") as fh:
        for g in range(g0, a.gens):
            t = time.time()
            Xr = es.ask(); X = [full(x) for x in Xr]
            out = pool.map(_eval, [(np.clip(x, 0, 1), f"{a.run}_g{g}_{i}", kw) for i, x in enumerate(X)])
            f = np.array([-o["f"] + 0.5 * np.sum((x - np.clip(x, 0, 1)) ** 2) for o, x in zip(out, X)])
            es.tell(Xr, f)
            for o in out:
                o["gen"] = g; fh.write(json.dumps(o) + "\n")
                if best is None or o["f"] > best["f"]:
                    best = o
            fh.flush()
            nbad = sum(1 for o in out if "err" in o)
            print(f"[{a.run}] gen {g:2d}  best-in-gen {max(o['f'] for o in out):.3f}  overall {best['f']:.3f} "
                  f"(catch {best['s']:.3f}, {best.get('mass_g', 0):.0f} g)  invalid {nbad}/{len(out)}  sigma {es.sigma:.3f}  "
                  f"{time.time()-t:.0f}s", flush=True)
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
