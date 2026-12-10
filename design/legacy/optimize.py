"""CMA-ES over the parametric catcher (design/legacy/gen.py), fitness = design/legacy/objective.py (CPU only).

    python design/legacy/optimize.py --run rigid --workers 3 --gens 24
    python design/legacy/optimize.py --run liner30 --liner 0.3 --workers 3 --gens 24
Log: design/legacy/logs/opt_<run>.jsonl (one line per evaluated design).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen  # noqa: E402

START = dict(z_rim=95, r_mouth=52, r_floor=20, belly_h=0.45, belly_r=50, lip=8, hood_h=70, hood_wrap=180,
             hood_lean=-10, hood_bulge=15, roof=5)


def _eval(args):
    u, name, kw = args
    from objective import score_params
    p = gen.repair(gen.from_unit(u))
    try:
        f, s, res, info = score_params(p, name, **kw)
    except Exception as e:  # broken geometry -> worst score
        return dict(u=list(map(float, u)), p=p, f=-1.0, s=0.0, err=repr(e))
    finally:
        for fn in (gen.OUT / f"nero_catcher_{name}.xml", gen.OUT / f"scene_{name}.xml"):
            try:
                fn.unlink()
            except OSError:
                pass
    return dict(u=list(map(float, u)), p={k: float(v) if not isinstance(v, bool) else v for k, v in p.items()},
                f=float(f), s=float(s), mass_g=float(info["mass_g"]), rest_mm=float(info["rest_mm"]),
                res={f"{k[0]:g}/{k[1]:g}/{k[2]:g}": v[0] for k, v in res.items()})


class CMA:
    """Plain (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial), minimisation, box [0,1]^n via clipping in evaluation."""

    def __init__(self, x0, sigma, lam=None, seed=0):
        n = len(x0); self.n = n
        self.lam = lam or 4 + int(3 * np.log(n)); self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1)); self.w = w / w.sum()
        self.mueff = 1 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.m, self.sigma = np.array(x0, float), sigma
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.rng = np.random.default_rng(seed); self.g = 0

    def ask(self):
        D2, B = np.linalg.eigh(self.C); D = np.sqrt(np.maximum(D2, 1e-20))
        self.B, self.D = B, D
        z = self.rng.standard_normal((self.lam, self.n))
        return self.m + self.sigma * (z * D) @ B.T

    def tell(self, X, f):
        idx = np.argsort(f); Xs = X[idx[:self.mu]]
        old = self.m.copy(); self.m = self.w @ Xs
        y = (self.m - old) / self.sigma
        Cinvsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvsqrt @ y
        self.g += 1
        hs = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.g)) / self.chiN < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        Y = (Xs - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (Y.T * self.w) @ Y)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rigid")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--gens", type=int, default=24)
    ap.add_argument("--lam", type=int, default=9)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--liner", type=float, default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rmax", type=float, default=None, help="cap the rim radius (mm) - compact designs")
    ap.add_argument("--zmax", type=float, default=None, help="cap the rim height (mm)")
    ap.add_argument("--errs", type=float, nargs="*", default=None, help="aim errors (cm) to score at, averaged (default 1.5)")
    ap.add_argument("--tilts", type=float, nargs="*", default=None, help="catcher tilts (deg), default 0 15 30")
    ap.add_argument("--start", default=None, help="start from a design in candidates.json (e.g. rigid_1)")
    a = ap.parse_args()
    if a.rmax: gen.BOUNDS["r_mouth"] = (gen.BOUNDS["r_mouth"][0], a.rmax)
    if a.zmax: gen.BOUNDS["z_rim"] = (gen.BOUNDS["z_rim"][0], a.zmax)
    kw = dict(n=a.n, liner=a.liner, contact="stiff")
    if a.errs:
        kw["errs"] = tuple(a.errs)
    if a.tilts:
        kw["tilts"] = tuple(a.tilts)
    log = HERE / "logs" / f"opt_{a.run}.jsonl"; log.parent.mkdir(exist_ok=True)
    base = json.loads((HERE / "candidates.json").read_text())[a.start] if a.start else START
    start = dict(base, r_mouth=min(base["r_mouth"], gen.BOUNDS["r_mouth"][1] - 3), z_rim=min(base["z_rim"], gen.BOUNDS["z_rim"][1] - 5))
    es = CMA(np.clip(gen.to_unit(gen.repair(start)), 0, 1), a.sigma, a.lam, a.seed)
    best = None
    with Pool(a.workers) as pool, open(log, "a") as fh:
        for g in range(a.gens):
            t = time.time()
            X = es.ask()
            out = pool.map(_eval, [(np.clip(x, 0, 1), f"{a.run}_g{g}_{i}", kw) for i, x in enumerate(X)])
            # fitness: penalise leaving the box so CMA's mean stays inside
            f = np.array([-o["f"] + 0.5 * np.sum((x - np.clip(x, 0, 1)) ** 2) for o, x in zip(out, X)])
            es.tell(X, f)
            for o in out:
                o["gen"] = g; fh.write(json.dumps(o) + "\n")
                if best is None or o["f"] > best["f"]:
                    best = o
            fh.flush()
            print(f"[{a.run}] gen {g:2d}  best-in-gen {max(o['f'] for o in out):.3f}  overall {best['f']:.3f}  "
                  f"sigma {es.sigma:.3f}  {time.time()-t:.0f}s", flush=True)
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
