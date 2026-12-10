"""Tracker benchmark: how well does the ball tracker predict where the ball will meet the catcher?

Runs the full-realism webcam env (policy flying the arm as usual) and measures, for every throw, the error of the
tracker's predicted closest-approach point vs the true one at 0.4 / 0.3 / 0.2 / 0.1 s before arrival.
Lower is better; the policy can only be as good as this. Each variant also reports the (untuned-policy) catch rate.

    python scripts/eval/tracker_bench.py --grid            # tune the spin tracker's noise settings
    python scripts/eval/tracker_bench.py --variants ekf6 spin
Writes runs/eval/tracker_bench.json (appends).
"""
import argparse, itertools, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
import catch.cam_env as ce  # noqa: E402
import diagnose as dg  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402

TIMES = (0.40, 0.30, 0.20, 0.10)


def impact_errors(outs):
    caught_s, reached_s, dist, perr, t_to, lock, alive = outs
    res = {}
    for T in TIMES:
        e = []
        for i in range(len(perr)):
            ok = (alive[i] > 0) & (lock[i] > 0) & (t_to[i] > 0)
            j = np.where(ok & (np.abs(t_to[i] - T) < 0.015))[0]
            if len(j):
                e.append(perr[i, j[0]])
        e = np.array(e) * 1000
        res[f"{T:.2f}s"] = {"median": float(np.median(e)), "p75": float(np.percentile(e, 75)),
                            "within_30mm": float((e < 30).mean())} if len(e) else None
    res["caught"] = float((caught_s.sum(1) > 0).mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2_stereo_ft_s"); ap.add_argument("--catcher", default="e2")
    ap.add_argument("--n", type=int, default=1024); ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--fix", nargs="*", default=[], help="e.g. spin  (benchmark with spin removed)")
    ap.add_argument("--spin_model", default="const", choices=["const", "magnus"], help="ball physics")
    ap.add_argument("--magnus_grid", action="store_true", help="tune the magnus tracker")
    ap.add_argument("--fps", type=float, default=60.0, help="camera frame rate")
    ap.add_argument("--set", nargs="*", default=[], help="tracker:K=V,K=V  e.g. magnus:SIGMA_A_SPIN=0.8,S_PRIOR=0.04")
    a = ap.parse_args()
    path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
    env0 = dg.make_env(a.catcher)
    policy = load_policy(path, env0.observation_size, env0.action_size)
    out_f = ROOT / "runs" / "eval" / "tracker_bench.json"
    allres = json.loads(out_f.read_text()) if out_f.exists() else {}
    jobs = [(v, {}) for v in a.variants]
    for s in a.set:
        tr, _, kv = s.partition(":")
        jobs.append((tr, {k: float(v) for k, v in (p.split("=") for p in kv.split(",") if p)}))
    if a.grid:
        for sa, sw, pr in itertools.product((0.3, 0.5, 0.8), (0.0, 0.2, 0.5), (0.2, 0.35, 0.5)):
            jobs.append(("spin", dict(SIGMA_A_SPIN=sa, SIGMA_AW=sw, A_SIDE_PRIOR=pr)))
    if a.magnus_grid:
        for sa, sw, pr in itertools.product((0.3, 0.5, 0.8), (0.0, 0.01, 0.03), (0.04, 0.07, 0.1)):
            jobs.append(("magnus", dict(SIGMA_A_SPIN=sa, SIGMA_SW=sw, S_PRIOR=pr)))
    defaults = {k: getattr(ce, k) for k in ("SIGMA_A_SPIN", "SIGMA_AW", "A_SIDE_PRIOR", "SIGMA_A", "SIGMA_SW", "S_PRIOR")}
    for tracker, params in jobs:
        for k, v in defaults.items():
            setattr(ce, k, v)
        for k, v in params.items():
            setattr(ce, k, v)                       # module constants read at trace time
        name = (f"[{a.spin_model} {a.fps:g}fps] " + tracker + "".join(f" {k}={v}" for k, v in params.items())
                + (f" fix={'+'.join(a.fix)}" if a.fix else ""))
        t = time.time()
        env = dg.make_env(a.catcher, tracker=tracker, fix=tuple(a.fix), spin_model=a.spin_model, fps=a.fps)
        r = impact_errors(dg.run(env, policy, a.n, a.seed, trace=True))
        allres[name] = r
        out_f.write_text(json.dumps(allres, indent=1))
        print(f"{name:55s} | " + "  ".join(f"{T}: {r[T]['median']:5.1f} mm" for T in ("0.30s", "0.20s", "0.10s"))
              + f" | caught {r['caught']*100:4.1f}%  [{time.time()-t:.0f}s]", flush=True)
    for k, v in defaults.items():
        setattr(ce, k, v)


if __name__ == "__main__":
    main()
