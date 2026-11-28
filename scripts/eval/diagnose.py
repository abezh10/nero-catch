"""Where does the webcam policy lose catches? Two parts, on the GPU:

1. Ablations: the same policy on the same 2048 throws, changing one realism factor at a time
   (camera rate, number of cameras, latency, detector noise, all sensing ideal).
2. Failure breakdown at full realism, per throw: caught / bounced out (reached, not held) / missed (never within 6 cm),
   closest approach of ball to the catcher, and the tracker's error in the predicted impact point vs time before arrival.

    python scripts/eval/diagnose.py --run e2_stereo_ft_s --catcher e2 [--n 2048] [--only base,fps60]
Writes runs/rl/<run>/diagnose.json.
"""
import argparse, json, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
import catch.cam_env as ce  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402

STEPS = 260
TRACKER = "ekf6"
SPIN_MODEL = "const"
FPS_DEFAULT = 30.0


def make_env(catcher, cams=2, difficulty="full", lat=None, noise=True, fix=(), tracker=None, spin_model=None, fps=None):
    env = ce.CatchCamMJX(catcher, difficulty=difficulty, n_cams=cams, incup_latch=True, arm="fit", obs="v2", contact="stiff",
                         tracker=tracker or TRACKER, spin_model=spin_model or SPIN_MODEL,
                         fps=fps or FPS_DEFAULT)
    orig = env._sample_cam

    def sample(*args, **kw):
        c = orig(*args, **kw)
        if lat is not None:                      # fixed total camera latency (s), tracker knows it to +-1 ms
            c["c_lat"] = jp.array(lat); c["c_lat_b"] = jp.array(lat)
        if not noise:                            # perfect detector: no pixel noise, radius bias, dropouts or outliers
            for k in ("c_sig_c", "c_sig_r", "c_rbias", "c_pdrop", "c_pout"):
                c[k] = jp.zeros_like(c[k])
        return c
    env._sample_cam = sample
    if fix:                                      # override per-throw randomization after reset (step re-reads info)
        orig_reset = env.reset

        def reset(key):
            st = orig_reset(key)
            info = dict(st.info)
            if "arm" in fix:                     # arm exactly as measured: nominal gains, damping, filter, no delay/slowdown
                info.update(c_kp=jp.ones(7), c_kv=jp.ones(7), c_dd=jp.full(7, 0.1), c_tau=env.tau0,
                            c_adelay=jp.array(0), c_vscale=jp.array(1.0))
            if "calib" in fix:                   # tracker knows every camera exactly (pose, focal, latency, rolling shutter)
                info.update(c_bpos=info["c_cpos"], c_bR=info["c_cR"], c_bf=info["c_cf"], c_lat_b=info["c_lat"],
                            c_ro_b=info["c_ro"])
            if "ball" in fix:                    # no spin; drag equal to what the tracker assumes
                info.update(c_spin=jp.zeros(3), c_cdrag=jp.array(env.c_nom), c_rball=jp.array(ce.BALL_R))
            if "spin" in fix:
                info.update(c_spin=jp.zeros(3))
            if "drag" in fix:
                info.update(c_cdrag=jp.array(env.c_nom))
            return st.replace(info=info)
        env.reset = reset
    return env


def run(env, policy, n, seed, trace):
    def episode(key):
        st = env.reset(key)

        def body(c, k):
            st, alive = c
            a, _ = policy(st.obs[None], k)
            st2 = env.step(st, a[0])
            d = st2.pipeline_state
            out = (st2.metrics["caught"] * alive, st2.metrics["reached"] * alive)
            if trace:
                cup, _, _ = env._cup(d)
                bp, bv = d.qpos[env.adr:env.adr + 3], d.qvel[env.vadr:env.vadr + 3]
                ep, ev = env._ball_now(st2.info, d.time)
                Pt, tt, _, _ = env._predict(bp, bv, cup)            # true predicted closest point to the catcher
                Pe, te, _, _ = env._predict_acc(ep, ev, cup, ce.G + env._a_side(st2.info))   # tracker's prediction
                out = out + (jp.linalg.norm(bp - cup), jp.linalg.norm(Pe - Pt), tt, st2.info["c_init"].astype(jp.float32),
                             alive.astype(jp.float32))
            return (st2, alive & (st2.done < 0.5)), out
        _, outs = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, STEPS))
        return outs
    outs = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(seed), n))
    return [np.asarray(o) for o in outs]


def breakdown(outs):
    caught_s, reached_s, dist, perr, t_to, lock, alive = outs
    caught = caught_s.sum(1) > 0
    reached = reached_s.sum(1) > 0
    dist = np.where(alive > 0, dist, np.inf)
    dmin = dist.min(1)
    res = {"n": int(len(caught)), "caught": float(caught.mean()), "bounced_out": float((reached & ~caught).mean()),
           "missed": float((~reached).mean())}
    miss = ~reached
    res["missed_closest_mm_quartiles"] = [float(x) for x in np.percentile(dmin[miss] * 1000, [25, 50, 75])] if miss.any() else None
    res["missed_closest_mm_hist"] = {f"{lo}-{hi}": float(((dmin[miss] * 1000 >= lo) & (dmin[miss] * 1000 < hi)).mean())
                                     for lo, hi in ((60, 100), (100, 200), (200, 400), (400, 10_000))} if miss.any() else None
    # tracker impact-point error vs time-to-closest-approach (true), averaged per outcome
    out = {}
    for name, mask in (("caught", caught), ("bounced_out", reached & ~caught), ("missed", miss)):
        row = {}
        for T in (0.40, 0.30, 0.20, 0.10):
            errs = []
            for i in np.where(mask)[0]:
                ok = (alive[i] > 0) & (lock[i] > 0) & (t_to[i] > 0)
                j = np.where(ok & (np.abs(t_to[i] - T) < 0.015))[0]
                if len(j):
                    errs.append(perr[i, j[0]])
            row[f"{T:.2f}s"] = float(np.median(errs) * 1000) if errs else None
        out[name] = row
    res["tracker_impact_err_mm_median_by_time_before_arrival"] = out
    first_lock = np.array([np.argmax(l > 0) if (l > 0).any() else -1 for l in lock])
    res["never_locked"] = float((first_lock < 0).mean())
    res["lock_time_s_median"] = float(np.median(first_lock[first_lock >= 0]) * 0.01) if (first_lock >= 0).any() else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2_stereo_ft_s"); ap.add_argument("--catcher", default="e2")
    ap.add_argument("--n", type=int, default=2048); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--only", default=None, help="comma-separated condition names")
    ap.add_argument("--tracker", default="ekf6", choices=["ekf6", "spin", "magnus"])
    ap.add_argument("--spin_model", default="const", choices=["const", "magnus"])
    ap.add_argument("--fps", type=float, default=30.0, help="base camera rate (fps conditions scale with it)")
    ap.add_argument("--tag", default="", help="suffix for the output file (diagnose<tag>.json)")
    a = ap.parse_args()
    global TRACKER, SPIN_MODEL
    global FPS_DEFAULT
    TRACKER, SPIN_MODEL, FPS_DEFAULT = a.tracker, a.spin_model, a.fps
    path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
    env0 = make_env(a.catcher)
    policy = load_policy(path, env0.observation_size, env0.action_size)
    print(f"{a.run} {label} | {a.n} throws per condition", flush=True)
    # (name, description, env kwargs, fps)
    conds = [("base", "full realism: 2 cams, 30 fps, latency 50-130 ms (as trained)", {}, 30.0),
             ("cam1", "1 camera, 30 fps", dict(cams=1), 30.0),
             ("fps60", "2 cams, 60 fps", {}, 60.0),
             ("cam1_fps60", "1 camera, 60 fps", dict(cams=1), 60.0),
             ("fps120", "2 cams, 120 fps", {}, 120.0),
             ("lat50", "2 cams, 30 fps, latency fixed at 50 ms", dict(lat=0.05), 30.0),
             ("lat20", "2 cams, 30 fps, latency fixed at 20 ms", dict(lat=0.02), 30.0),
             ("fps60_lat20", "2 cams, 60 fps, latency 20 ms", dict(lat=0.02), 60.0),
             ("noise0", "2 cams, 30 fps, perfect detector (no pixel noise/dropouts/outliers)", dict(noise=False), 30.0),
             ("ideal", "difficulty 0: ideal sensing + nominal arm", dict(difficulty="0.0"), 30.0),
             ("arm_nominal", "full realism, but the arm exactly as measured (no servo/delay/speed variation)", dict(fix=("arm",)), 30.0),
             ("calib_perfect", "full realism, but camera calibration and latency known exactly", dict(fix=("calib",)), 30.0),
             ("ball_nominal", "full realism, but no spin and drag as the tracker assumes", dict(fix=("ball",)), 30.0),
             ("spin0", "full realism, but no spin/side force", dict(fix=("spin",)), 30.0),
             ("drag_nominal", "full realism, but drag as the tracker assumes", dict(fix=("drag",)), 30.0),
             ("all_but_fps", "arm + calib + ball fixed, perfect detector, latency 20 ms, 30 fps", dict(fix=("arm", "calib", "ball"), noise=False, lat=0.02), 30.0)]
    if a.only:
        keep = set(a.only.split(",")); conds = [c for c in conds if c[0] in keep]
    out_f = ROOT / "runs/rl" / a.run / f"diagnose{a.tag}.json"
    results = json.loads(out_f.read_text()) if out_f.exists() else {}
    results["_policy"] = label
    for name, desc, kw, fps in conds:
        t = time.time()
        env = make_env(a.catcher, fps=fps * FPS_DEFAULT / 30.0, **kw)
        outs = run(env, policy, a.n, a.seed, trace=(name in ("base", "ideal")))
        caught, reached = outs[0].sum(1) > 0, outs[1].sum(1) > 0
        r = {"desc": desc, "caught": float(caught.mean()), "reached": float(reached.mean())}
        if name in ("base", "ideal"):
            r["breakdown"] = breakdown(outs)
        results[name] = r
        out_f.write_text(json.dumps(results, indent=1))
        print(f"  {name:12s} caught {r['caught']*100:5.1f}%  reached {r['reached']*100:5.1f}%   {desc}   [{time.time()-t:.0f}s]", flush=True)
        if "breakdown" in r:
            print("     ", json.dumps(r["breakdown"]), flush=True)


if __name__ == "__main__":
    main()
