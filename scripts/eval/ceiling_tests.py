"""Three ceiling tests: which improvement is worth the most?

Same throws (full realism, 60 fps, Magnus spin) under:
  1. baseline        : the policy sees the camera tracker (what we have)
  2. perfect sensing : the policy sees the true ball state + true spin/drag push (oracle; sensing ceiling,
                       zero-shot, so a lower bound on what better sensing could give)
  3. "sticky cup"    : any ball whose centre comes within R_MOUTH of the cup centre counts as caught
                       (holding ceiling: perfect retention by shape + arm cushioning), for 1 and 2
  4. reach oracle    : kinematics only. Could the arm put the cup centre on the ball's true path in time?
                       IK (position + cup facing the ball within 45 deg, joint limits) at points along the true
                       path; joint time = |dq| / vmax + servo lag; the arm may start moving REACT s after release.

    JAX_PLATFORMS=cpu python scripts/eval/ceiling_tests.py --n 512     # the current best: star_spec3_s on the r3 cup
"""
import argparse, json, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
import mujoco
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX, G  # noqa: E402
from catch import star_cup as SC  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402

STEPS = 260
TAU = 0.075          # s, fitted servo lag (cam_env FIT_TAU)
COS_FACE = np.cos(np.radians(45))


def rollouts(env, policy, keys, u=None):
    def ep(key):
        st = env.reset(key, star_u=u) if u is not None else env.reset(key)
        d0 = st.pipeline_state
        init = dict(q0=d0.qpos[:7], p0=d0.qpos[env.adr:env.adr + 3], v0=d0.qvel[env.vadr:env.vadr + 3],
                    spin=st.info["c_spin"], cdrag=st.info["c_cdrag"])

        def body(c, k):
            s, alive = c
            a, _ = policy(s.obs[None], k)
            s2 = env.step(s, a[0]); d = s2.pipeline_state
            bp = d.qpos[env.adr:env.adr + 3]
            dist = jp.linalg.norm(bp - d.site_xpos[env.site])
            if u is not None:
                Xc = d.xmat[env.cup_body].T @ (bp - d.xpos[env.cup_body]); ins = SC.inside(u, Xc)
            else:
                ins = dist < 0.035
            out = (s2.metrics["caught"] * alive, jp.where(alive, dist, 9.0), ins & alive)
            return (s2, alive & (s2.done < 0.5)), out
        _, (caught, dist, ins) = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, STEPS))
        return dict(caught=caught.sum() > 0, dmin=dist.min(), inside=ins.any(), **init)
    f = jax.jit(jax.vmap(ep))
    outs = [f(k) for k in np.array_split(np.asarray(keys), max(1, len(keys) // 128))]
    return {k: np.concatenate([np.asarray(o[k]) for o in outs]) for k in outs[0]}


def ball_path(p0, v0, spin, cdrag, magnus=True, dt=0.01, T=1.6):
    p, v, out = p0.astype(float).copy(), v0.astype(float).copy(), []
    for i in range(int(T / dt)):
        a = np.asarray(G) - cdrag * np.linalg.norm(v) * v + (np.cross(spin, v) if magnus else spin)
        v = v + a * dt; p = p + v * dt
        out.append((dt * (i + 1), p.copy(), v.copy()))
        if p[2] < 0.05:
            break
    return out


class Reach:
    def __init__(self, scene):
        self.m = mujoco.MjModel.from_xml_path(str(scene)); self.d = mujoco.MjData(self.m)
        self.site = self.m.site("cup_center").id
        self.lo, self.hi = self.m.jnt_range[:7, 0], self.m.jnt_range[:7, 1]
        self.vmax = np.array(self.m.numeric("joint_max_vel").data)
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def ik(self, q, p, face):
        m, d = self.m, self.d
        for _ in range(60):
            d.qpos[:7] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            x = d.site_xpos[self.site]; z = d.site_xmat[self.site].reshape(3, 3)[:, 2]
            ep = p - x; er = 0.3 * np.cross(z, face)
            if np.linalg.norm(ep) < 0.005 and z @ face > COS_FACE:
                return q, True
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, :7], 0.3 * self.jr[:, :7]]); e = np.concatenate([ep, er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return q, False

    def feasible(self, q0, path, react):
        """Earliest point on the path the cup can be at in time (None if none)."""
        q = q0.copy()
        for t, p, v in path[::2]:
            if t < react + TAU or p[2] < 0.25:
                continue
            face = -v / np.linalg.norm(v)
            q, ok = self.ik(q, p, face)
            if ok and np.max(np.abs(q - q0) / self.vmax) + TAU + react <= t:
                return t
            if not ok:
                q = q0.copy()
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="star_spec3_s"); ap.add_argument("--catcher", default="star")
    ap.add_argument("--design", default=None, help="star design json (catcher star; default: the round-3 winner)")
    ap.add_argument("--n", type=int, default=512); ap.add_argument("--react", type=float, default=0.15)
    ap.add_argument("--n_reach", type=int, default=256)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--cams", type=int, default=2)
    ap.add_argument("--calib", type=float, default=1.0)
    ap.add_argument("--det", type=float, default=1.0)
    ap.add_argument("--hold_r", type=float, default=0.035)
    ap.add_argument("--senses", default="cam,perfect")
    ap.add_argument("--no_reach", action="store_true")
    ap.add_argument("--cam_y", type=float, default=None, help="half the stereo baseline (m); default 0.6")
    ap.add_argument("--cam_x", type=float, default=None, help="camera x (m, behind the arm); default -1.2")
    ap.add_argument("--aim_x", type=float, default=0.9, help="cameras aim at this point on the throw line")
    a = ap.parse_args()
    if a.catcher == "star" and a.design is None:
        a.design = str(ROOT / "design/star/designs/r3_best.json")
    kw = dict(n_cams=a.cams, calib=a.calib, det=a.det, hold_r=a.hold_r, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
    if a.cam_y is not None or a.cam_x is not None:   # wider/narrower stereo pair, both aimed at (aim_x, 0) on the throw line
        from catch import cam_env as CE
        cx = CE.CAM_POS[0] if a.cam_x is None else a.cam_x
        cy = abs(CE.CAM_POS[1]) if a.cam_y is None else a.cam_y
        kw.update(cam_pos=(cx, -cy, CE.CAM_POS[2]), cam_az=float(np.arctan2(cy, a.aim_x - cx)))
        print(f"cameras at x {cx} y +-{cy} (baseline {2*cy:.2f} m), az {np.degrees(kw['cam_az']):.1f} deg", flush=True)
    u = jp.asarray(json.loads(Path(a.design).read_text())["u"], jp.float32) if a.design else None
    keys = jax.random.split(jax.random.PRNGKey(2024), a.n)
    path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
    res = {}
    for sense in a.senses.split(","):
        t = time.time()
        env = CatchCamMJX(a.catcher, difficulty="full", sense=sense, **kw)
        pol = load_policy(path, env.observation_size, env.action_size)
        r = rollouts(env, pol, keys, u)
        res[sense] = r
        print(f"[{sense:7s}] catch {r['caught'].mean()*100:5.1f}% | sticky cup: within 6 cm {np.mean(r['dmin'] < 0.06)*100:5.1f}%"
              f"  within 8 cm {np.mean(r['dmin'] < 0.08)*100:5.1f}%  ever inside {r['inside'].mean()*100:5.1f}%"
              f"  | miss >15 cm {np.mean(r['dmin'] > 0.15)*100:4.1f}%   [{time.time()-t:.0f}s]", flush=True)
    if a.no_reach:
        print(json.dumps({k: dict(catch=float(v["caught"].mean()), sticky6=float(np.mean(v["dmin"] < 0.06)),
                              sticky8=float(np.mean(v["dmin"] < 0.08))) for k, v in res.items()}))
        return
    r = res["cam"]
    scene = ROOT / "models" / f"scene_{a.catcher}.xml"
    if a.design:
        sys.path.insert(0, str(ROOT / "design" / "star")); import star_build
        scene, _ = star_build.write_model(np.asarray(u), "ceiling_tmp")
    R = Reach(scene); t = time.time()
    n = min(a.n_reach, a.n)
    feas = {}
    for react in (0.0, a.react):
        ok = [R.feasible(r["q0"][i], ball_path(r["p0"][i], r["v0"][i], r["spin"][i], float(r["cdrag"][i])), react)
              is not None for i in range(n)]
        feas[react] = np.array(ok)
        print(f"[reach  ] arm can reach the ball path in time (start {react:.2f} s after release): {np.mean(ok)*100:5.1f}%"
              f"  (n={n})  [{time.time()-t:.0f}s]", flush=True)
    rc, rp = res["cam"], res["perfect"]
    fr = feas[a.react]
    summ = dict(run=label, catcher=a.catcher, design=a.design, n=a.n,
                baseline=float(rc["caught"].mean()), perfect_sensing=float(rp["caught"].mean()),
                sticky6_cam=float(np.mean(rc["dmin"] < 0.06)), sticky6_perfect=float(np.mean(rp["dmin"] < 0.06)),
                sticky8_cam=float(np.mean(rc["dmin"] < 0.08)), sticky8_perfect=float(np.mean(rp["dmin"] < 0.08)),
                reach=float(fr.mean()), reach_release=float(feas[0.0].mean()),
                caught_but_unreachable=float(np.mean(rc["caught"][:n] & ~fr)),
                missed_reachable=float(np.mean(~rc["caught"][:n] & fr)))
    print(json.dumps(summ, indent=1))
    out = ROOT / "runs" / "ceiling"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag or a.catcher}.json").write_text(json.dumps(summ, indent=1))
    if a.design:
        for f in (ROOT / "models/nero_catcher_ceiling_tmp.xml", ROOT / "models/scene_ceiling_tmp.xml"):
            f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
