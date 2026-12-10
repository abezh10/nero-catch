"""Can the arm 'give' at all? At the pose where the ball enters the cup, the fastest cup speed along the ball's
arrival direction within the joint speed limits (Jacobian, position only; cup orientation free, and with the
cup orientation held fixed). Uses the final policy's own catch poses.
"""
import json, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np, mujoco
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch.cam_env import CatchCamMJX  # noqa: E402
from catch import star_cup as SC  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
import star_build  # noqa: E402

u = jp.asarray(json.loads((ROOT / "design/star/designs/r3_best.json").read_text())["u"], jp.float32)
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
path, label = newest_params(ROOT / "runs/rl/star_spec3_s", "best")
pol = load_policy(path, env.observation_size, env.action_size)


def ep(key):
    st = env.reset(key, star_u=u)

    def body(s, k):
        a, _ = pol(s.obs[None], k); s2 = env.step(s, a[0]); d = s2.pipeline_state
        bp, bv = d.qpos[env.adr:env.adr + 3], d.qvel[env.vadr:env.vadr + 3]
        Xc = d.xmat[env.cup_body].T @ (bp - d.xpos[env.cup_body])
        return s2, (SC.inside(u, Xc), d.qpos[:7], bv)
    _, o = jax.lax.scan(body, st, jax.random.split(key, 260))
    return o
ins, q, bv = [np.asarray(x) for x in jax.jit(jax.vmap(ep))(jax.random.split(jax.random.PRNGKey(5), 96))]
scene, _ = star_build.write_model(np.asarray(u), "givefeas_tmp")
m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
for f in (ROOT / "models/nero_catcher_givefeas_tmp.xml", scene):
    f.unlink(missing_ok=True)
site = m.site("cup_center").id; vmax = np.array(m.numeric("joint_max_vel").data)
jpos, jrot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
from scipy.optimize import linprog


def vmax_dir(J, dvec):
    """Exact fastest cup speed along dvec within joint speed limits: max s, J qd = s d, |qd_i| <= vmax_i (LP)."""
    n = J.shape[1]
    c = np.zeros(n + 1); c[-1] = -1.0
    A_eq = np.hstack([J, -dvec.reshape(-1, 1)]); b_eq = np.zeros(J.shape[0])
    bounds = [(-v, v) for v in vmax] + [(0, None)]
    r = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    return r.x[-1] if r.success else 0.0


res = {k: [] for k in ("along ball path", "straight down", "sideways", "along path, cup kept facing")}
vb = []
for i in range(len(q)):
    if not ins[i].any():
        continue
    j = int(np.argmax(ins[i])); v = bv[i, max(j - 1, 0)]; vb.append(np.linalg.norm(v)); dvec = v / np.linalg.norm(v)
    d.qpos[:7] = q[i, max(j - 1, 0)]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    mujoco.mj_jacSite(m, d, jpos, jrot, site)
    Jp, Jr = jpos[:, :7], jrot[:, :7]
    side = np.cross(dvec, [0, 0, 1.0]); side /= np.linalg.norm(side)
    res["along ball path"].append(vmax_dir(Jp, dvec))
    res["straight down"].append(vmax_dir(Jp, np.array([0, 0, -1.0])))
    res["sideways"].append(max(vmax_dir(Jp, side), vmax_dir(Jp, -side)))
    res["along path, cup kept facing"].append(vmax_dir(np.vstack([Jp, Jr]), np.concatenate([dvec, np.zeros(3)]) ) if False else
        vmax_dir(np.vstack([Jp, Jr]), np.concatenate([dvec, np.zeros(3)])))
vb = np.median(vb)
print(f"{label}: {len(res['straight down'])} catch poses, ball arrives at {vb:.1f} m/s; exact max cup speed within joint limits:")
for k, v in res.items():
    v = np.array(v); s = np.median(v)
    print(f"  {k:28s}: median {s:.2f} m/s (p90 {np.percentile(v, 90):.2f})")
s = np.median(res["along ball path"]); down = np.median(res["straight down"])
print(f"  -> best case impact-energy cut moving along the path: {(1 - (1 - s / vb) ** 2) * 100:.0f}%")
