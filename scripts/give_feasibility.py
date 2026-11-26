"""Can the arm 'give' at all? At the pose where the ball enters the cup, the fastest cup speed along the ball's
arrival direction within the joint speed limits (Jacobian, position only; cup orientation free, and with the
cup orientation held fixed). Uses the final policy's own catch poses.
"""
import json, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np, mujoco
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "design_opt")]
from catch.cam_env import CatchCamMJX  # noqa: E402
from catch import star_cup as SC  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
import star_build  # noqa: E402

u = jp.asarray(json.loads((ROOT / "runs/star_search/r3_best.json").read_text())["u"], jp.float32)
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
free, fixed = [], []
for i in range(len(q)):
    if not ins[i].any():
        continue
    j = int(np.argmax(ins[i])); dvec = bv[i, max(j - 1, 0)]; dvec = dvec / np.linalg.norm(dvec)
    d.qpos[:7] = q[i, max(j - 1, 0)]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    mujoco.mj_jacSite(m, d, jpos, jrot, site)
    Jp, Jr = jpos[:, :7], jrot[:, :7]
    # orientation free: min-norm joint velocity for unit cup speed along d
    qd1 = np.linalg.pinv(Jp) @ dvec
    free.append(1.0 / np.max(np.abs(qd1) / vmax))
    # orientation held: [Jp; Jr] qd = [d; 0]
    qd2 = np.linalg.pinv(np.vstack([Jp, Jr])) @ np.concatenate([dvec, np.zeros(3)])
    fixed.append(1.0 / np.max(np.abs(qd2) / vmax))
free, fixed = np.array(free), np.array(fixed)
print(f"{label}: {len(free)} catch poses")
print(f"  max cup speed along the ball's arrival direction, from rest, within joint speed limits:")
print(f"    cup orientation free : median {np.median(free):.2f} m/s  (p10 {np.percentile(free, 10):.2f}, p90 {np.percentile(free, 90):.2f})")
print(f"    cup orientation held : median {np.median(fixed):.2f} m/s  (p10 {np.percentile(fixed, 10):.2f}, p90 {np.percentile(fixed, 90):.2f})")
print("  (upper bound: ignores the ~70 ms servo lag and acceleration limits, and the arm must also be on target)")
