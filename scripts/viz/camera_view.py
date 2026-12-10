"""What the two webcams see during a catch (simulated, CPU / llvmpipe).

Each camera is rendered from its TRUE pose and lens for this throw (portrait 1080x1920 sensor shown upright, here
at half resolution). Overlays per camera frame (60 fps): green ring = detector output (with its noise; none when
the frame is dropped), red dot = where the tracker believes the ball is (its estimate projected into the image).

    python scripts/viz/camera_view.py --run star_spec3_s --design design/star/designs/r3_best.json --out runs/cam_view
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
import argparse, json, re, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np, mujoco
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch import cam_env as CE  # noqa: E402
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
import star_build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="star_spec3_s"); ap.add_argument("--design", default="design/star/designs/r3_best.json")
ap.add_argument("--seed", type=int, default=3); ap.add_argument("--n", type=int, default=3); ap.add_argument("--out", default="runs/cam_view")
ap.add_argument("--scale", type=float, default=0.5)
a = ap.parse_args()
out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
u = np.asarray(json.loads((ROOT / a.design).read_text())["u"], np.float32)
kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
env = CatchCamMJX("star", difficulty="full", **kw)
path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
pol = load_policy(path, env.observation_size, env.action_size)
reset, step = jax.jit(env.reset), jax.jit(env.step)

# scene with two placeholder cameras (moved to each throw's true camera pose below)
scene, _ = star_build.write_model(u, "camview_tmp")
txt = scene.read_text()
cams = '<camera name="w0" pos="0 0 1" fovy="45"/><camera name="w1" pos="0 0 1" fovy="45"/>'
txt = re.sub(r"(<worldbody>)", r"\1" + cams, txt, count=1)
scene.write_text(txt)
m = mujoco.MjModel.from_xml_path(str(scene)); m.vis.global_.offheight = 2000; m.vis.global_.offwidth = 2000
for f in (ROOT / "models/nero_catcher_camview_tmp.xml", scene):
    f.unlink(missing_ok=True)
cup = m.body("cup").id
for i in range(m.ngeom):
    if m.geom_bodyid[i] == cup and m.geom(i).name.startswith("cup_col"):
        m.geom_group[i] = 2; m.geom_rgba[i] = [0.95, 0.55, 0.15, 1.0]
d = mujoco.MjData(m)
Wd, Hd = int(1080 * a.scale), int(1920 * a.scale)          # displayed portrait image
r = mujoco.Renderer(m, Hd, Wd, max_geom=4000)
opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
import cv2, imageio.v3 as iio


def set_cam(ci, pos, R, f):
    """R: camera-to-world, OpenCV axes (x = sensor u, y = sensor v, z forward). Sensor is 1920 (u) x 1080 (v),
    mounted on its side; display it upright: display-right = -y_cv... chosen so world up is up."""
    xc, yc, zc = R[:, 0], R[:, 1], R[:, 2]
    # display axes: pick the sensor axis closest to world-up as display-up
    up = xc if abs(xc[2]) > abs(yc[2]) else yc
    up = up if up[2] > 0 else -up
    right = np.cross(zc, up); right /= np.linalg.norm(right)     # right x up = -forward (MuJoCo looks along -z)
    up = np.cross(right, zc)
    m.cam_pos[ci] = pos
    mat = np.stack([right, up, -zc], 1)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, mat.ravel()); m.cam_quat[ci] = q
    m.cam_fovy[ci] = np.degrees(2 * np.arctan((CE.W_PX / 2) / f))   # sensor's long side (1920 px) is vertical
    return right, up


def to_disp(p, pos, R, f, right, up):
    pc = R.T @ (p - pos)
    if pc[2] < 0.05:
        return None
    # project with the true lens, then map sensor (u, v) to the upright display
    uu, vv = CE.W_PX / 2 + f * pc[0] / pc[2], CE.H_PX / 2 + f * pc[1] / pc[2]
    w = p - pos
    zc = R[:, 2]; depth = w @ zc
    x = (w @ right) / depth * f; y = -(w @ up) / depth * f            # display px from centre (full res)
    return np.array([Wd / 2 + x * a.scale, Hd / 2 + y * a.scale])


key = jax.random.PRNGKey(a.seed); frames, stills = [], []
for k in range(a.n):
    key, kr = jax.random.split(key)
    st = reset(kr, star_u=jp.asarray(u)); inf = st.info
    cpos = np.asarray(inf["c_cpos"]); cR = np.asarray(inf["c_cR"]); cf = np.asarray(inf["c_cf"])
    rup = [set_cam(i, cpos[i], cR[i], float(cf[i])) for i in range(2)]
    caught, seq = False, []
    for t in range(200):
        key, ka = jax.random.split(key)
        act, _ = pol(st.obs[None], ka); prev_n = np.asarray(st.info["c_last_n"])
        st = step(st, act[0]); ps = st.pipeline_state
        caught |= bool(st.metrics["caught"] > 0)
        newf = np.asarray(st.info["c_last_n"]) > prev_n
        seq.append((np.asarray(ps.qpos), np.asarray(st.info["c_x"][:3]), newf, float(st.info["c_tx"])))
        if bool(st.done > 0.5) or (caught and t > 140):
            break
    verdict = "CAUGHT" if caught else "missed"; print(f"throw {k+1}: {verdict}", flush=True)
    trail = [[], []]
    for t, (qpos, xhat, newf, _) in enumerate(seq):
        d.qpos[:] = qpos; mujoco.mj_forward(m, d)
        bp = qpos[env.adr:env.adr + 3]
        panels = []
        for i in range(2):
            r.update_scene(d, camera=f"w{i}", scene_option=opt)
            img = r.render().copy()
            right, up = rup[i]
            pb = to_disp(bp, cpos[i], cR[i], float(cf[i]), right, up)
            if pb is not None and newf[i]:
                trail[i].append(pb)
            for q in trail[i][-40:]:
                cv2.circle(img, tuple(int(v) for v in q), 1, (255, 255, 0), -1)
            ph = to_disp(xhat, cpos[i], cR[i], float(cf[i]), right, up)
            if ph is not None and t > 15:
                cv2.circle(img, tuple(int(v) for v in ph), 4, (255, 40, 40), -1)
            if pb is not None:
                dist = np.linalg.norm(bp - cpos[i]); rad = float(cf[i]) * CE.BALL_R / dist
                cv2.putText(img, f"ball {2*rad:.0f} px wide, {dist:.1f} m", (8, Hd - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(img, f"camera {'right' if i == 0 else 'left'}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            panels.append(img)
        frame = np.concatenate(panels, 1)
        bar = np.full((40, frame.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, f"throw {k+1}: {verdict}   t={t*env.ctrl_dt:.2f}s   yellow = ball seen  red = tracker estimate", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 120) if caught else (255, 140, 120), 1)
        frame = np.concatenate([bar, frame], 0)
        frames.append(frame)
        if k == 0 and t in (12, 40, 75):
            stills.append(frame)
    frames += [frames[-1]] * 25
iio.imwrite(out / "camera_view.mp4", np.stack(frames), fps=25)          # 0.4x real time (100 Hz sim steps at 25 fps)
iio.imwrite(out / "camera_view.png", np.concatenate(stills, 1) if stills else frames[0])
print(f"wrote {out}/camera_view.mp4 and camera_view.png ({label})")
