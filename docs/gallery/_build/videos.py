"""Gallery videos (MuJoCo offscreen via EGL with software llvmpipe, JAX on CPU).
    python docs/gallery/_build/videos.py contact      # v3 roof: soft vs realistic ball contact, side by side, slow motion
    python docs/gallery/_build/videos.py reel         # 2026-11 webcam policy on v2t, realistic contact: highlight reel
    python docs/gallery/_build/videos.py star_gif     # round-3 star cup + star_spec3_s: one catch, real time + slow motion (GIF)
    python docs/gallery/_build/videos.py star_reel    # same system: first throws of a fixed seed, caught or not (mp4 + poster)
"""
import json
import os
import subprocess
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["GALLIUM_DRIVER"] = "llvmpipe"; os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"  # d3d12 (Intel iGPU) crashed Windows on the old laptop
import sys
from pathlib import Path

import imageio.v2 as iio2
import imageio.v3 as iio
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
OUT = ROOT / "docs" / "gallery" / "media"
W, H, BAR = 640, 480, 56
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 20); FONT_S = ImageFont.truetype("DejaVuSans.ttf", 16)
except OSError:
    FONT = FONT_S = ImageFont.load_default()


def caption(img, title, sub=None, color=(11, 11, 11)):
    canvas = Image.new("RGB", (img.width, img.height + BAR), (252, 252, 251))
    canvas.paste(img, (0, BAR))
    d = ImageDraw.Draw(canvas)
    d.text((12, 6), title, fill=color, font=FONT)
    if sub:
        d.text((12, 31), sub, fill=(82, 81, 78), font=FONT_S)
    return canvas


def contact_video():
    from catch.throws import ThrowConfig, drag_accel, fly, sample_throw
    from catcher_test import catcher_pose, ik6_restarts
    base = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_v3.xml"))
    models = {}
    for k, sr in (("soft", (-20000.0, -28.0)), ("stiff", (-150000.0, -71.0))):
        m = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_v3.xml"))
        m.geom_solref[m.geom("ball").id] = sr
        for i in range(m.ngeom):                       # see-through catcher so the ball is visible inside
            if m.geom_dataid[i] >= 0 and m.mesh(m.geom_dataid[i]).name == "cup" and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                m.geom_rgba[i] = [0.92, 0.41, 0.20, 0.45]
        models[k] = m
    rng = np.random.default_rng(3)
    d0 = mujoco.MjData(base)

    def run(m, th, q, t_before=0.25, t_after=0.6):
        d = mujoco.MjData(m); adr = m.joint("ball").qposadr[0]; vadr = m.joint("ball").dofadr[0]; bid = m.body("ball").id
        d.qpos[:7] = q; d.ctrl[:7] = q
        m.geom_size[m.geom("ball").id][0] = th["radius"]
        traj, v = fly(th["p0"], th["v0"], th["T"] - t_before, th["cd"], th["radius"], th["mass"], m.opt.timestep)
        d.qpos[adr:adr + 3] = traj[-1]; d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]; d.qvel[vadr:vadr + 3] = v
        mujoco.mj_forward(m, d)
        rec = []
        for _ in range(int((t_before + t_after) / m.opt.timestep)):
            d.xfrc_applied[bid, :3] = th["mass"] * drag_accel(d.qvel[vadr:vadr + 3], th["cd"], th["radius"], th["mass"])
            mujoco.mj_step(m, d); rec.append(d.qpos.copy())
        inside = np.linalg.norm(d.qpos[adr:adr + 3] - d.site("cup_center").xpos) < 0.03
        return np.array(rec), bool(inside)

    picked = None
    for _ in range(80):
        th = sample_throw(rng, ThrowConfig())
        p, R = catcher_pose(th, 20, 0.0)
        q, ep, er = ik6_restarts(base, d0, p, R, rng)
        if ep > 0.005 or er > 5:
            continue
        rs, ins_s = run(models["soft"], th, q)
        rt, ins_t = run(models["stiff"], th, q)
        if ins_s and not ins_t:
            picked = (th, q, rs, rt); break
    if picked is None:
        print("no throw found where soft catches and stiff doesn't"); return
    th, q, rs, rt = picked
    adr = base.joint("ball").qposadr[0]
    dd = mujoco.MjData(base); dd.qpos[:] = rs[0]; mujoco.mj_forward(base, dd)
    target = dd.site("cup_center").xpos.copy() + np.array([0, 0, 0.06])
    vh = th["v_arrive"][:2] / np.linalg.norm(th["v_arrive"][:2])
    az = np.degrees(np.arctan2(vh[1], vh[0])) + 90           # look across the ball's path
    frames = []
    vis = models["soft"]; rend = mujoco.Renderer(vis, H, W); dv = mujoco.MjData(vis)   # one GL context only
    for i in range(0, len(rs), 2):                           # 4 ms per frame at 30 fps = ~8x slow motion
        panels = []
        for k, rec, title, sub in (("soft", rs, "Old sim: soft ball contact", "ball sinks ~40 mm, passes through the roof"),
                                   ("stiff", rt, "Fixed sim: realistic contact", "ball squashes ~11 mm and bounces off")):
            dv.qpos[:] = rec[i]; mujoco.mj_forward(vis, dv)
            cam = mujoco.MjvCamera(); cam.lookat[:] = target; cam.distance = 0.75; cam.azimuth = az; cam.elevation = -12
            rend.update_scene(dv, camera=cam)
            panels.append(caption(Image.fromarray(rend.render()), title, sub))
        row = Image.new("RGB", (2 * W + 16, H + BAR + 8), (252, 252, 251))
        row.paste(panels[0], (0, 0)); row.paste(panels[1], (W + 16, 0))
        ImageDraw.Draw(row).text((2 * W - 170, 31), f"t = {i * 2:4d} ms  (8x slow)", fill=(82, 81, 78), font=FONT_S)
        frames.append(np.asarray(row))
    iio.imwrite(OUT / "contact_bug_v3_roof.mp4", np.stack(frames), fps=30, codec="libx264", quality=8)
    Image.fromarray(frames[len(frames) // 2]).save(OUT / "contact_bug_v3_roof.jpg", quality=90)
    print("wrote contact_bug_v3_roof.mp4", len(frames), "frames")


def policy_reel(n_catches=5, max_tries=60, seed=11):
    import jax
    from mujoco import mjx
    from catch.cam_env import CatchCamMJX
    from watch_policy import load_policy
    from watch_throws import draw_extras, side_camera
    env = CatchCamMJX("v2t", difficulty="full", n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff")
    pol = load_policy(ROOT / "runs/rl/v2t_stereo_v2b/params_best.pkl", 70, 7)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    m = env.mj_model; md = mujoco.MjData(m)
    key = jax.random.PRNGKey(seed)
    caught_eps, tries = [], 0
    while len(caught_eps) < n_catches and tries < max_tries:
        key, kr = jax.random.split(key); st = reset(kr); tries += 1
        recs, caught = [np.asarray(st.pipeline_state.qpos)], False
        for t in range(260):
            key, ka = jax.random.split(key)
            a, _ = pol(st.obs, ka); st = step(st, a)
            recs.append(np.asarray(st.pipeline_state.qpos)); caught |= bool(st.metrics["caught"] > 0)
            if bool(st.done):
                break
        print(f"throw {tries}: {'CAUGHT' if caught else 'missed'}", flush=True)
        if caught:
            caught_eps.append(np.array(recs))
    r_wide = r_close = mujoco.Renderer(m, H, W, max_geom=3000)   # one GL context; render the two views in turn
    frames = []
    adr = env.adr

    class Toss:
        pass
    for e, rec in enumerate(caught_eps):
        toss = Toss(); toss.th = {"p0": rec[0, adr:adr + 3]}; toss.trail = []
        # impact = first step where the ball is within 6 cm of the catcher's rest point
        imp = len(rec) - 1
        for i, qp in enumerate(rec):
            md.qpos[:] = qp; mujoco.mj_kinematics(m, md)
            if np.linalg.norm(qp[adr:adr + 3] - md.site_xpos[env.site]) < 0.06:
                imp = i; break
        md.qpos[:] = rec[imp]; mujoco.mj_kinematics(m, md); focus = md.site_xpos[env.site].copy()
        plan = [(i, "real time") for i in range(0, min(len(rec), imp + 60), 2)] + \
               [(i, "replay, 4x slow") for i in range(max(0, imp - 25), min(len(rec), imp + 40))]
        for i, mode in plan:
            md.qpos[:] = rec[i]; mujoco.mj_forward(m, md)
            toss.trail = [q[adr:adr + 3] for q in rec[:i + 1:2]]
            r_wide.update_scene(md, camera=side_camera()); draw_extras(r_wide.scene, toss); img_w = r_wide.render().copy()
            cam = mujoco.MjvCamera(); cam.lookat[:] = focus; cam.distance = 1.1; cam.azimuth = 135; cam.elevation = -18
            r_close.update_scene(md, camera=cam); draw_extras(r_close.scene, toss); img_c = r_close.render().copy()
            row = Image.new("RGB", (2 * W + 16, H + BAR + 8), (252, 252, 251))
            row.paste(Image.fromarray(img_w), (0, BAR)); row.paste(Image.fromarray(img_c), (W + 16, BAR))
            dr = ImageDraw.Draw(row)
            dr.text((12, 6), f"Webcam policy (2 webcams + tracker), realistic ball contact - catch {e + 1} of {len(caught_eps)}",
                    fill=(11, 11, 11), font=FONT)
            dr.text((12, 31), f"highlights: {len(caught_eps)} catches picked from {tries} throws  |  {mode}", fill=(82, 81, 78), font=FONT_S)
            frames.append(np.asarray(row))
    iio.imwrite(OUT / "webcam_policy_reel.mp4", np.stack(frames), fps=50, codec="libx264", quality=8)
    print(f"wrote webcam_policy_reel.mp4: {len(caught_eps)} catches from {tries} throws, {len(frames)} frames")


STAR_RUN, STAR_DESIGN = "star_spec3_s", "design/star/designs/r3_best.json"   # current best system (README)
STAR_RATE = "86.3% of 2048 test throws"                                          # runs/eval/final_headtohead.out


def star_episodes(n, seed, only_caught=False):
    """Roll out the best policy on the r3 cup (same env settings as scripts/eval/ceiling_tests.py).
    Returns (render model, ball qpos address, episodes); an episode is (qpos per 10 ms step, caught, impact step), for
    the first n throws of the seed, or the first n catches with only_caught."""
    import jax
    import jax.numpy as jp
    from catch.cam_env import CatchCamMJX
    from star_reel import STEPS, render_model
    from watch_policy import load_policy
    env = CatchCamMJX("star", difficulty="full", n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff",
                      tracker="magnus", spin_model="magnus", fps=60.0)
    pol = load_policy(ROOT / "runs/rl" / STAR_RUN / "params_best.pkl", env.observation_size, env.action_size)
    u = jp.asarray(json.loads((ROOT / STAR_DESIGN).read_text())["u"], jp.float32)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    key, eps, tries = jax.random.PRNGKey(seed), [], 0
    while len(eps) < n:
        key, kr = jax.random.split(key); tries += 1
        st = reset(kr, star_u=u); qs, caught, impact, dist = [np.asarray(st.pipeline_state.qpos)], False, None, [9.0]
        for t in range(STEPS):
            key, ka = jax.random.split(key)
            act, _ = pol(st.obs[None], ka); st = step(st, act[0]); ps = st.pipeline_state
            qs.append(np.asarray(ps.qpos)); caught |= bool(st.metrics["caught"] > 0)
            dist.append(float(jp.linalg.norm(ps.qpos[env.adr:env.adr + 3] - ps.site_xpos[env.site])))
            if impact is None and dist[-1] < 0.08:
                impact = t + 1
            if bool(st.done > 0.5) or (caught and t > (impact or 0) + 60):
                break
        print(f"star throw {tries}: {'CAUGHT' if caught else 'missed'}", flush=True)
        if caught or not only_caught:                 # a ball that never reaches the cup: slow motion at its closest pass
            eps.append((np.array(qs), caught, impact if impact is not None else int(np.argmin(dist))))
    m, _ = render_model(np.asarray(u), "gallery_r3")
    cup = m.body("cup").id
    for i in range(m.ngeom):                                    # see-through cup so the ball shows once it is inside
        if m.geom_bodyid[i] == cup and m.geom(i).name.startswith("cup_col"):
            m.geom_rgba[i, 3] = 0.35
    return m, env.adr, eps


def star_view(r, m, d, q_trail, cam, adr, trail=True):
    """One rendered view of the last state in q_trail, with the thrower and (optionally) the ball's trail."""
    from watch_throws import draw_extras
    d.qpos[:] = q_trail[-1]; mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]          # cup drawn as its collision tiles
    r.update_scene(d, camera=cam, scene_option=opt)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    view = type("View", (), {"th": {"p0": q_trail[0][adr:adr + 3]},
                             "trail": [q[adr:adr + 3] for q in q_trail[::3]] if trail else []})()
    draw_extras(r.scene, view)
    return Image.fromarray(r.render())


def star_cams(m, d, q_impact, aspect):
    """Wide side view of the whole throw (thrower right, arm left) and a close-up on the cup at impact, from the side
    so the ball (arriving steeply from above) comes into view before it drops in."""
    d.qpos[:] = q_impact; mujoco.mj_forward(m, d); cup = d.site("cup_center").xpos.copy()
    wide = mujoco.MjvCamera(); wide.lookat[:] = [2.3, 0, 1.05]; wide.distance = 6.6 / aspect   # x from about -0.4 to 5 m
    wide.azimuth = 90; wide.elevation = -5
    close = mujoco.MjvCamera(); close.lookat[:] = cup + [0, 0, 0.18]; close.distance = 1.1; close.azimuth = 100
    close.elevation = -20
    return wide, close


def write_gif(frames, path, fps):
    """GIF through ffmpeg (bundled with imageio-ffmpeg): one palette for the clip, only changed pixels redrawn."""
    h, w = frames[0].shape[:2]
    vf = ("split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vf", vf, "-loop", "0", str(path)],
                   input=np.stack(frames).tobytes(), check=True)


def star_gif(seed=5, w=640, h=400, fps=25):
    """media/star_r3_catch.gif for the README (GitHub shows GIFs inline, not mp4): the first catch of the seed,
    real time in the wide view, then the impact replayed at 1/4 speed in the close-up."""
    m, adr, eps = star_episodes(1, seed, only_caught=True)
    qs, _, imp = eps[0]
    d = mujoco.MjData(m); r = mujoco.Renderer(m, h, w, max_geom=4000); wide, close = star_cams(m, d, qs[imp], w / h)
    plan = [(i, wide, "real time") for i in range(0, min(len(qs), imp + 40), 100 // fps)] + \
           [(i, close, "replay at 1/4 speed") for i in range(max(0, imp - 15), min(len(qs), imp + 35))]
    frames = [np.asarray(caption(star_view(r, m, d, qs[:i + 1], cam, adr, cam is wide),
                                 "Simulated catch: round-3 star cup + webcam policy",
                                 f"{mode}  |  catches {STAR_RATE}")) for i, cam, mode in plan]
    frames += [frames[-1]] * fps                                              # 1 s pause before the loop restarts
    r.close()
    write_gif(frames, OUT / "star_r3_catch.gif", fps)
    print(f"wrote star_r3_catch.gif: {len(frames)} frames, {(OUT / 'star_r3_catch.gif').stat().st_size / 1e6:.2f} MB")


def star_reel_video(n=6, seed=5, w=560, h=416):
    """media/star_r3_reel.mp4 + .jpg poster: the first n throws of a fixed seed, caught or not (an honest sample),
    each in real time and then the impact at 1/4 speed. Left: wide view; right: close-up on the cup."""
    m, adr, eps = star_episodes(n, seed)
    d = mujoco.MjData(m); r = mujoco.Renderer(m, h, w, max_geom=4000)
    out = OUT / "star_r3_reel.mp4"; poster = None
    with iio2.get_writer(out, fps=50, codec="libx264", quality=6, macro_block_size=16) as writer:
        for k, (qs, caught, imp) in enumerate(eps):
            wide, close = star_cams(m, d, qs[imp], w / h)
            plan = [(i, "real time", 1) for i in range(0, len(qs), 2)] + \
                   [(i, "replay at 1/4 speed", 2) for i in range(max(0, imp - 15), min(len(qs), imp + 45))]
            for i, mode, repeat in plan:
                row = Image.new("RGB", (2 * w + 16, h + BAR + 8), (252, 252, 251))
                row.paste(star_view(r, m, d, qs[:i + 1], wide, adr), (0, BAR))
                row.paste(star_view(r, m, d, qs[:i + 1], close, adr, trail=False), (w + 16, BAR))
                dr = ImageDraw.Draw(row)
                dr.text((12, 6), f"Round-3 star cup + webcam policy (simulated): throw {k + 1} of {n}, "
                        f"{'caught' if caught else 'missed'}", fill=(11, 11, 11), font=FONT)
                dr.text((12, 31), f"the first {n} throws of a fixed seed, not picked  |  this policy catches {STAR_RATE}"
                        f"  |  {mode}", fill=(82, 81, 78), font=FONT_S)
                frame = np.asarray(row)
                for _ in range(repeat):
                    writer.append_data(frame)
                if poster is None and caught and mode != "real time" and i == imp + 5:
                    poster = frame
            for _ in range(25):                                               # half a second between throws
                writer.append_data(frame)
    r.close()
    Image.fromarray(poster if poster is not None else frame).save(OUT / "star_r3_reel.jpg", quality=88)
    print(f"wrote star_r3_reel.mp4 ({out.stat().st_size / 1e6:.2f} MB): "
          f"{sum(c for _, c, _ in eps)} of {n} caught")


if __name__ == "__main__":
    what = sys.argv[1:] or ["contact", "reel", "star_gif", "star_reel"]
    if "contact" in what:
        contact_video()
    if "reel" in what:
        policy_reel()
    if "star_gif" in what:
        star_gif()
    if "star_reel" in what:
        star_reel_video()
