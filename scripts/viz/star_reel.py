"""Video of the arm catching with star-cup designs (CPU, llvmpipe).

Shows the FIRST n throws for each design in order, caught or not (an honest sample, not a highlight reel),
each in real time and then the moment of impact in 4x slow motion. Left = wide side view, right = close-up
that follows the cup. The cup is drawn as its collision tiles (exactly what the simulator uses).

    python scripts/viz/star_reel.py --run star_sc1_s --designs a.json b.json --names A B --n 4 --video out.mp4
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
import argparse, json, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
import mujoco
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch.cam_env import CatchCamMJX  # noqa: E402
from catch import star_cup as SC  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
from watch_throws import draw_extras  # noqa: E402
import star_build  # noqa: E402

W, H, BAR, STEPS = 640, 480, 48, 260


def render_model(u, tag):
    scene, info = star_build.write_model(u, f"reel_{tag}")
    m = mujoco.MjModel.from_xml_path(str(scene))
    for f in (ROOT / f"models/nero_catcher_reel_{tag}.xml", scene):
        f.unlink(missing_ok=True)
    cup = m.body("cup").id
    for i in range(m.ngeom):
        if m.geom_bodyid[i] == cup and m.geom(i).name.startswith("cup_col"):
            m.geom_group[i] = 2; m.geom_rgba[i] = [0.95, 0.55, 0.15, 1.0]
    return m, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="star_sc1_s"); ap.add_argument("--params", default="best")
    ap.add_argument("--designs", nargs="+", required=True); ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--video", required=True)
    a = ap.parse_args()
    names = a.names or [Path(p).stem for p in a.designs]
    kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0)
    env = CatchCamMJX("star", difficulty="full", **kw)
    path, label = newest_params(ROOT / "runs/rl" / a.run, a.params)
    policy = load_policy(path, env.observation_size, env.action_size)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    import cv2, imageio.v3 as iio
    frames = []
    for dname, dpath in zip(names, a.designs):
        meta = json.loads(Path(dpath).read_text()); u = np.asarray(meta["u"], np.float32)
        m, info = render_model(u, dname); d = mujoco.MjData(m)
        r = mujoco.Renderer(m, H, W, max_geom=4000)
        opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        wide = mujoco.MjvCamera(); wide.lookat[:] = [2.0, 0, 0.8]; wide.distance = 5.2; wide.azimuth = 90; wide.elevation = -6
        close = mujoco.MjvCamera(); close.distance = 0.75; close.azimuth = 135; close.elevation = -30
        rate = meta.get("catch"); head = f"{dname}: {info['mass_g']:.0f} g" + (f", held-out catch {rate*100:.1f}%" if rate else "")
        key = jax.random.PRNGKey(a.seed)
        for k in range(a.n):
            key, kr = jax.random.split(key)
            st = reset(kr, star_u=jp.asarray(u)); qs, caught, impact = [np.asarray(st.pipeline_state.qpos)], False, None
            for t in range(STEPS):
                key, ka = jax.random.split(key)
                act, _ = policy(st.obs[None], ka); st = step(st, act[0]); ps = st.pipeline_state
                qs.append(np.asarray(ps.qpos)); caught |= bool(st.metrics["caught"] > 0)
                if impact is None and float(jp.linalg.norm(ps.qpos[env.adr:env.adr + 3] - ps.site_xpos[env.site])) < 0.08:
                    impact = t
                if bool(st.done > 0.5) or (caught and t > (impact or 0) + 60):
                    break
            qs = np.array(qs); p0 = qs[0, env.adr:env.adr + 3]
            verdict = "CAUGHT" if caught else "missed"
            print(f"{dname} throw {k+1}: {verdict}", flush=True)

            def frame(i, text):
                d.qpos[:] = qs[i]; mujoco.mj_forward(m, d)
                close.lookat[:] = d.site_xpos[m.site("cup_center").id]
                view = type("V", (), {"th": {"p0": p0}, "trail": list(qs[:i + 1:3, env.adr:env.adr + 3])})()
                panels = []
                for cam in (wide, close):
                    r.update_scene(d, camera=cam, scene_option=opt)
                    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                    draw_extras(r.scene, view); panels.append(r.render().copy())
                img = np.concatenate(panels, 1)
                bar = np.full((BAR, img.shape[1], 3), 20, np.uint8)
                col = (120, 255, 120) if caught else (255, 140, 120)
                cv2.putText(bar, f"{head}  |  throw {k+1}/{a.n}: {verdict}  |  {text}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
                return np.concatenate([bar, img], 0)
            for i in range(0, len(qs), 2):
                frames.append(frame(i, f"real time  t={i*env.ctrl_dt:.2f}s"))
            if impact is not None:
                for i in range(max(0, impact - 15), min(len(qs), impact + 45)):
                    f = frame(i, f"4x slow motion  t={i*env.ctrl_dt:.2f}s"); frames += [f, f]
            frames += [frames[-1]] * 20
    iio.imwrite(a.video, np.stack(frames), fps=50)
    print(f"wrote {a.video} ({len(frames)/50:.0f} s) policy {label}", flush=True)


if __name__ == "__main__":
    main()
