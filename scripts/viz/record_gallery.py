"""Video clips of recorded benchmark throws (scripts/eval/record_catches.py records), one MP4 and poster per throw.

Replays the recorded arm joints and ball path, so each clip is exactly one of the throws behind a reported catch rate,
caught or not. The cup is drawn as its smooth printable shape (catch/star_cup.mesh), not the simulator's collision
tiles. Each clip shows the throw in real time, then the arrival at 1/4 speed; left a side view, right a close-up
that follows the cup. Runs on the CPU (llvmpipe).

    python scripts/viz/record_gallery.py runs/catch_records/star_live_s_r3_exact.npz --throws 0-47 --out <dir>
Writes <dir>/<prefix><i>.mp4 (H.264, plays in any browser), <dir>/<prefix><i>.jpg and <dir>/clips.json.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
import argparse, fcntl, json, sys
from pathlib import Path
import cv2
import imageio_ffmpeg
import jax.numpy as jp
import mujoco
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "eval"), str(ROOT / "scripts" / "viz"), str(ROOT / "design" / "star"),
                str(ROOT / "design" / "legacy")]
from catch import star_cup as SC  # noqa: E402
import star_build  # noqa: E402
from calm_metrics import entry_step  # noqa: E402
from watch_throws import draw_extras  # noqa: E402

W, H, BAR, FPS, DT = 480, 360, 40, 50, 0.01


def build_model(u, thin=False):
    """The catch scene with the cup's smooth printable shape as a visual mesh; collision tiles hidden (group 3)."""
    scene, _ = star_build.write_model(u, "gallery")
    spec = mujoco.MjSpec.from_file(str(scene))
    for f in (ROOT / "models/nero_catcher_gallery.xml", scene):
        f.unlink(missing_ok=True)
    solid = SC.mesh(jp.asarray(u), wall_t=SC.THIN_T if thin else SC.WALL_T)[1]
    mesh = spec.add_mesh()
    mesh.name, mesh.uservert, mesh.userface = "cup_smooth", solid.vertices.astype(np.float32).ravel(), solid.faces.astype(np.int32).ravel()
    g = spec.body("cup").add_geom()
    g.type, g.meshname, g.contype, g.conaffinity, g.group, g.density = mujoco.mjtGeom.mjGEOM_MESH, "cup_smooth", 0, 0, 1, 0
    g.rgba = [0.95, 0.55, 0.15, 1.0]
    sky = spec.add_texture()   # a pale sky instead of black
    sky.name, sky.type, sky.builtin = "sky", mujoco.mjtTexture.mjTEXTURE_SKYBOX, mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1, sky.rgb2, sky.width, sky.height = [0.62, 0.72, 0.82], [0.2, 0.24, 0.3], 256, 1536
    m = spec.compile()
    cup = m.body("cup").id
    for i in range(m.ngeom):
        if m.geom_bodyid[i] == cup and m.geom(i).name.startswith("cup_col"):
            m.geom_group[i] = 3
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--design", default="design/star/designs/r3_best.json")
    ap.add_argument("--throws", default="0-47", help="first-last (inclusive), or a comma list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="throw_")
    ap.add_argument("--label", default="", help="text at the start of each clip's top bar")
    ap.add_argument("--thin", action="store_true", help="draw the cup with the thin printed wall (SC.THIN_T)")
    a = ap.parse_args()
    ids = (list(range(int(a.throws.split("-")[0]), int(a.throws.split("-")[1]) + 1)) if "-" in a.throws
           else [int(t) for t in a.throws.split(",")])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.record)
    rec = {k: z[k] for k in ("qpos", "bp", "bv", "cup_c", "caught", "inside", "alive")}
    m = build_model(np.asarray(json.loads(Path(a.design).read_text())["u"], np.float32), a.thin)
    d = mujoco.MjData(m)
    adr, site = m.joint("ball").qposadr[0], m.site("cup_center").id
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    wide = mujoco.MjvCamera(); wide.lookat[:] = [1.8, 0, 1.2]; wide.distance = 4.6; wide.azimuth = 90; wide.elevation = -8
    close = mujoco.MjvCamera(); close.distance = 0.75; close.azimuth = 135; close.elevation = -30
    index = []
    for i in ids:
        alive = np.nonzero(rec["alive"][i] > 0)[0]
        moved = np.nonzero(np.linalg.norm(rec["bp"][i] - rec["bp"][i, 0], axis=1) > 0.005)[0]
        s = max(int(moved[0]) - 1, 0) if len(moved) else 0          # release (live-gap records wait first)
        e = entry_step(rec, i)
        caught, got_in = bool(rec["caught"][i]), bool(rec["inside"][i].any())
        outcome = "caught" if caught else ("bounced out" if got_in else "missed")
        end = min(int(alive[-1]) if len(alive) else e, e + (60 if caught else 40))
        start = max(0, s - 30)
        p0 = rec["bp"][i, s]

        def frame(t, text):
            d.qpos[:] = m.qpos0; d.qpos[:7] = rec["qpos"][i, t]; d.qpos[adr:adr + 3] = rec["bp"][i, t]
            mujoco.mj_forward(m, d)
            close.lookat[:] = d.site_xpos[site]
            view = type("V", (), {"th": {"p0": p0}, "trail": list(rec["bp"][i, s:t + 1:3])})()
            panels = []
            for cam in (wide, close):
                r.update_scene(d, camera=cam, scene_option=opt)
                r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                draw_extras(r.scene, view); panels.append(r.render().copy())
            img = np.concatenate(panels, 1)
            bar = np.full((BAR, img.shape[1], 3), 20, np.uint8)
            col = (120, 230, 120) if caught else (255, 150, 120)
            cv2.putText(bar, f"{a.label}throw {i + 1}: {outcome}   {text}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
            return np.concatenate([bar, img], 0)

        frames = [frame(t, f"real time  {(t - s) * DT:+.2f} s") for t in range(start, end + 1, 2)]
        frames += [f for t in range(max(start, e - 20), min(end, e + 40) + 1)
                   for f in [frame(t, f"1/4 speed  {(t - s) * DT:+.2f} s")] * 2]
        frames += [frames[-1]] * 15
        name = f"{a.prefix}{i + 1}"
        w = imageio_ffmpeg.write_frames(str(out / f"{name}.mp4"), (frames[0].shape[1], frames[0].shape[0]), fps=FPS,
                                        codec="libx264", output_params=["-crf", "28", "-preset", "slow", "-movflags", "+faststart"])
        w.send(None)
        for f in frames:
            w.send(np.ascontiguousarray(f))
        w.close()
        poster = frame(min(e + 3, end), "")
        cv2.imwrite(str(out / f"{name}.jpg"), cv2.cvtColor(poster[BAR:], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        c = rec["cup_c"][i, s:e + 1]
        index.append(dict(throw=i + 1, outcome=outcome, video=f"{name}.mp4", poster=f"{name}.jpg",
                          flight_s=round((e - s) * DT, 2), ball_speed=round(float(np.linalg.norm(rec["bv"][i, s])), 2),
                          cup_travel_cm=round(float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() * 100), 1),
                          peak_cup_speed=round(float((np.linalg.norm(np.diff(c, axis=0), axis=1) / DT).max()), 2)))
        print(f"{name}: {outcome}, {len(frames) / FPS:.1f} s", flush=True)
    with open(out / "clips.json", "a+") as f:   # several renders may share one folder: merge under a lock
        fcntl.flock(f, fcntl.LOCK_EX); f.seek(0)
        old = json.loads(f.read() or "[]")
        keep = [c for c in old if c["video"] not in {x["video"] for x in index}]
        f.seek(0); f.truncate(); f.write(json.dumps(keep + index, indent=1))


if __name__ == "__main__":
    main()
