"""Render jobs from recorded throws: for every webcam frame, the true camera, the ball and every arm link's pose.

    python scripts/cameras/make_render_jobs.py --records runs/catch_records/star_spec3_s_r3cam.npz \
        --design design/star/designs/r3_best.json --out runs/camera_data/synth_r3 --frames_per_throw 30

Writes <out>/jobs.jsonl, one line per frame and camera:
  throw, frame, cam, t (exposure start, s after release), K (3x3), cam_pose (4x4 world-from-camera, OpenCV axes:
  x right, y down, z forward), exposure, readout (s, top row to bottom row), ball, ball_vel (at t),
  uvr (true detector-frame centre and radius in px, as catch/cam_env.py computes it: mid-exposure, rolling-shutter
  row time), links ({body: 4x4 world pose} at mid-frame)
and <out>/meshes/<body>.obj: the arm's visual meshes and the cup, metres, each in its body's frame.
Cameras are drawn as the training env draws them (CatchCamMJX._sample_cam at full difficulty), one draw per throw.
"""
import argparse, json, sys
from pathlib import Path
import jax, jax.numpy as jp, mujoco, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import catch.cam_env as ce  # noqa: E402
from catch import star_cup as SC  # noqa: E402

BODIES = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "flange_link", "cup")


def pose(R, p):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return np.round(T, 6).tolist()


def export_meshes(model, u, out):
    """Visual mesh geoms (the unnamed ones; "<link>_col" geoms are collision) of each arm body, in the body frame."""
    import trimesh
    out.mkdir(parents=True, exist_ok=True)
    for b in BODIES[:-1]:
        parts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != model.body(b).id or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH \
                    or model.geom(g).name.endswith("_col"):
                continue
            m = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[m]:model.mesh_vertadr[m] + model.mesh_vertnum[m]]
            f = model.mesh_face[model.mesh_faceadr[m]:model.mesh_faceadr[m] + model.mesh_facenum[m]]
            R = np.zeros(9); mujoco.mju_quat2Mat(R, model.geom_quat[g])
            parts.append(trimesh.Trimesh(v @ R.reshape(3, 3).T + model.geom_pos[g], f, process=False))
        if parts:
            trimesh.util.concatenate(parts).export(out / f"{b}.obj")
    SC.mesh(jp.asarray(u))[1].export(out / "cup.obj")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="record_catches.py output (needs qpos)")
    ap.add_argument("--design", required=True, help="star design JSON of the recorded cup")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames_per_throw", type=int, default=30, help="per camera, evenly over the flight")
    ap.add_argument("--after_entry", type=float, default=0.15, help="s of frames kept after the ball reaches the cup")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rec = np.load(a.records)
    u = np.asarray(json.loads(Path(a.design).read_text())["u"], np.float32)
    env = ce.CatchCamMJX("star", difficulty="full", n_cams=2, fps=60.0, star_code=u)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene_star.xml"))
    data = mujoco.MjData(model)
    out = Path(a.out)
    export_meshes(model, u, out / "meshes")
    dt = float(rec["dt"])
    bp, bv, qpos, alive, inside = rec["bp"], rec["bv"], rec["qpos"], rec["alive"] > 0.5, rec["inside"]
    sample_cam = jax.jit(lambda k, i: env._sample_cam(k, *env.cams[i], 1.0), static_argnums=1)
    frame = 0
    with (out / "jobs.jsonl").open("w") as fh:
        for n in range(bp.shape[0]):
            last = np.nonzero(alive[n])[0].max()
            entry = np.nonzero(inside[n])[0]
            t_end = min((last + 1) * dt, (entry[0] + 1) * dt + a.after_entry if len(entry) else np.inf)
            # record step k holds the state at time (k + 1) dt
            at = lambda x, t: x[min(max(int(round(t / dt)) - 1, 0), last)]
            for i, k in enumerate(jax.random.split(jax.random.fold_in(jax.random.PRNGKey(a.seed), n), 2)):
                c = {key: np.asarray(v) for key, v in sample_cam(k, i).items()}
                ts = c["c_phase"] + np.arange(int(t_end * env.fps) + 1) / env.fps
                ts = ts[(ts >= dt) & (ts + c["c_exp"] < t_end)]
                for t in ts[np.unique(np.linspace(0, len(ts) - 1, a.frames_per_throw).round().astype(int))]:
                    k0 = min(int(t / dt) - 1, last)
                    ball = bp[n, k0] + bv[n, k0] * (t - (k0 + 1) * dt)
                    vel = bv[n, k0]
                    # true detector measurement as cam_env: mid-exposure, then the ball's own row's readout delay
                    p_at = lambda tt: ball + vel * (tt - t) + 0.5 * np.asarray(ce.G) * (tt - t) ** 2
                    t0 = t + c["c_exp"] / 2
                    uvr = np.asarray(ce.project(jp.asarray(p_at(t0)), c["c_cpos"], c["c_cR"], c["c_cf"], ce.BALL_R)[0])
                    t1 = t0 + np.clip(uvr[1] / ce.H_PX, 0, 1) * c["c_ro"]
                    uvr = np.asarray(ce.project(jp.asarray(p_at(t1)), c["c_cpos"], c["c_cR"], c["c_cf"], ce.BALL_R)[0])
                    data.qpos[:7] = at(qpos[n], t + c["c_exp"] / 2 + c["c_ro"] / 2)
                    mujoco.mj_kinematics(model, data)
                    links = {b: pose(data.xmat[model.body(b).id].reshape(3, 3), data.xpos[model.body(b).id]) for b in BODIES}
                    f = float(c["c_cf"])
                    fh.write(json.dumps(dict(
                        throw=n, frame=frame, cam=i, t=round(float(t), 6),
                        K=[[f, 0, ce.W_PX / 2], [0, f, ce.H_PX / 2], [0, 0, 1]],
                        cam_pose=pose(c["c_cR"], c["c_cpos"]), exposure=float(c["c_exp"]), readout=float(c["c_ro"]),
                        ball=np.round(ball, 6).tolist(), ball_vel=np.round(vel, 6).tolist(),
                        uvr=np.round(uvr, 3).tolist(), links=links)) + "\n")
                    frame += 1
    print(f"{out / 'jobs.jsonl'}: {frame} frames from {bp.shape[0]} throws; meshes in {out / 'meshes'}")


if __name__ == "__main__":
    main()
