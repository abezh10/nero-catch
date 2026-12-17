import blenderproc as bproc  # must be the first line: BlenderProc checks, and it sets up Blender's packages
# Render webcam frames of the render jobs (make_render_jobs.py) in random rooms built from CC0 Poly Haven assets.
#
# Runs inside Blender through BlenderProc (environment: bash env/setup.sh blenderproc):
#
#     .venv-blenderproc/bin/blenderproc run --custom-blender-path .cache/blender/blender-4.2.1-linux-x64 \
#         scripts/cameras/render_scenes.py runs/camera_data/synth_r3 [--throws 0:32] [--every 2] [--samples 10]
#
# Per throw: a random indoor HDRI (light and background), a textured floor and walls, 0-6 props (some tinted
# yellow-green, like the ball), the arm and cup posed from the job's link poses, and a tennis ball (felt, sheen, seam).
# Per frame, the webcam's own defects: motion blur over the exposure, rolling shutter over the readout (Cycles), auto
# exposure, sensor noise, a white-balance error and JPEG at quality 80 (the webcams send MJPG).
# Writes <set>/frames/<frame>_<cam>.jpg and appends to <set>/labels.jsonl (format: scripts/cameras/README.md).
import argparse, json, random
from pathlib import Path
import bpy
from blenderproc.python.loader.HavenMaterialLoader import identify_texture_maps
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / ".cache" / "assets" / "haven"
BALL_R = 0.0335


def ball_object():
    """Tennis ball: yellow-green felt with sheen and a bumpy surface, plus the white seam (the classic two-lobe
    curve on the sphere, as a thin tube)."""
    ball = bproc.object.create_primitive("SPHERE", radius=BALL_R, segments=48, ring_count=24)
    ball.set_shading_mode("SMOOTH")
    m = ball.new_material("felt")
    m.set_principled_shader_value("Roughness", 0.95)
    m.set_principled_shader_value("Sheen Weight", 1.0)
    bump = m.new_node("ShaderNodeBump"); noise = m.new_node("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 400.0; bump.inputs["Strength"].default_value = 0.25
    m.link(noise.outputs["Fac"], bump.inputs["Height"])
    m.link(bump.outputs["Normal"], m.get_the_one_node_with_type("BsdfPrincipled").inputs["Normal"])
    t = np.linspace(0, 2 * np.pi, 200)
    a, b = 0.5, 0.5
    seam = np.stack([a * np.cos(t) + b * np.cos(3 * t), a * np.sin(t) - b * np.sin(3 * t), 2 * np.sqrt(a * b) * np.sin(2 * t)], 1)
    seam = seam / np.linalg.norm(seam, axis=1, keepdims=True) * (BALL_R + 0.0004)
    curve = bpy.data.curves.new("seam", "CURVE"); curve.dimensions = "3D"; curve.bevel_depth = 0.0018
    sp = curve.splines.new("POLY"); sp.points.add(len(seam) - 1); sp.use_cyclic_u = True
    for p, q in zip(sp.points, seam):
        p.co = (*q, 1.0)
    seam_obj = bpy.data.objects.new("seam", curve); bpy.context.collection.objects.link(seam_obj)
    white = bpy.data.materials.new("seam"); white.use_nodes = True
    white.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.85, 0.85, 0.82, 1)
    curve.materials.append(white)
    seam_obj.parent = ball.blender_obj
    return ball, m, seam_obj


def plain_material(obj, rgb, rough):
    for m in obj.get_materials() or [obj.new_material("plain")]:
        m.set_principled_shader_value("Base Color", [*rgb, 1.0])
        m.set_principled_shader_value("Roughness", rough)


def load_robot(set_dir):
    """Arm links and cup (make_render_jobs.py exports them in their body frames, metres)."""
    out = {}
    for f in sorted((set_dir / "meshes").glob("*.obj")):
        objs = bproc.loader.load_obj(str(f), forward_axis="Y", up_axis="Z")
        o = objs[0]
        if len(objs) > 1:
            o.join_with_other_objects(objs[1:])
        o.set_cp("category_id", 0)
        out[f.stem] = o
    return out


def dress_room(rng, textures, hdris, models):
    """HDRI, floor, walls and props for one throw. Returns the objects to delete afterwards."""
    bproc.world.set_world_background_hdr_img(str(rng.choice(hdris)), strength=float(rng.uniform(0.5, 1.6)),
                                             rotation_euler=[0, 0, float(rng.uniform(0, 2 * np.pi))])
    made = []
    mats = [bproc.loader.load_haven_mat(ASSETS / "textures", used_assets=[t])[0] for t in rng.sample(textures, 3)]
    floor = bproc.object.create_primitive("PLANE", scale=[12, 12, 1]); floor.replace_materials(mats[0]); made.append(floor)
    back_x, side_y = rng.uniform(6.5, 9.0), rng.uniform(2.5, 4.0)
    for loc, rot, sc in (([back_x, 0, 1.5], [0, np.pi / 2, 0], [1.5, side_y, 1]),
                         ([2.5, side_y, 1.5], [np.pi / 2, 0, 0], [6.5, 1.5, 1]),
                         ([2.5, -side_y, 1.5], [np.pi / 2, 0, 0], [6.5, 1.5, 1])):
        if rng.random() < 0.85:
            w = bproc.object.create_primitive("PLANE", scale=sc, location=loc, rotation=rot)
            w.replace_materials(mats[1 if loc[0] == back_x else 2]); made.append(w)
    if rng.random() < 0.5:     # a room light besides the HDRI
        light = bproc.types.Light(); light.set_type("POINT"); light.set_energy(rng.uniform(100, 600))
        light.set_location([rng.uniform(0, 5), rng.uniform(-2, 2), rng.uniform(2.2, 2.8)])
        made.append(light)
    for _ in range(rng.randint(0, 6)):
        path = rng.choice(models)
        try:
            objs = [o for o in bproc.loader.load_blend(str(path), obj_types="mesh") if isinstance(o, bproc.types.MeshObject)]
        except OSError:  # saved by a newer Blender than 4.2: drop it for the rest of the run
            models.remove(path)
            continue
        if not objs:
            continue
        y = rng.choice([-1, 1]) * rng.uniform(1.3, side_y - 0.2)
        for o in objs:
            o.set_location(np.asarray(o.get_location()) + [rng.uniform(0.5, back_x - 0.5), y, 0])
            o.set_rotation_euler([0, 0, rng.uniform(0, 2 * np.pi)])
            o.set_cp("category_id", 0)
        if rng.random() < 0.3:  # yellow-green distractor
            for o in objs:
                plain_material(o, [rng.uniform(0.45, 0.7), rng.uniform(0.75, 0.95), rng.uniform(0.0, 0.2)], 0.8)
        made += objs
    for o in made:
        if isinstance(o, bproc.types.MeshObject):
            o.set_cp("category_id", 0)
    return made


def sensor(img, rng):
    """Auto exposure to a random brightness, white-balance error, sensor noise, JPEG q80 -> BGR uint8."""
    x = img.astype(np.float32) / 255.0
    x = x * rng.uniform(0.3, 0.5) / max(float(np.median(x)), 1e-3)
    x = x * np.array([rng.uniform(0.92, 1.08), 1.0, rng.uniform(0.92, 1.08)], np.float32)
    x = np.clip(x * 255 + np.random.normal(0, rng.uniform(1.5, 5.0), x.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return enc


def project(K, cam_pose, p):
    pc = np.linalg.inv(cam_pose) @ np.append(p, 1.0)
    return K[0][0] * pc[0] / pc[2] + K[0][2], K[1][1] * pc[1] / pc[2] + K[1][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--throws", default=None, help="a:b slice of throw indices (default: all)")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--every", type=int, default=1, help="render every Nth frame of each throw and camera")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16, help="CPU threads (the GPU is left to training)")
    a = ap.parse_args()
    set_dir = Path(a.set_dir)
    jobs = [json.loads(line) for line in (set_dir / "jobs.jsonl").open()]
    throws = sorted({j["throw"] for j in jobs})
    if a.throws:
        lo, hi = (int(x) for x in a.throws.split(":"))
        throws = [t for t in throws if lo <= t < hi]
    (set_dir / "frames").mkdir(exist_ok=True)
    bproc.init()
    bproc.renderer.set_render_devices(use_only_cpu=True)
    bproc.renderer.set_cpu_threads(a.threads)
    bproc.renderer.set_max_amount_of_samples(a.samples)
    bproc.renderer.set_denoiser("INTEL")
    bproc.renderer.set_light_bounces(diffuse_bounces=2, glossy_bounces=2, max_bounces=4, transmission_bounces=0,
                                     transparent_max_bounces=4, volume_bounces=0)
    bproc.renderer.set_output_format(view_transform="Standard")   # webcam-like colour (Filmic/AgX desaturate)
    bproc.camera.set_resolution(1920, 1080)
    scene = bpy.context.scene
    scene.render.use_persistent_data = True     # keep the scene between frames of a throw
    scene.render.use_motion_blur = True
    scene.render.motion_blur_position = "START"
    scene.render.motion_blur_shutter = 1.0       # frame 0 -> 1 = exposure start of the top row -> end of the bottom row
    scene.cycles.rolling_shutter_type = "TOP"
    hdris = sorted(ASSETS.glob("hdris/*/*.hdr"))
    textures = sorted(p.name for p in (ASSETS / "textures").iterdir() if p.is_dir() and identify_texture_maps(p))  # some lack a colour map
    models = sorted(ASSETS.glob("models/*/*.blend"))
    robot = load_robot(set_dir)
    ball, felt, seam = ball_object()
    ball.set_cp("category_id", 1)
    # indices go to the mesh objects that exist now (arm, cup, ball); the seam shares the ball's, and the room
    # objects added per throw keep 0 (background)
    bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
    seam.pass_index = ball.blender_obj.pass_index
    done = {(json.loads(line)["frame"]) for line in (set_dir / "labels.jsonl").open()} if (set_dir / "labels.jsonl").exists() else set()
    with (set_dir / "labels.jsonl").open("a") as fh:
        for t_i in throws:
            rng = random.Random(a.seed * 100003 + t_i)
            made = dress_room(rng, textures, hdris, models)
            plain_material(robot["cup"], [rng.uniform(0.05, 0.9)] * 3 if rng.random() < 0.6 else
                           [rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 1)], 0.5)   # PLA: grey or a colour
            grey = rng.uniform(0.55, 0.9)
            for name, o in robot.items():
                if name != "cup":
                    plain_material(o, [grey] * 3, rng.uniform(0.3, 0.6))
            felt.set_principled_shader_value("Base Color", [rng.uniform(0.55, 0.75), rng.uniform(0.85, 1.0), rng.uniform(0.02, 0.12), 1])
            mine = [j for j in jobs if j["throw"] == t_i]
            mine = [j for c in (0, 1) for j in [j for j in mine if j["cam"] == c][::a.every]]
            for j in (j for j in mine if j["frame"] not in done):
                bproc.utility.reset_keyframes()
                for name, o in robot.items():
                    o.set_local2world_mat(np.array(j["links"][name]))
                span = j["exposure"] + j["readout"]
                scene.cycles.rolling_shutter_duration = j["exposure"] / span
                b, v, g = np.array(j["ball"]), np.array(j["ball_vel"]), np.array([0, 0, -9.81])
                ball.set_rotation_euler(np.random.uniform(0, 2 * np.pi, 3))
                for f in (0.0, 0.5, 1.0):     # sub-frame keys: the ball's path over the frame (gravity, no drag)
                    tt = f * span
                    ball.blender_obj.location = b + v * tt + 0.5 * g * tt * tt
                    ball.blender_obj.keyframe_insert("location", frame=f)
                bproc.camera.set_intrinsics_from_K_matrix(np.array(j["K"]), 1920, 1080)
                bproc.camera.add_camera_pose(bproc.math.change_source_coordinate_frame_of_transformation_matrix(
                    np.array(j["cam_pose"]), ["X", "-Y", "-Z"]), frame=0)
                data = bproc.renderer.render()
                name = f"frames/{j['frame']:06d}_{j['cam']}.jpg"
                (set_dir / name).write_bytes(sensor(data["colors"][0], rng).tobytes())
                u, vv, r = j["uvr"]
                t0 = j["t"] + j["exposure"] / 2
                p0, p1 = (b + v * (tt - j["t"]) + 0.5 * g * (tt - j["t"]) ** 2 for tt in (t0, t0 + j["exposure"]))
                blur = float(np.hypot(*np.subtract(project(j["K"], j["cam_pose"], p1), project(j["K"], j["cam_pose"], p0))))
                seen = float((data["category_id_segmaps"][0] == 1).sum()) / (np.pi * r * r + 1e-6)   # the map has no blur
                fh.write(json.dumps(dict(j, links=None, visible=round(min(seen, 1.0), 3), blur_px=round(blur, 2), image=name)) + "\n")
                fh.flush()
            for o in made:
                o.delete()


if __name__ == "__main__":
    main()
