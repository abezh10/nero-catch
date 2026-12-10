"""Generate the MuJoCo model (MJCF) for the Nero arm + catcher cup + tennis ball.

Runs with only numpy + trimesh (no MuJoCo needed). Needs the AgileX URDF in models/third_party/ (see README).
Re-run after changing a cup STL or any parameter below.

    python models/build_model.py v2t     # one catcher; with no argument it rebuilds every catcher in CATCHERS,
                                        # including nero_catcher_v3.xml, the arm template the design tools copy

Outputs (all under models/), per catcher X:
    assets/nero/*.stl, assets/catcher/cup_X.stl   copied meshes (+ assets/catcher/X_parts/ for convex-part collision)
    nero_catcher_X.xml                            arm + cup (include-able)
    scene_X.xml                                   floor, lights, ball, arm (building v2 also writes scene.xml)
"""
from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "models/third_party/agx_arm_urdf/nero/urdf/nero_description.urdf"
NERO_MESHES = ROOT / "models/third_party/agx_arm_urdf/nero/meshes"
CUP_STL = ROOT / "design/manual/Nero_Catcher_Cup.stl"
OUT = ROOT / "models"

# ---------------------------------------------------------------- parameters
# Tennis ball (ITF spec: 6.54–6.86 cm, 56.0–59.4 g). Median used as nominal; randomize in training.
BALL_DIAMETER = 0.0670
BALL_MASS = 0.0577
# Ball contact: MuJoCo "direct" solref (-stiffness, -damping). Damping ratio ~0.11 gives a
# coefficient of restitution of roughly 0.7. Calibrate against a real drop test.
BALL_SOLREF = "-20000 -28"   # COR ~0.75 = ITF spec middle (scripts/physics/bounce_cal.py)

# Catcher designs. "profile" = axisymmetric cup -> ring of boxes; "coacd" = any shape -> convex decomposition.
# Mount: catcher base keys onto the flange's raised D boss (top at z=10.5-12 mm, flat at +x; no rotation).
CATCHERS = {
    "v1": dict(stl="design/manual/Nero_Catcher_Cup.stl", mass=0.100, mount_z=0.006, collision="profile"),
    "v2": dict(stl="design/manual/catcher_v2.stl", mass=0.180, mount_z=0.010, collision="coacd",
               coacd_threshold=0.02),   # mass ESTIMATED from volume (169 cm3 PLA); replace with measured
    # same hooded catcher, collision as ~160 thin boxes tiling its surface: fast enough for GPU (MJX) training
    "v2t": dict(stl="design/manual/catcher_v2.stl", mass=0.180, mount_z=0.010, collision="tiles", n_tiles=160),
    # experiments: hooded catcher with its opening widened (x/y scaled about the mount axis, depth unchanged)
    "v2w13": dict(stl="design/manual/catcher_v2_w130.stl", mass=0.125, mount_z=0.010, collision="tiles", n_tiles=200),
    "v2w15": dict(stl="design/manual/catcher_v2_w150.stl", mass=0.125, mount_z=0.010, collision="tiles", n_tiles=240),
    # 2026-11-23 redesign: deeper cone bowl (ball seats ~59 mm up), taller hood with a roof (opening faces -x).
    # mass: printed part 120 g (user, 2026-11-23); + mounting hardware -> ~128-140 g randomized in cam_env
    "v3": dict(stl="design/manual/catcher_v3.stl", mass=0.130, mount_z=0.010, collision="tiles", n_tiles=200),
}
CATCHER = "v2"
CUP_MASS = CATCHERS[CATCHER]["mass"]
CUP_MOUNT_Z = CATCHERS[CATCHER]["mount_z"]
CUP_STL = ROOT / CATCHERS[CATCHER]["stl"]
CUP_OUTER_R = 0.045
CUP_RIM_Z = 0.090
CUP_SEGMENTS = 12             # boxes per ring in the collision approximation
CUP_WALL_T = 0.004            # thickness of each collision box (into the wall)
# z knots (m) where the inner profile is sampled for collision rings (denser where the bowl curves)
CUP_KNOTS = [0.020, 0.023, 0.026, 0.030, 0.035, 0.040, 0.046, 0.053, 0.061, 0.070, 0.080, 0.086, 0.090]

# Joint actuation placeholders (position servos). Replace with system-ID values from the real arm.
JOINT_KP = [80, 80, 60, 60, 30, 20, 20]
JOINT_FORCE = [30, 30, 30, 30, 10, 10, 10]
JOINT_ARMATURE = 0.01
# Real controller max joint speeds (rad/s), from the web API motorStates "maxspeed" (x0.01 rad/s).
JOINT_MAX_VEL = [3.14, 3.14, 3.14, 3.14, 3.92, 3.92, 3.92]

# Collision filtering: ball collides with everything; arm, cup and floor don't collide with each other.
BALL_CT, BALL_CA = 1, 1
WORLD_CT, WORLD_CA = 2, 1


# ---------------------------------------------------------------- math helpers
def rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx  # URDF: fixed-axis roll, pitch, yaw


def mat_to_quat(m):
    """Rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def fmt(v, nd=6):
    return " ".join(f"{x:.{nd}g}" if abs(x) > 1e-12 else "0" for x in np.ravel(v))


# ---------------------------------------------------------------- URDF parsing
def parse_urdf(path):
    root = ET.parse(path).getroot()
    links = {}
    for l in root.findall("link"):
        d = {"name": l.get("name")}
        inert = l.find("inertial")
        if inert is not None:
            o = inert.find("origin")
            d["ipos"] = [float(x) for x in o.get("xyz").split()] if o is not None else [0, 0, 0]
            d["irpy"] = [float(x) for x in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
            d["mass"] = float(inert.find("mass").get("value"))
            i = inert.find("inertia").attrib
            d["inertia"] = [float(i[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        col = l.find("collision/geometry/mesh")
        if col is not None:
            d["mesh"] = Path(col.get("filename")).name
        links[d["name"]] = d
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        lim = j.find("limit")
        joints.append({
            "name": j.get("name"), "type": j.get("type"),
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "xyz": [float(x) for x in o.get("xyz").split()],
            "rpy": [float(x) for x in o.get("rpy", "0 0 0").split()],
            "axis": [float(x) for x in j.find("axis").get("xyz").split()] if j.find("axis") is not None else None,
            "range": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None,
        })
    return links, joints


# ---------------------------------------------------------------- cup
def cup_profile(mesh):
    """Inner radius of the bowl at each knot height."""
    prof = []
    for z in CUP_KNOTS:
        zz = min(z, CUP_RIM_Z - 0.0005)
        s = mesh.section(plane_origin=[0, 0, zz], plane_normal=[0, 0, 1])
        r = np.linalg.norm(np.asarray(s.vertices)[:, :2], axis=1)
        prof.append((z, float(r.min())))
    return prof


def cup_collision_geoms(prof):
    """Ring of thin tilted boxes following the inner bowl, plus rim ring and a floor disc."""
    geoms = []
    n = CUP_SEGMENTS
    for (r0, z0), (r1, z1) in zip([(r, z) for z, r in prof[:-1]], [(r, z) for z, r in prof[1:]]):
        dr, dz = r1 - r0, z1 - z0
        L = math.hypot(dr, dz)
        d = np.array([dr, dz]) / L                 # along the wall (r, z)
        nrm = np.array([-dz, dr]) / L              # inward/up normal (r, z)
        rm, zm = (r0 + r1) / 2, (z0 + z1) / 2
        width = 2 * rm * math.tan(math.pi / n) * 1.15
        for k in range(n):
            phi = 2 * math.pi * k / n
            er, et, ez = np.array([math.cos(phi), math.sin(phi), 0]), np.array([-math.sin(phi), math.cos(phi), 0]), np.array([0, 0, 1.0])
            x = -et
            y = d[0] * er + d[1] * ez
            zax = nrm[0] * er + nrm[1] * ez
            c = rm * er + zm * ez - zax * (CUP_WALL_T / 2)
            geoms.append(("box", [width / 2, L / 2 * 1.04, CUP_WALL_T / 2], c, mat_to_quat(np.column_stack([x, y, zax]))))
    # flat rim on top of the wall
    r_in = prof[-1][1]
    rr, half_t = (r_in + CUP_OUTER_R) / 2, (CUP_OUTER_R - r_in) / 2
    for k in range(n):
        phi = 2 * math.pi * k / n
        w = 2 * CUP_OUTER_R * math.tan(math.pi / n) * 1.05
        geoms.append(("box", [half_t, w / 2, 0.002], np.array([rr * math.cos(phi), rr * math.sin(phi), CUP_RIM_Z - 0.002]),
                      mat_to_quat(rpy_to_mat(0, 0, phi))))
    geoms.append(("cylinder", [prof[0][1] + 0.002, 0.0025], np.array([0, 0, prof[0][0] - 0.0025]), np.array([1.0, 0, 0, 0])))
    return geoms


def bowl_rest_and_rim(mesh, ball_r=BALL_DIAMETER / 2):
    """Axisymmetric bowl part: find the rim height and where a median ball settles (centre z)."""
    zs = np.arange(0.016, mesh.bounds[1, 2], 0.0005)
    prof, rim = [], None
    for z in zs:
        s = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if s is None:
            continue
        v = np.asarray(s.vertices)[:, :2]
        if v[:, 0].min() > -0.5 * np.abs(v).max():   # wall only on one side -> above the bowl rim (hood)
            rim = rim or z
            continue
        r = np.linalg.norm(v, axis=1)
        if rim is None:   # all bowl slices (the narrow lower cone matters for deep bowls like v3)
            prof.append((z, r.min()))
    prof = np.array(prof)
    rest = next(zc for zc in np.arange(0.02, 0.2, 0.0002)
                if np.all(np.hypot(prof[:, 1], prof[:, 0] - zc) >= ball_r - 1e-5))
    return rest, (rim or prof[-1, 0]), prof


def surface_tiles(mesh, n_tiles=160, thickness=0.002, z_min=0.016, seed=0):
    """Cover the part's surface with thin flat boxes (k-means patches of surface samples, split by normal so
    inner and outer skins get separate tiles). The mount boss below z_min is skipped (ball never gets there)."""
    rng = np.random.default_rng(seed)
    pts, fidx = trimesh.sample.sample_surface(mesh, 30000, seed=seed)
    nrm = mesh.face_normals[fidx]
    keep = pts[:, 2] > z_min
    pts, nrm = pts[keep], nrm[keep]
    feat = np.hstack([pts, 0.03 * nrm])
    cent = feat[rng.choice(len(feat), n_tiles, replace=False)]
    for _ in range(25):  # Lloyd's k-means
        lab = np.argmin(((feat[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        cent = np.array([feat[lab == k].mean(0) if np.any(lab == k) else cent[k] for k in range(n_tiles)])
    tiles = []
    for k in range(n_tiles):
        P, N = pts[lab == k], nrm[lab == k]
        if len(P) < 8:
            continue
        n = N.mean(0); n /= np.linalg.norm(n)
        c = P.mean(0)
        Q = P - c; Q -= np.outer(Q @ n, n)                        # project onto the tangent plane
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
        u = vt[0] - (vt[0] @ n) * n; u /= np.linalg.norm(u); v = np.cross(n, u)
        hu, hv = np.abs(Q @ u).max() * 1.08 + 0.001, np.abs(Q @ v).max() * 1.08 + 0.001
        R = np.column_stack([u, v, n])
        tiles.append(("box", [hu, hv, thickness / 2], c - n * thickness / 2, mat_to_quat(R)))
    return tiles


def coacd_parts(stl_path, out_dir, threshold):
    """Convex decomposition, cached as OBJ files (re-run deletes the cache if the STL changed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = out_dir / "source.txt"
    key = f"{stl_path.stat().st_size}-{stl_path.stat().st_mtime_ns}-{threshold}"
    if stamp.exists() and stamp.read_text() == key:
        return sorted(out_dir.glob("part_*.obj"))
    import coacd  # only needed when regenerating (pip install coacd; works in WSL)
    for f in out_dir.glob("part_*.obj"):
        f.unlink()
    mesh = trimesh.load(stl_path)
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold, preprocess_mode="auto")
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f).export(out_dir / f"part_{i:03d}.obj")
    stamp.write_text(key)
    return sorted(out_dir.glob("part_*.obj"))


def cup_inertial(mesh):
    """CAD centroid + inertia shape, scaled to the measured mass."""
    m_unit = mesh.mass_properties  # density 1
    scale = CUP_MASS / m_unit["mass"]
    inertia = np.array(m_unit["inertia"]) * scale  # about centroid, mesh axes
    return m_unit["center_mass"], inertia


# ---------------------------------------------------------------- MJCF writer
def build(catcher=CATCHER):
    global CATCHER, CUP_MASS, CUP_MOUNT_Z, CUP_STL
    CATCHER, CUP_MASS, CUP_MOUNT_Z = catcher, CATCHERS[catcher]["mass"], CATCHERS[catcher]["mount_z"]
    CUP_STL = ROOT / CATCHERS[catcher]["stl"]
    links, joints = parse_urdf(URDF)
    (OUT / "assets/nero").mkdir(parents=True, exist_ok=True)
    (OUT / "assets/catcher").mkdir(parents=True, exist_ok=True)
    for d in links.values():
        if "mesh" in d:
            shutil.copy2(NERO_MESHES / d["mesh"], OUT / "assets/nero" / d["mesh"])
    shutil.copy2(NERO_MESHES / "flange.stl", OUT / "assets/nero/flange.stl")
    shutil.copy2(CUP_STL, OUT / f"assets/catcher/cup_{CATCHER}.stl")

    cup = trimesh.load(CUP_STL)
    com, cup_I = cup_inertial(cup)
    if CATCHERS[CATCHER]["collision"] == "profile":
        prof = cup_profile(cup)
        col_geoms = [("prim", g) for g in cup_collision_geoms(prof)]
        ball_rest_z, rim_z = 0.059, CUP_RIM_Z
    elif CATCHERS[CATCHER]["collision"] == "tiles":
        col_geoms = [("prim", g) for g in surface_tiles(cup, CATCHERS[CATCHER]["n_tiles"])]
        ball_rest_z, rim_z, prof = bowl_rest_and_rim(cup)
    else:
        parts = coacd_parts(CUP_STL, OUT / f"assets/catcher/{CATCHER}_parts", CATCHERS[CATCHER]["coacd_threshold"])
        col_geoms = [("mesh", p) for p in parts]
        ball_rest_z, rim_z, prof = bowl_rest_and_rim(cup)

    children = {}
    for j in joints:
        children.setdefault(j["parent"], []).append(j)

    L = []
    w = L.append
    w('<mujoco model="nero_catcher">')
    w('  <compiler angle="radian" meshdir="assets" autolimits="true"/>')
    w('  <default>')
    w('    <default class="nero">')
    w(f'      <joint armature="{JOINT_ARMATURE}" damping="0.1" frictionloss="0.05"/>')
    w(f'      <geom contype="{WORLD_CT}" conaffinity="{WORLD_CA}" group="3"/>')
    w('      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" rgba="0.82 0.82 0.85 1"/></default>')
    w('      <default class="cup_col"><geom group="3" rgba="0.9 0.4 0.1 0.5" friction="0.6 0.005 0.0001"/></default>')
    w('    </default>')
    w('  </default>')
    w('  <asset>')
    for d in links.values():
        if "mesh" in d:
            nm = Path(d["mesh"]).stem
            w(f'    <mesh name="{nm}" file="nero/{d["mesh"]}"/>')
            w(f'    <mesh name="{nm}_hull" file="nero/{d["mesh"]}" maxhullvert="64"/>')
    w('    <mesh name="flange" file="nero/flange.stl"/>')
    w(f'    <mesh name="cup" file="catcher/cup_{CATCHER}.stl"/>')
    for kind, g in col_geoms:
        if kind == "mesh":
            w(f'    <mesh name="cup_part_{g.stem}" file="catcher/{g.parent.name}/{g.name}" maxhullvert="48"/>')
    w('  </asset>')
    w('  <worldbody>')

    def emit_link(name, indent):
        d = links[name]
        pad = " " * indent
        if "mass" in d:
            ixx, iyy, izz, ixy, ixz, iyz = d["inertia"]
            I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            R = rpy_to_mat(*d["irpy"])
            I = R @ I @ R.T  # express in the body frame so no inertial quat is needed
            w(f'{pad}<inertial pos="{fmt(d["ipos"])}" mass="{d["mass"]:.6g}" fullinertia="{fmt([I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]])}"/>')
        if "mesh" in d:
            nm = Path(d["mesh"]).stem
            w(f'{pad}<geom class="visual" mesh="{nm}"/>')
            w(f'{pad}<geom type="mesh" mesh="{nm}_hull" name="{name}_col"/>')
        for j in children.get(name, []):
            emit_joint(j, indent)

    def emit_joint(j, indent):
        pad = " " * indent
        q = mat_to_quat(rpy_to_mat(*j["rpy"]))
        w(f'{pad}<body name="{j["child"]}" pos="{fmt(j["xyz"])}" quat="{fmt(q)}" gravcomp="1">')
        if j["type"] == "revolute":
            lo, hi = j["range"]
            w(f'{pad}  <joint name="{j["name"]}" axis="{fmt(j["axis"])}" range="{lo:.6g} {hi:.6g}"/>')
        emit_link(j["child"], indent + 2)
        if j["child"] == "link7":
            emit_flange_and_cup(indent + 2)
        w(f'{pad}</body>')

    def emit_flange_and_cup(indent):
        pad = " " * indent
        # flange_joint from nero_with_flange_description.xacro
        q = mat_to_quat(rpy_to_mat(-1.5708, 0, -1.5708))
        w(f'{pad}<body name="flange_link" pos="0.031 0 -0.0235" quat="{fmt(q)}" gravcomp="1">')
        w(f'{pad}  <inertial pos="0.000253201 -0.000322696 -0.010082901" mass="0.04771096" diaginertia="36.14107e-06 17.824164e-06 26.95944e-06"/>')
        w(f'{pad}  <geom class="visual" mesh="flange"/>')
        w(f'{pad}  <body name="cup" pos="0 0 {CUP_MOUNT_Z}" gravcomp="1">')
        w(f'{pad}    <inertial pos="{fmt(com)}" mass="{CUP_MASS}" fullinertia="{fmt([cup_I[0,0], cup_I[1,1], cup_I[2,2], cup_I[0,1], cup_I[0,2], cup_I[1,2]])}"/>')
        w(f'{pad}    <geom class="visual" mesh="cup" rgba="0.15 0.45 0.85 1"/>')
        for i, (kind, g) in enumerate(col_geoms):
            if kind == "prim":
                typ, size, pos, quat = g
                w(f'{pad}    <geom class="cup_col" name="cup_col{i}" type="{typ}" size="{fmt(size)}" pos="{fmt(pos)}" quat="{fmt(quat)}"/>')
            else:
                w(f'{pad}    <geom class="cup_col" name="cup_col{i}" type="mesh" mesh="cup_part_{g.stem}"/>')
        # cup_center = where a median ball settles; cup_rim = top of the bowl
        w(f'{pad}    <site name="cup_center" pos="0 0 {ball_rest_z:.4f}" size="0.004" rgba="0 1 0 1"/>')
        w(f'{pad}    <site name="cup_rim" pos="0 0 {rim_z:.4f}" size="0.004" rgba="1 0 0 1"/>')
        w(f'{pad}  </body>')
        w(f'{pad}</body>')

    w('    <body name="base_link" childclass="nero">')
    emit_link("base_link", 6)
    w('    </body>')
    w('  </worldbody>')
    w('  <actuator>')
    for j, kp, fr in zip([j for j in joints if j["type"] == "revolute"], JOINT_KP, JOINT_FORCE):
        lo, hi = j["range"]
        w(f'    <position name="{j["name"]}" joint="{j["name"]}" kp="{kp}" dampratio="1" ctrlrange="{lo:.6g} {hi:.6g}" forcerange="{-fr} {fr}"/>')
    w('  </actuator>')
    w('  <custom>')
    w(f'    <numeric name="joint_max_vel" data="{fmt(JOINT_MAX_VEL)}"/>')
    w(f'    <numeric name="ball_radius" data="{BALL_DIAMETER/2}"/>')
    w('  </custom>')
    w('</mujoco>')
    (OUT / f"nero_catcher_{CATCHER}.xml").write_text("\n".join(L) + "\n", encoding="utf-8")

    scene = f"""<mujoco model="nero_catch_scene">
  <include file="nero_catcher_{CATCHER}.xml"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.27 0.3" rgb2="0.3 0.32 0.35" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="8 8 0.05" material="grid" contype="{WORLD_CT}" conaffinity="{WORLD_CA}"/>
    <body name="ball" pos="0 0 1.2">
      <freejoint name="ball"/>
      <geom name="ball" type="sphere" size="{BALL_DIAMETER/2}" mass="{BALL_MASS}" rgba="0.8 0.95 0.2 1"
            contype="{BALL_CT}" conaffinity="{BALL_CA}" solref="{BALL_SOLREF}" friction="0.8 0.01 0.001"/>
    </body>
    <camera name="side" pos="1.6 -1.6 1.0" xyaxes="0.707 0.707 0 -0.25 0.25 0.93"/>
  </worldbody>
</mujoco>
"""
    (OUT / f"scene_{CATCHER}.xml").write_text(scene, encoding="utf-8")
    if CATCHER == "v2":   # default scene used by the preview scripts
        (OUT / "scene.xml").write_text(scene, encoding="utf-8")
    print(f"wrote {OUT / f'scene_{CATCHER}.xml'}  (catcher {CATCHER})")
    print(f"catcher: {len(col_geoms)} collision pieces, COM {fmt(com, 3)} m, mass {CUP_MASS} kg")
    print(f"ball rests with centre at z={ball_rest_z*1000:.1f} mm; bowl rim at z={rim_z*1000:.1f} mm")


if __name__ == "__main__":
    import sys
    for c in (sys.argv[1:] or list(CATCHERS)):
        build(c)
