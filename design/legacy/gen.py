"""Parametric catcher generator: axisymmetric bowl (+ optional inward lip) + hood sector on +x (+ optional roof).

Catcher frame (same as models/build_model.py): z = bowl axis, mount face at z=0 on the flange boss, +x = hood side,
the opening faces -x (toward the thrower).  All lengths in mm in the parameter dict, metres in the outputs.

  design -> collision tiles (thin boxes laid analytically on the surfaces; ~150-250 primitives, MJX friendly)
         -> cup_center (where a median ball rests) / cup_rim sites
         -> MJCF (arm from models/nero_catcher_v3.xml with the cup body swapped) written under design/legacy/gen/
         -> STL (overlapping watertight solids: bowl+base, lip sector, hood sector, roof) for CAD reference
"""
from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models"))
from build_model import fmt, mat_to_quat  # noqa: E402  (pure helpers; build_model has no side effects on import)

OUT = Path(__file__).resolve().parent / "gen"
BALL_R = 0.0335          # median tennis ball radius (m)
WALL_T = 0.0025          # printed wall (mass estimate)
TILE_T = 0.003           # collision tile thickness (behind the inner surface)
Z_FLOOR = 0.020          # inner floor height (top of the mount boss, like v2/v3)
TILE_LEN = 0.014         # target tile edge length
BASE_VOL_CM3 = 20.0      # mount boss volume (approx., same for all designs)
DENSITY = (0.65, 0.84)   # g/cm^3 effective printed density: v2 (110 g / 169 cm3) .. v3 (120 g / 143 cm3)

# parameter box for the optimiser: name: (lo, hi)   [mm or deg]
BOUNDS = dict(
    z_rim=(60, 150),       # bowl rim height (inner)
    r_mouth=(36, 75),      # rim inner radius
    r_floor=(8, 34),       # inner radius where the wall meets the floor (z = 20 mm)
    belly_h=(0.15, 0.9),   # height (fraction of bowl depth) of the profile's Bezier control point
    belly_r=(15, 90),      # radius of that control point (>r_mouth -> re-entrant / rounded bowl, small -> cone/flare)
    lip=(0, 18),           # inward horizontal lip at the rim (outside the hood sector)
    hood_h=(0, 130),       # hood height above the rim
    hood_wrap=(60, 300),   # hood angular extent, centred on +x (deg)
    hood_lean=(-50, 40),   # hood top radius minus r_mouth (negative = leans over the bowl)
    hood_bulge=(-20, 60),  # radial offset of the hood's mid-height Bezier control point (+ = bulges outward)
    roof=(0, 50),          # roof: horizontal inward ledge at the hood top, within the hood sector
)
NAMES = list(BOUNDS)


def from_unit(u):
    u = np.clip(np.asarray(u, float), 0, 1)
    return {k: lo + ui * (hi - lo) for (k, (lo, hi)), ui in zip(BOUNDS.items(), u)}


def to_unit(p):
    return np.array([(p[k] - lo) / (hi - lo) for k, (lo, hi) in BOUNDS.items()])


def repair(p):
    p = dict(p)
    p.setdefault("cap", False)
    p["z_rim"] = max(p["z_rim"], Z_FLOOR * 1000 + 35)
    p["lip"] = max(0.0, min(p["lip"], p["r_mouth"] - 40.0))         # mouth must pass the ball (+aim slack)
    if p["hood_h"] < 5:
        p["hood_h"], p["roof"] = 0.0, 0.0
    p["roof"] = min(p["roof"], max(0.0, p["r_mouth"] + p["hood_lean"] - 5))
    return p


# ------------------------------------------------------------------ geometry
def bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def bowl_profile(p, n=40):
    """Inner bowl surface (r, z) in metres from the floor corner up to the rim."""
    zr = p["z_rim"] / 1000
    p0 = np.array([p["r_floor"] / 1000, Z_FLOOR])
    p2 = np.array([p["r_mouth"] / 1000, zr])
    p1 = np.array([p["belly_r"] / 1000, Z_FLOOR + p["belly_h"] * (zr - Z_FLOOR)])
    return bezier(p0, p1, p2, n)


def surfaces(p):
    """List of (name, polyline (r,z) m, theta_a, theta_b) surfaces of revolution (sector in rad)."""
    p = repair(p)
    S = [("bowl", bowl_profile(p), -math.pi, math.pi)]
    rm, zr = p["r_mouth"] / 1000, p["z_rim"] / 1000
    half = math.radians(p["hood_wrap"]) / 2 if p["hood_h"] > 0 else 0.0
    if p["lip"] > 0.5:
        L = p["lip"] / 1000
        lip = np.array([[rm, zr], [rm - L, zr - L * math.tan(math.radians(15))]])
        S.append(("lip", lip, half, 2 * math.pi - half))
    if p["hood_h"] > 0:
        rt, zt = rm + p["hood_lean"] / 1000, zr + p["hood_h"] / 1000
        hood = bezier(np.array([rm, zr]), np.array([rm + p.get("hood_bulge", 0.0) / 1000, zr + 0.5 * p["hood_h"] / 1000]),
                      np.array([rt, zt]), 8)
        S.append(("hood", hood, -half, half))
        if p["roof"] > 0.5:
            S.append(("roof", np.array([[rt, zt], [rt - p["roof"] / 1000, zt]]), -half, half))
    return S, p


def rest_and_rim(p):
    S, p = surfaces(p)
    prof = S[0][1]
    pts = np.vstack([np.column_stack([np.linspace(0, prof[0, 0], 20), np.full(20, Z_FLOOR)]), bowl_profile(p, 400)])
    for zc in np.arange(Z_FLOOR, 0.3, 0.0002):
        if np.all(np.hypot(pts[:, 0], pts[:, 1] - zc) >= BALL_R - 1e-5):
            return zc, p["z_rim"] / 1000
    return None, p["z_rim"] / 1000


def ring_tiles(poly, ta, tb, t=TILE_T):
    tiles = []
    span = tb - ta
    for (r0, z0), (r1, z1) in zip(poly[:-1], poly[1:]):
        pass
    # resample the polyline into ~TILE_LEN pieces
    seg = np.hypot(*np.diff(poly, axis=0).T); s = np.concatenate([[0], np.cumsum(seg)])
    m = max(1, int(math.ceil(s[-1] / TILE_LEN)))
    sp = np.linspace(0, s[-1], m + 1)
    P = np.column_stack([np.interp(sp, s, poly[:, 0]), np.interp(sp, s, poly[:, 1])])
    for (r0, z0), (r1, z1) in zip(P[:-1], P[1:]):
        dr, dz = r1 - r0, z1 - z0
        L = math.hypot(dr, dz)
        d = np.array([dr, dz]) / L
        nrm = np.array([-dz, dr]) / L
        rm, zm = (r0 + r1) / 2, (z0 + z1) / 2
        n = max(2, int(math.ceil(span * max(rm, 0.005) / TILE_LEN)))
        width = 2 * (max(rm, 0.004) + t) * math.tan(span / (2 * n)) * 1.12
        for k in range(n):
            phi = ta + (k + 0.5) * span / n
            er, et, ez = np.array([math.cos(phi), math.sin(phi), 0]), np.array([-math.sin(phi), math.cos(phi), 0]), np.array([0, 0, 1.0])
            x, y, zax = -et, d[0] * er + d[1] * ez, nrm[0] * er + nrm[1] * ez
            c = rm * er + zm * ez - zax * (t / 2)
            tiles.append(("box", [width / 2, L / 2 * 1.06, t / 2], c, mat_to_quat(np.column_stack([x, y, zax]))))
    return tiles


def collision(p):
    """[(name, type, size, pos, quat)] for the cup body."""
    S, p = surfaces(p)
    out = []
    for name, poly, ta, tb in S:
        for i, g in enumerate(ring_tiles(poly, ta, tb)):
            out.append((f"cup_col_{name}{i}",) + g)
    rf = S[0][1][0, 0]
    out.append(("cup_col_floor", "cylinder", [rf + 0.003, 0.0025], np.array([0, 0, Z_FLOOR - 0.0025]), np.array([1.0, 0, 0, 0])))
    if p.get("cap") and p["hood_h"] > 0:
        rt, zt = (p["r_mouth"] + p["hood_lean"]) / 1000, (p["z_rim"] + p["hood_h"]) / 1000
        out.append(("cup_col_cap", "cylinder", [rt + 0.002, 0.0015], np.array([0, 0, zt + 0.0015]), np.array([1.0, 0, 0, 0])))
    return out, p


def volume_cm3(p):
    S, p = surfaces(p)
    v = BASE_VOL_CM3 * 1e-6
    for name, poly, ta, tb in S:
        seg = np.hypot(*np.diff(poly, axis=0).T); rmid = (poly[:-1, 0] + poly[1:, 0]) / 2
        v += np.sum(seg * WALL_T * (tb - ta) * (rmid + WALL_T / 2))
    v += math.pi * (S[0][1][0, 0]) ** 2 * 0.003
    if p.get("cap") and p["hood_h"] > 0:
        v += math.pi * ((p["r_mouth"] + p["hood_lean"]) / 1000) ** 2 * WALL_T
    return v * 1e6


def mass_g(p):
    """(low, high) estimate: effective density range of v2/v3 prints applied to the generated wall volume."""
    v = volume_cm3(p)
    return v * DENSITY[0], v * DENSITY[1]


def mass_cal_g(p):
    """Calibrated: generated volume scaled so that the v3-like parameter set gives v3's printed 120 g."""
    return 120.0 * volume_cm3(p) / volume_cm3(V3_LIKE)


def inertial(geoms, mass):
    """Area-weighted point masses at tile centres + the boss; good enough for a light part."""
    pts, w = [np.array([0, 0, 0.01])], [BASE_VOL_CM3 * 1e-6 / (TILE_T)]
    for name, typ, size, pos, quat in geoms:
        pts.append(np.asarray(pos)); w.append(4 * size[0] * size[1] if typ == "box" else math.pi * size[0] ** 2)
    pts, w = np.array(pts), np.array(w); w = w / w.sum() * mass
    com = (w[:, None] * pts).sum(0); d = pts - com
    I = np.zeros((3, 3))
    for wi, di in zip(w, d):
        I += wi * (di @ di * np.eye(3) - np.outer(di, di))
    I += np.eye(3) * 1e-7
    return com, I


# ------------------------------------------------------------------ MJCF
TEMPLATE = ROOT / "models" / "nero_catcher_v3.xml"
SCENE_TEMPLATE = ROOT / "models" / "scene_v3.xml"


def write_mjcf(p, name, stl_path=None, mass_kg=None, deform=None):
    geoms, p = collision(p)
    if deform is not None:                                 # free-form layer (design/legacy/ffd.py): re-laid tiles
        geoms = deform(geoms)
    rest, rim = rest_and_rim(p)
    if mass_kg is None:
        mass_kg = mass_cal_g(p) / 1000 + 0.008            # calibrated print mass + screws/inserts
    com, I = inertial(geoms, mass_kg)
    txt = TEMPLATE.read_text()
    assets = ROOT / "models" / "assets"                   # mesh paths relative to the scene, so it works on any machine
    txt = txt.replace('meshdir="assets"', f'meshdir="{Path(os.path.relpath(assets, OUT)).as_posix()}"')
    if stl_path is not None:
        txt = txt.replace('<mesh name="cup" file="catcher/cup_v3.stl"/>', f'<mesh name="cup" file="{Path(os.path.relpath(Path(stl_path).resolve(), assets)).as_posix()}"/>')
    else:
        txt = txt.replace('    <mesh name="cup" file="catcher/cup_v3.stl"/>\n', '')
    m = re.search(r'( *)<body name="cup" pos="0 0 0.01" gravcomp="1">\n(.*?)\n.*?name="cup_rim".*?\n', txt, re.S)
    pad = m.group(1) + "  "
    L = [f'{m.group(1)}<body name="cup" pos="0 0 0.01" gravcomp="1">',
         f'{pad}<inertial pos="{fmt(com)}" mass="{mass_kg:.4f}" fullinertia="{fmt([I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]])}"/>']
    if stl_path is not None:
        L.append(f'{pad}<geom class="visual" mesh="cup" rgba="0.15 0.45 0.85 1"/>')
    for gname, typ, size, pos, quat in geoms:
        L.append(f'{pad}<geom class="cup_col" name="{gname}" type="{typ}" size="{fmt(size)}" pos="{fmt(pos)}" quat="{fmt(quat)}"/>')
    L.append(f'{pad}<site name="cup_center" pos="0 0 {rest:.4f}" size="0.004" rgba="0 1 0 1"/>')
    L.append(f'{pad}<site name="cup_rim" pos="0 0 {rim:.4f}" size="0.004" rgba="1 0 0 1"/>')
    txt = txt[:m.start()] + "\n".join(L) + "\n" + txt[m.end():]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"nero_catcher_{name}.xml").write_text(txt, encoding="utf-8")
    scene = SCENE_TEMPLATE.read_text().replace("nero_catcher_v3.xml", f"nero_catcher_{name}.xml")
    (OUT / f"scene_{name}.xml").write_text(scene, encoding="utf-8")
    return OUT / f"scene_{name}.xml", dict(rest_mm=rest * 1000, rim_mm=rim * 1000, n_geoms=len(geoms),
                                           mass_g=round(mass_cal_g(p), 1), vol_cm3=round(volume_cm3(p), 1))


# ------------------------------------------------------------------ STL
def _outer(poly, t):
    """Outer skin of a wall of thickness t on the far side of `poly` from the ball (same normal as ring_tiles)."""
    d = np.gradient(poly, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.column_stack([-d[:, 1], d[:, 0]])
    return poly - nrm * t


def sweep_wall(P, Q, ta, tb, sections):
    """Closed solid from sweeping the strip between polylines P (ball side) and Q (outer) about z over [ta, tb]."""
    import trimesh
    full = abs((tb - ta) - 2 * math.pi) < 1e-9
    na = sections if full else sections + 1
    th = ta + (tb - ta) * np.arange(na) / (sections if full else sections)
    m = len(P)
    ring = np.vstack([P, Q])                                     # 2m profile points: 0..m-1 inner, m..2m-1 outer
    V = np.array([[r * math.cos(a), r * math.sin(a), z] for a in th for r, z in ring])
    idx = lambda k, i: (k % na) * 2 * m + i
    F = []
    loop = list(range(m)) + list(range(2 * m - 1, m - 1, -1))   # closed cross-section loop: P forward, Q backward
    nk = na if full else na - 1
    for k in range(nk):
        for a, b in zip(loop, loop[1:] + loop[:1]):
            F += [[idx(k, a), idx(k + 1, a), idx(k + 1, b)], [idx(k, a), idx(k + 1, b), idx(k, b)]]
    if not full:                                                 # end caps: strip triangulation of the wall section
        for k, flip in ((0, False), (na - 1, True)):
            for i in range(m - 1):
                tri = [[idx(k, i), idx(k, i + 1), idx(k, m + i + 1)], [idx(k, i), idx(k, m + i + 1), idx(k, m + i)]]
                F += [t[::-1] if flip else t for t in tri]
    mesh = trimesh.Trimesh(V, np.array(F), process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def write_stl(p, path, sections=120):
    import trimesh
    S, p = surfaces(p)
    parts = []
    for name, poly, ta, tb in S:
        poly = np.asarray(poly)
        if len(poly) == 2:                                       # straight piece: densify a little
            poly = np.column_stack([np.linspace(poly[0, 0], poly[1, 0], 6), np.linspace(poly[0, 1], poly[1, 1], 6)])
        n = sections if name == "bowl" else max(4, int(sections * (tb - ta) / (2 * math.pi)))
        parts.append(sweep_wall(poly, _outer(poly, WALL_T), ta, tb, n))
    rf = S[0][1][0, 0]
    parts.append(trimesh.creation.cylinder(radius=rf + WALL_T, height=0.003, sections=sections,
                                           transform=trimesh.transformations.translation_matrix([0, 0, Z_FLOOR - 0.0015])))
    parts.append(trimesh.creation.cylinder(radius=0.0195, height=Z_FLOOR - 0.001, sections=sections,     # mount boss (placeholder)
                                           transform=trimesh.transformations.translation_matrix([0, 0, (Z_FLOOR - 0.001) / 2])))
    if p.get("cap") and p["hood_h"] > 0:
        rt, zt = (p["r_mouth"] + p["hood_lean"]) / 1000, (p["z_rim"] + p["hood_h"]) / 1000
        parts.append(trimesh.creation.cylinder(radius=rt + WALL_T, height=WALL_T, sections=sections,
                                               transform=trimesh.transformations.translation_matrix([0, 0, zt + WALL_T / 2])))
    mesh = trimesh.util.concatenate(parts)
    mesh.export(path)
    return mesh, parts


# reference parameter sets
V3_LIKE = dict(z_rim=108, r_mouth=37, r_floor=21, belly_h=0.47, belly_r=37, lip=0, hood_h=95, hood_wrap=180,
               hood_lean=8, hood_bulge=8, roof=0, cap=True)          # cone to r37 @ ~62 mm, straight to rim, half hood, full roof cap
V2_LIKE = dict(z_rim=86, r_mouth=53, r_floor=21, belly_h=0.3, belly_r=30, lip=0, hood_h=77, hood_wrap=140,
               hood_lean=-50, hood_bulge=50, roof=0)

if __name__ == "__main__":
    for nm, p in [("v3like", V3_LIKE), ("v2like", V2_LIKE)]:
        sc, info = write_mjcf(p, nm)
        print(nm, sc, info)
