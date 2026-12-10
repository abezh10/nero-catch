"""Bridge: design/legacy/hooded_catcher.py Params  ->  MuJoCo collision model (no CAD needed, ~1 s per design).

The inner surface comes straight from hooded_catcher's lofted cross-sections. Every quad between two
neighbouring stations / section points becomes one thin box lying on the inner surface and extending
`wall` outward (so the box IS the wall). The window is cut exactly like hooded_catcher.build(): a quad is
removed when it lies in front of the cut plane (opening frame x' < opening_cut_x) and inside the window
outline; quads straddling the window edge are subdivided (2 levels) so the edge is resolved to ~3 mm.

    from hood_gen import write_scene
    scene, info = write_scene(Params(...), "name")       # design/legacy/gen/scene_<name>.xml

Mass: shell + hub volume, scaled so the default Params (= your printed v3) is 120 g, + 10 g hardware.
cup_center = where a 67 mm ball comes to rest in the funnel; cup_rim = window sill.
"""
from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "design" / "legacy"))
import hooded_catcher as hc  # noqa: E402

OUT = HERE / "gen"
TEMPLATE = ROOT / "models" / "nero_catcher_v3.xml"
SCENE_TEMPLATE = ROOT / "models" / "scene_v3.xml"
BALL_R_MM = 33.5
PRINTED_V3_G = 120.0       # user: printed v3 (default Params) weighs 120 g
HARDWARE_G = 10.0          # bolts / pins


def mat_to_quat(m):
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m))); j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s; q[1 + i] = 0.25 * s; q[1 + j] = (m[j, i] + m[i, j]) / s; q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def fmt(v, nd=6):
    return " ".join(f"{x:.{nd}g}" if abs(x) > 1e-12 else "0" for x in np.ravel(v))


def _removed_fn(p):
    """Vectorised test: is a surface point (mm) inside the window cutter?"""
    win = MPath(hc.window_outline(p))
    yaw = math.radians(p.opening_yaw); cy, sy = math.cos(yaw), math.sin(yaw)

    def removed(P):
        P = np.atleast_2d(P)
        xo = P[:, 0] * cy + P[:, 1] * sy
        uo = -P[:, 0] * sy + P[:, 1] * cy
        return (xo < p.opening_cut_x) & win.contains_points(np.c_[uo, P[:, 2]])
    return removed


def inner_grid(p, stations=18, points=24):
    """(S, M, 3) inner-surface points in mm: S stations (bottom -> top), M points per ring (CCW)."""
    q = replace(p, stations=stations, section_points=points)
    secs = hc._sections(q, inner=True)
    return np.array([np.c_[x, y, np.full_like(x, z)] for z, x, y in secs])


def _tile(a, b, c, d, wall):
    """Box for the (approximately planar) quad a-b-c-d (a->b around the ring CCW, a->d upward)."""
    t1 = ((b - a) + (c - d)) / 2
    t2 = ((d - a) + (c - b)) / 2
    n = np.cross(t1, t2); nn = np.linalg.norm(n)
    if nn < 1e-9 or np.linalg.norm(t1) < 1e-6:
        return None
    n /= nn
    ex = t1 / np.linalg.norm(t1); ey = np.cross(n, ex)
    hx = abs(t1 @ ex) / 2 * 1.10 + 0.3
    hy = max(abs(t2 @ ey), 1e-3) / 2 * 1.10 + 0.3
    c0 = (a + b + c + d) / 4 + n * wall / 2
    return [hx, hy, wall / 2], c0, mat_to_quat(np.column_stack([ex, ey, n])), 4 * hx * hy


def _floating_fn(p, stations=90, points=96):
    """Points of the shell that the window cut has separated from the floor (e.g. a dome 'lid' above the window when the
    hood's back is inside the cut plane). Such a piece would fall off the printed part, so it must not collide."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    G = inner_grid(p, stations, points)
    S, M, _ = G.shape
    keep = ~_removed_fn(p)(G.reshape(-1, 3)).reshape(S, M)
    lab, n = ndimage.label(keep)
    if n <= 1:
        return lambda P: np.zeros(len(np.atleast_2d(P)), bool)
    for i in range(S):                       # the ring wraps around: merge labels across the seam
        a, b = lab[i, 0], lab[i, -1]
        if a and b and a != b:
            lab[lab == b] = a
    main = np.bincount(lab[:3].ravel())[1:].argmax() + 1      # the component holding the bottom rows (floor)
    floating = ((lab != main) & (lab != 0)).ravel()      # label 0 = cut away by the window (already removed)
    tree = cKDTree(G.reshape(-1, 3))
    if not floating[keep.ravel()].any():
        return lambda P: np.zeros(len(np.atleast_2d(P)), bool)
    return lambda P: floating[tree.query(np.atleast_2d(P))[1]]


def collision(p, stations=18, points=24, depth=2):
    """[(name, type, size_m, pos_m, quat)] boxes + floor disc; also returns total inner area (mm^2)."""
    G = inner_grid(p, stations, points)
    cut, floating = _removed_fn(p), _floating_fn(p)

    def removed(P):
        return cut(P) | floating(P)
    S, M, _ = G.shape
    geoms, area = [], 0.0

    def bil(a, b, c, d, u, v):
        return (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d

    def emit(a, b, c, d, lvl):
        nonlocal area
        probe = np.array([a, b, c, d, (a + b + c + d) / 4])
        rm = removed(probe)
        if rm.all():
            return
        if (not rm.any()) or lvl >= depth:
            if lvl >= depth and rm[4]:
                return
            t = _tile(a, b, c, d, p.wall)
            if t is not None:
                size, pos, quat, ar = t
                area += ar
                geoms.append(("box", [s / 1000 for s in size], pos / 1000, quat))
            return
        for (u0, v0) in ((0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)):
            sub = [bil(a, b, c, d, u0 + du, v0 + dv) for du, dv in ((0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5))]
            emit(*sub, lvl + 1)

    for i in range(S - 1):
        for j in range(M):
            k = (j + 1) % M
            emit(G[i, j], G[i, k], G[i + 1, k], G[i + 1, j], 0)
    # retaining lip: one tile per ring segment, from the inner wall to the free edge, extending downward (wall thick)
    if p.lip_depth > 0:
        z, wall, edge, c = hc.lip_rings(p, points)
        W3 = np.c_[wall, np.full(len(wall), z)]; E3 = np.c_[edge, np.full(len(edge), z)]
        for j in range(len(W3)):
            k = (j + 1) % len(W3)
            t = _tile(E3[j], E3[k], W3[k], W3[j], p.wall)       # normal points down -> box hangs below the top face
            if t is not None:
                size, pos, quat, ar = t
                if np.cross(E3[k] - E3[j], W3[j] - E3[j])[2] > 0:   # make sure the box sits below z
                    pos = pos - np.array([0, 0, p.wall])
                area += ar
                geoms.append(("box", [s / 1000 for s in size], pos / 1000, quat))
    # floor disc (inner floor) and a small cap over the apex hole the loft leaves
    r_floor = float(np.linalg.norm(G[0, :, :2], axis=1).max())
    geoms.append(("cylinder", [(r_floor + p.wall) / 1000, 0.0025], np.array([0, 0, (p.z_floor - 2.5) / 1000]),
                  np.array([1.0, 0, 0, 0])))
    top = G[-1].mean(0)
    if not removed(top[None])[0]:
        r_top = float(np.linalg.norm(G[-1, :, :2] - top[:2], axis=1).max())
        geoms.append(("cylinder", [(r_top + p.wall) / 1000, p.wall / 2000], np.array([top[0], top[1], top[2] + p.wall / 2]) / 1000,
                      np.array([1.0, 0, 0, 0])))
    return [(f"cup_col{i}",) + g for i, g in enumerate(geoms)], area


def rest_point_mm(p):
    """Lowest centre height (on the axis) where a 67 mm ball touches no inner surface or the floor."""
    G = inner_grid(p, 60, 72).reshape(-1, 3)
    keep = ~_removed_fn(p)(G)
    P = G[keep]
    if p.lip_depth > 0:   # ledge top and bottom faces
        z, wall, edge, c = hc.lip_rings(p, 72)
        s = np.linspace(0, 1, 6)[:, None, None]
        L = (wall[None] * (1 - s) + edge[None] * s).reshape(-1, 2)
        P = np.vstack([P, np.c_[L, np.full(len(L), z)], np.c_[L, np.full(len(L), z - p.wall)]])
    for zc in np.arange(p.z_floor + BALL_R_MM, p.total_height, 0.25):
        if np.all(np.linalg.norm(P - np.array([0, 0, zc]), axis=1) >= BALL_R_MM - 1e-3):
            return float(zc)
    return float("nan")


def volume_mm3(p, area_mm2):
    return area_mm2 / 1.21 * p.wall + math.pi * p.hub_radius ** 2 * p.hub_height + math.pi * (p.neck_radius ** 2) * p.floor_thickness


_V0 = None


def mass_g(p, area_mm2):
    global _V0
    if _V0 is None:
        d = hc.Params()
        _, a0 = collision(d)
        _V0 = volume_mm3(d, a0)
    return PRINTED_V3_G * volume_mm3(p, area_mm2) / _V0


def inertial(geoms, mass):
    pts, w = [np.array([0, 0, 0.009])], [0.25]
    for name, typ, size, pos, quat in geoms:
        pts.append(np.asarray(pos)); w.append(4 * size[0] * size[1] if typ == "box" else math.pi * size[0] ** 2)
    pts, w = np.array(pts), np.array(w)
    w = w / w.sum() * mass
    com = (w[:, None] * pts).sum(0); d = pts - com
    I = sum(wi * (di @ di * np.eye(3) - np.outer(di, di)) for wi, di in zip(w, d)) + np.eye(3) * 1e-7
    return com, I


def write_scene(p, name, stations=18, points=24, out_dir=OUT, models_dir=None):
    """Write nero_catcher_<name>.xml + scene_<name>.xml. models_dir=ROOT/'models' to install for training."""
    p.check()
    geoms, area = collision(p, stations, points)
    rest = rest_point_mm(p)
    if not np.isfinite(rest):
        raise ValueError("ball does not fit in the funnel")
    m_print = mass_g(p, area)
    mass_kg = (m_print + HARDWARE_G) / 1000
    com, I = inertial(geoms, mass_kg)
    txt = TEMPLATE.read_text()
    dest = Path(models_dir) if models_dir else Path(out_dir)
    if models_dir is None:
        txt = txt.replace('meshdir="assets"', f'meshdir="{Path(os.path.relpath(ROOT / "models" / "assets", dest)).as_posix()}"')
    txt = txt.replace('    <mesh name="cup" file="catcher/cup_v3.stl"/>\n', '')
    m = re.search(r'( *)<body name="cup" pos="0 0 0.01" gravcomp="1">\n(.*?)\n.*?name="cup_rim".*?\n', txt, re.S)
    pad = m.group(1) + "  "
    L = [f'{m.group(1)}<body name="cup" pos="0 0 0.01" gravcomp="1">',
         f'{pad}<inertial pos="{fmt(com)}" mass="{mass_kg:.4f}" fullinertia="{fmt([I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]])}"/>']
    for gname, typ, size, pos, quat in geoms:
        L.append(f'{pad}<geom class="cup_col" name="{gname}" type="{typ}" size="{fmt(size)}" pos="{fmt(pos)}" quat="{fmt(quat)}"/>')
    L.append(f'{pad}<site name="cup_center" pos="0 0 {rest / 1000:.4f}" size="0.004" rgba="0 1 0 1"/>')
    L.append(f'{pad}<site name="cup_rim" pos="0 0 {p.z_sill / 1000:.4f}" size="0.004" rgba="1 0 0 1"/>')
    txt = txt[:m.start()] + "\n".join(L) + "\n" + txt[m.end():]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"nero_catcher_{name}.xml").write_text(txt, encoding="utf-8")
    scene = SCENE_TEMPLATE.read_text().replace("nero_catcher_v3.xml", f"nero_catcher_{name}.xml")
    (dest / f"scene_{name}.xml").write_text(scene, encoding="utf-8")
    return dest / f"scene_{name}.xml", dict(rest_mm=rest, n_geoms=len(geoms), mass_print_g=round(m_print, 1),
                                            mass_total_g=round(m_print + HARDWARE_G, 1), inner_area_cm2=round(area / 100, 1))


if __name__ == "__main__":
    import json
    sc, info = write_scene(hc.Params(), "hood_default")
    print(sc, json.dumps(info))
