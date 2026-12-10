r"""
Parametric HOODED tennis-ball catcher (CadQuery), based on your current part.

With the default parameters this rebuilds your current design
("Catcher attachment - Part 1"): a 208 mm tall funnel-and-hood body with a
side window, 3 mm wall, and a 39 mm hub with a D-flat and cross pin holes.

The body is NOT a revolve. It is lofted through ~40 horizontal cross-sections,
and each cross-section can differ front/back/side, so the shape can do things
Onshape's revolve can't:
  - hood deeper at the back than the front (or the reverse)
  - hood wider side-to-side than front-to-back
  - hood leaning forward over the opening like a visor
  - squarer cross-sections (more catching area for the same width)
  - curved sill / arched top edge on the opening

The side profile (the shape a revolve would give) is built from named control
points, with fillets at the corners:

      z = total_height     .-~~~-.        dome (dome_exponent sets how flat)
                         /         \
      belly_at          |    hood   |     widest point (belly_radius)
                        |           |  <- opening top (opening_top_at)
      waist_at           \         /   <- opening sill (opening_sill_at)
                          |       |       upper funnel
      funnel_top_at        \     /        lower funnel cone
      hub_height            |___|         hub + pin holes
      z = 0                 |___|

Heights of the control points are FRACTIONS of total_height, so changing
total_height stretches the whole body in proportion. The hub is in absolute mm.

Every run writes:
  <name>.step  - open in Onshape / Fusion / any CAD
  <name>.stl   - mesh for MuJoCo / Isaac / printing
  <name>.json  - mass properties (SI units) + catch metrics + all parameters

Catch metrics (in the .json and printed):
  opening_area_mm2      window area as seen by an incoming ball
  capture_area_mm2      area the ball CENTRE can pass through (opening shrunk by
                        the ball radius); this is the number that sets P(enter)
  p_enter               chance a ball aimed at the centre of the opening gets in
                        cleanly (touches no edge), for a Gaussian aim error of
                        sigma_mm (set below). A lower bound.
  p_enter_upper         same, counting any ball whose centre is inside the
                        opening (at least half the ball gets in). An upper bound;
                        edge hits in between are decided by the simulation.
  throat_depth_mm       room behind the opening plane (>= 67 mm: the whole ball
                        fits behind it)
  ball_seat_z_mm        where the ball comes to rest in the funnel
                        (metrics assume the ball travels straight into the
                        opening, i.e. the arm points the opening at the ball)
  sill_above_ball_mm    how far the sill sits above a resting ball (retention)

Usage:
  python hooded_catcher.py                          # rebuild your current part
  python hooded_catcher.py --hood_back_scale 1.15 --hood_lean -10
  python hooded_catcher.py --target_opening_area 10000   # solve opening_top_at for an area
  python hooded_catcher.py --metrics_only --belly_radius 60   # numbers only, no CAD
  python hooded_catcher.py --help                   # every parameter

From an optimizer:
  from hooded_catcher import Params, make_catcher, catch_metrics
  m = catch_metrics(Params(belly_radius=60))         # fast, no CAD (~0.4 s)
  shape, props = make_catcher(Params(belly_radius=60))  # full solid (~seconds)

All lengths in mm, angles in degrees.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, fields

import numpy as np

BALL_RADIUS = 33.5  # mm, tennis ball


@dataclass
class Params:
    # --- overall -----------------------------------------------------------
    total_height: float = 208.0     # base of hub to top of dome
    wall: float = 3.0               # wall thickness (normal to the surface)

    # --- side profile: heights as fractions of total_height -----------------
    funnel_top_at: float = 0.298    # top of the lower (steep) cone  (~62 mm)
    waist_at: float = 0.495         # top of the upper funnel / start of hood (~103 mm)
    belly_at: float = 0.837         # widest point of the hood (~174 mm)

    # --- side profile: outer radii ------------------------------------------
    neck_radius: float = 20.2       # where the funnel leaves the hub
    funnel_top_radius: float = 38.1
    waist_radius: float = 42.6
    belly_radius: float = 55.0
    hood_flare: float = 0.0         # dr/dz leaving the waist; >0 = hood flares out sooner
    dome_exponent: float = 2.4      # 2 = elliptical dome, >2 flatter/boxier, <2 more pointed
    profile_fillet: float = 10.0    # radius used to round the profile corners

    # --- beyond a revolve (1.0 / 0 / 2.0 = your current, axisymmetric part) --
    hood_back_scale: float = 1.0    # hood depth behind the axis (opposite the opening)
    hood_front_scale: float = 1.0   # hood depth toward the opening
    hood_width_scale: float = 1.0   # hood width side-to-side
    hood_lean: float = 0.0          # mm the dome top shifts; negative = over the opening
    hood_squareness: float = 2.0    # cross-section exponent: 2 = round/elliptical, 3-4 = squarer

    # --- opening (window cut toward -x, i.e. the ball travels +x into it) ---
    opening_sill_at: float = 0.51   # fraction of total_height (~106 mm)
    opening_top_at: float = 0.948   # fraction of total_height (~197 mm)
    opening_half_width: float = 60.0  # mm; >= hood half-width means "cut full width"
    opening_cut_x: float = 0.0      # cut plane; 0 = through the axis (half the hood open),
                                    #   >0 removes more (wider), <0 leaves side cheeks
    opening_top_corner: float = 38.0   # corner radius, top of window (seen from the front)
    opening_bottom_corner: float = 3.0 # corner radius, bottom of window
    sill_arch: float = 0.0          # mm the sill rises at the sides (a U-shaped sill)
    top_arch: float = 0.0           # mm the top edge drops at the sides
    opening_yaw: float = 0.0        # rotate the opening about the vertical axis
    edge_round: float = 1.2         # fillet on the cut edges (0 = sharp)

    # --- retaining lip: a horizontal inward ledge ring inside the bowl, below the window ---------
    # The ball drops through the ring's hole into the funnel; the ledge's underside stops it
    # bouncing back out (the trick that makes the parametric optimizer's rigid_1 (design/legacy/) hold 93% of well-aimed balls).
    lip_depth: float = 0.0          # mm the ledge sticks in from the inner wall (0 = no lip)
    lip_at: float = 0.40            # height of the ledge's top face, fraction of total_height

    # --- hub / mount (matches your current part) ---------------------------
    hub_radius: float = 19.5
    hub_height: float = 17.0
    floor_thickness: float = 3.0    # solid floor above the hub
    hub_flat: float = 18.1          # D-flat distance from axis (0 = no flat)
    pin_hole_d: float = 5.2
    pin_hole_z: float = 7.8
    pin_holes: int = 2              # 0, 1, or 2 (a cross)
    pin_hole_angle: float = 45.0    # direction of the first hole from +x

    # --- material / metrics --------------------------------------------------
    density: float = 1240.0         # kg/m^3 (PLA; PETG ~1270, CF-nylon ~1150)
    fill_factor: float = 1.0        # <1 if printed with partial infill
    sigma_mm: float = 25.0          # aim error used for p_enter (from your throw tests)

    # --- resolution -----------------------------------------------------------
    stations: int = 40              # loft cross-sections
    section_points: int = 48        # points per cross-section

    # ------------------------------------------------------------------------
    @property
    def z_funnel_top(self): return self.funnel_top_at * self.total_height
    @property
    def z_waist(self): return self.waist_at * self.total_height
    @property
    def z_belly(self): return self.belly_at * self.total_height
    @property
    def z_sill(self): return self.opening_sill_at * self.total_height
    @property
    def z_top(self): return self.opening_top_at * self.total_height
    @property
    def z_floor(self): return self.hub_height + self.floor_thickness

    def check(self) -> None:
        H = self.total_height
        zs = [self.hub_height, self.z_funnel_top, self.z_waist, self.z_belly, H]
        if any(b <= a + 5 for a, b in zip(zs, zs[1:])):
            raise ValueError(f"control heights must increase by >5 mm: {np.round(zs, 1)}")
        if not (self.z_floor < self.z_sill < self.z_top < H - self.wall):
            raise ValueError("need floor < opening sill < opening top < dome")
        if min(self.neck_radius, self.funnel_top_radius, self.waist_radius,
               self.belly_radius) <= self.wall * 2:
            raise ValueError("a radius is too small for the wall thickness")
        if self.hood_squareness < 1.2:
            raise ValueError("hood_squareness below ~1.2 makes a diamond with sharp corners")
        if self.edge_round >= self.wall / 2:
            raise ValueError("edge_round must be smaller than half the wall")
        if self.lip_depth > 0:
            z = self.lip_at * H
            if not (self.z_floor + self.wall + 5 < z < self.z_sill - self.wall):
                raise ValueError("lip must sit between the floor and the window sill")
            if lip_hole_radius(self) < LIP_MIN_HOLE:
                raise ValueError(f"lip hole too small for the ball (min radius {LIP_MIN_HOLE} mm)")


LIP_MIN_HOLE = 37.5                 # mm: ball radius 33.5 + 4 mm clearance


def lip_rings(p: "Params", m: int = None):
    """Retaining lip at z = lip_at * H: (z, wall ring (m, 2), free-edge ring (m, 2), centre (2,)).
    The wall ring is the inner surface at that height; the free edge is moved lip_depth toward the section centre."""
    z = p.lip_at * p.total_height
    rb, rf, rs = _dir_profiles(p, inner=True)(z)
    n = 2 + (p.hood_squareness - 2) * float(_ramp(p, z))
    cx = float(_lean(p, z))
    x, y = _section_xy(rb, rf, rs, n, cx, m or p.section_points)
    wall = np.c_[x, y]; c = np.array([cx, 0.0])
    d = wall - c; r = np.linalg.norm(d, axis=1, keepdims=True)
    edge = c + d * np.clip(1 - p.lip_depth / r, 0, None)
    return z, wall, edge, c


def lip_hole_radius(p: "Params") -> float:
    z, wall, edge, c = lip_rings(p, 96)
    return float(np.linalg.norm(edge - c, axis=1).min())


# =============================================================================
# 2D side profile
# =============================================================================
def _round_corner(pts: np.ndarray, k: int, radius: float) -> np.ndarray:
    """Replace the corner at index k of a dense polyline with a tangent arc."""
    if radius <= 0:
        return pts
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    u1 = pts[k] - pts[max(k - 3, 0)]; u1 /= np.linalg.norm(u1)
    u2 = pts[min(k + 3, len(pts) - 1)] - pts[k]; u2 /= np.linalg.norm(u2)
    theta = math.acos(np.clip(u1 @ u2, -1, 1))
    if theta < 1e-3:
        return pts
    d = radius * math.tan(theta / 2)
    a, b = pts[k] - u1 * d, pts[k] + u2 * d
    # arc centre: offset from a along the inward normal of u1
    n1 = np.array([-u1[1], u1[0]])
    if n1 @ (u2 - u1) < 0:
        n1 = -n1
    c = a + n1 * radius
    a0, a1 = math.atan2(*(a - c)[::-1]), math.atan2(*(b - c)[::-1])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    arc = np.array([c + radius * np.array([math.cos(a0 + da * t), math.sin(a0 + da * t)])
                    for t in np.linspace(0, 1, 12)])
    keep_before = seg < seg[k] - d
    keep_after = seg > seg[k] + d
    return np.vstack([pts[keep_before], arc, pts[keep_after]])


def outer_profile(p: Params, n: int = 400) -> np.ndarray:
    """Dense (r, z) outer side profile, hub top -> dome apex."""
    P0 = (p.neck_radius, p.hub_height)
    P1 = (p.funnel_top_radius, p.z_funnel_top)
    P2 = (p.waist_radius, p.z_waist)
    line1 = np.linspace(P0, P1, 60)
    line2 = np.linspace(P1, P2, 60)[1:]
    # cubic Hermite waist -> belly, vertical tangent at the belly
    L = p.z_belly - p.z_waist
    u = np.linspace(0, 1, 120)[1:]
    h00, h10, h01 = 2*u**3 - 3*u**2 + 1, u**3 - 2*u**2 + u, -2*u**3 + 3*u**2
    hood = np.c_[h00 * p.waist_radius + h10 * L * p.hood_flare + h01 * p.belly_radius,
                 p.z_waist + u * L]
    # superelliptic dome belly -> apex
    phi = np.linspace(0, math.pi / 2, 160)[1:]
    e = 2.0 / p.dome_exponent
    dome = np.c_[p.belly_radius * np.cos(phi) ** e,
                 p.z_belly + (p.total_height - p.z_belly) * np.sin(phi) ** e]
    pts = np.vstack([line1, line2, hood, dome])
    k1 = len(line1) - 1
    pts = _round_corner(pts, k1, p.profile_fillet)
    k2 = int(np.argmin(np.linalg.norm(pts - np.array(P2), axis=1)))
    pts = _round_corner(pts, k2, p.profile_fillet)
    return pts


def _offset_inward(prof: np.ndarray, t: float) -> np.ndarray:
    """Offset an (r, z) profile inward by t along its normal."""
    d = np.gradient(prof, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    normal_in = np.c_[-d[:, 1], d[:, 0]]           # rotate tangent +90 deg -> inward
    out = prof + normal_in * t
    out[:, 1] = np.maximum.accumulate(out[:, 1])   # keep z monotonic
    out[:, 0] = np.maximum(out[:, 0], 0)
    return out


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# =============================================================================
# 3D cross-sections
# =============================================================================
def _ramp(p: Params, z):
    """0 in the funnel, rising to 1 at the belly: blends in the hood-only shaping."""
    return _smoothstep((np.asarray(z) - p.z_waist) / (p.z_belly - p.z_waist))


def _lean(p: Params, z):
    return p.hood_lean * _smoothstep((np.asarray(z) - p.z_waist) / (p.total_height - p.z_waist))


def _dir_profiles(p: Params, inner: bool):
    """Return functions z -> (r_back, r_front, r_side) for outer or inner surface."""
    base = outer_profile(p)
    out = {}
    for name, k in (("back", p.hood_back_scale), ("front", p.hood_front_scale),
                    ("side", p.hood_width_scale)):
        prof = base.copy()
        prof[:, 0] *= 1 + (k - 1) * _ramp(p, prof[:, 1])
        if inner:
            prof = _offset_inward(prof, p.wall)
        z, idx = np.unique(prof[:, 1], return_index=True)
        out[name] = (z, prof[idx, 0])
    def f(z):
        return tuple(np.interp(z, *out[n]) for n in ("back", "front", "side"))
    f.profiles = out
    return f


def _station_heights(p: Params, z0: float, z1: float, rmin: float) -> np.ndarray:
    """Station z values spaced evenly along the profile's arc length."""
    prof = outer_profile(p)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    zs = np.interp(np.linspace(0, s[-1], 4 * p.stations), s, prof[:, 1])
    zs = zs[(zs >= z0) & (zs <= z1)]
    zs = np.r_[z0, zs[(zs > z0 + 0.3) & (zs < z1 - 0.3)][::4], z1]
    return zs


def _section_xy(rb, rf, rs, n, cx, m):
    th = np.linspace(0, 2 * math.pi, m, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    e = 2.0 / n
    x = cx + np.sign(c) * np.abs(c) ** e * np.where(c > 0, rb, rf)
    y = np.sign(s) * np.abs(s) ** e * rs
    return x, y


def _sections(p: Params, inner: bool):
    f = _dir_profiles(p, inner)
    z_lo = p.z_floor if inner else p.hub_height
    z_apex = p.total_height - (p.wall if inner else 0)
    # stop just below the apex, where the smallest radius is 1.5 mm (tiny flat cap)
    z_hi = z_apex
    for z, r in f.profiles.values():
        dome = z > p.z_belly
        z_hi = min(z_hi, float(np.interp(1.5, r[dome][::-1], z[dome][::-1])))
    out = []
    for z in _station_heights(p, z_lo, z_hi, 1.5):
        rb, rf, rs = f(z)
        n = 2 + (p.hood_squareness - 2) * float(_ramp(p, z))
        x, y = _section_xy(rb, rf, rs, n, float(_lean(p, z)), p.section_points)
        out.append((z, x, y))
    return out


# =============================================================================
# opening window (2D, in the opening's frame: u = sideways, z = up)
# =============================================================================
def window_outline(p: Params, m: int = 240) -> np.ndarray:
    """Closed (u, z) outline of the window, rounded rectangle with arches."""
    W, zb, zt = p.opening_half_width, p.z_sill, p.z_top
    rb = min(p.opening_bottom_corner, W - 1, (zt - zb) / 2 - 1)
    rt = min(p.opening_top_corner, W - 1, (zt - zb) / 2 - 1)
    W0 = W                                    # arch curves are defined over the nominal half width
    def bottom(u): return zb + p.sill_arch * (u / W0) ** 2
    def top(u): return zt - p.top_arch * (u / W0) ** 2
    # If the arches are deep enough for the sill to rise past the top edge, the outline would cross itself (an invalid
    # cutter in CAD). End the window just before the edges meet (3 mm still open) with small corners; arch curves kept.
    arch = p.sill_arch + p.top_arch
    if arch > 0 and (zt - zb) - arch < rb + rt + 1.0:
        W = W * min(1.0, math.sqrt(max((zt - zb) - 3.0, 1.0) / arch))
        rb, rt = min(rb, 1.0), min(rt, 1.0)
    pts = []
    # bottom edge (left -> right), right side, top edge (right -> left), left side
    for u in np.linspace(-W + rb, W - rb, m // 4):
        pts.append((u, bottom(u)))
    cb = (W - rb, bottom(W - rb) + rb)
    for a in np.linspace(-math.pi / 2, 0, 10)[1:]:
        pts.append((cb[0] + rb * math.cos(a), cb[1] + rb * math.sin(a)))
    ct = (W - rt, top(W - rt) - rt)
    for z in np.linspace(cb[1], ct[1], 8)[1:-1]:
        pts.append((W, z))
    for a in np.linspace(0, math.pi / 2, 14):
        pts.append((ct[0] + rt * math.cos(a), ct[1] + rt * math.sin(a)))
    for u in np.linspace(W - rt, -W + rt, m // 4)[1:-1]:
        pts.append((u, top(u)))
    for a in np.linspace(math.pi / 2, math.pi, 14):
        pts.append((-ct[0] + rt * math.cos(a), ct[1] + rt * math.sin(a)))
    for z in np.linspace(ct[1], cb[1], 8)[1:-1]:
        pts.append((-W, z))
    for a in np.linspace(math.pi, 1.5 * math.pi, 10)[:-1]:
        pts.append((-cb[0] + rb * math.cos(a), cb[1] + rb * math.sin(a)))
    pts = np.array(pts)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.3]
    return pts[keep]


# =============================================================================
# catch metrics (fast, no CAD)
# =============================================================================
def catch_metrics(p: Params, grid: float = 0.5) -> dict:
    """Opening/capture area, P(enter), throat depth, ball seat, retention."""
    from matplotlib.path import Path
    from scipy.ndimage import distance_transform_edt

    p.check()
    f_in = _dir_profiles(p, inner=True)
    yaw = math.radians(p.opening_yaw)
    # opening frame: x' points into the catcher (+x is the ball's travel direction,
    # the window is cut on the -x side), u is sideways
    cy, sy = math.cos(yaw), math.sin(yaw)

    zs = np.arange(p.z_floor, p.total_height, grid)
    us = np.arange(-120, 120, grid)
    inside_body = np.zeros((len(zs), len(us)), bool)
    back_depth = np.zeros(len(zs))
    for i, z in enumerate(zs):
        rb, rf, rs = f_in(z)
        if min(rb, rf, rs) < 0.5:
            continue
        n = 2 + (p.hood_squareness - 2) * float(_ramp(p, z))
        x, y = _section_xy(rb, rf, rs, n, float(_lean(p, z)), 360)
        xo, uo = x * cy + y * sy, -x * sy + y * cy          # into opening frame
        # chord of the cavity on the plane x' = opening_cut_x
        sgn = np.sign(xo - p.opening_cut_x)
        cross = np.where(sgn != np.roll(sgn, -1))[0]
        if len(cross) >= 2:
            uc = []
            for j in cross:
                k = (j + 1) % len(xo)
                t = (p.opening_cut_x - xo[j]) / (xo[k] - xo[j])
                uc.append(uo[j] + t * (uo[k] - uo[j]))
            inside_body[i] = (us >= min(uc)) & (us <= max(uc))
        back_depth[i] = xo.max() - p.opening_cut_x

    win = Path(window_outline(p))
    U, Z = np.meshgrid(us, zs)
    inside_win = win.contains_points(np.c_[U.ravel(), Z.ravel()]).reshape(U.shape)
    aperture = inside_body & inside_win
    area = aperture.sum() * grid ** 2

    # ball-centre capture region = aperture eroded by the ball radius
    dist = distance_transform_edt(aperture) * grid
    capture = dist >= BALL_RADIUS
    cap_area = capture.sum() * grid ** 2
    if cap_area > 0:
        uc, zc = U[capture].mean(), Z[capture].mean()
        w = np.exp(-((U - uc) ** 2 + (Z - zc) ** 2) / (2 * p.sigma_mm ** 2))
        norm = grid ** 2 / (2 * math.pi * p.sigma_mm ** 2)
        p_enter = float((w * capture).sum() * norm)
        p_enter_upper = float((w * aperture).sum() * norm)
        largest_ball = 2 * dist.max()
    else:
        uc = zc = float("nan"); p_enter = 0.0; p_enter_upper = 0.0
        largest_ball = 2 * dist.max()

    zmid = 0.5 * (p.z_sill + p.z_top)
    throat = float(np.interp(zmid, zs, back_depth))

    # ball resting in the funnel: lowest z where the inner side radius reaches r_ball
    side_r = np.array([min(f_in(z)) for z in zs])
    seat = float(zs[np.argmax(side_r >= BALL_RADIUS)]) if np.any(side_r >= BALL_RADIUS) else float("nan")
    return {
        "opening_area_mm2": round(area, 0),
        "capture_area_mm2": round(cap_area, 0),
        "capture_equiv_radius_mm": round(math.sqrt(cap_area / math.pi), 1),
        "aim_point_mm": {"u": round(float(uc), 1), "z": round(float(zc), 1)},
        "p_enter": round(p_enter, 3),
        "p_enter_upper": round(p_enter_upper, 3),
        "sigma_mm": p.sigma_mm,
        "largest_ball_through_opening_mm": round(float(largest_ball), 1),
        "throat_depth_mm": round(throat, 1),
        "ball_seat_z_mm": round(seat, 1),
        "sill_above_ball_mm": round(p.z_sill - (seat + BALL_RADIUS), 1),
        "max_outer_width_mm": round(2 * p.belly_radius * max(p.hood_width_scale, 1), 1),
    }


def fit_opening_area(p: Params, target_mm2: float, knob: str = "opening_top_at",
                     lo: float | None = None, hi: float | None = None) -> Params:
    """Return a copy of p with `knob` adjusted (bisection) so the opening area
    hits target_mm2. Knobs: opening_top_at, opening_sill_at, opening_half_width."""
    from dataclasses import replace
    bounds = {"opening_top_at": (p.opening_sill_at + 0.05, 1 - (p.wall + 2) / p.total_height),
              "opening_sill_at": (p.z_floor / p.total_height + 0.02, p.opening_top_at - 0.05),
              "opening_half_width": (BALL_RADIUS + 2, 150.0)}[knob]
    lo = bounds[0] if lo is None else lo
    hi = bounds[1] if hi is None else hi
    sign = -1 if knob == "opening_sill_at" else 1      # raising the sill shrinks the area
    area = lambda v: catch_metrics(replace(p, **{knob: v}))["opening_area_mm2"]
    if not (min(area(lo), area(hi)) <= target_mm2 <= max(area(lo), area(hi))):
        raise ValueError(f"target {target_mm2:.0f} mm² not reachable by {knob} "
                         f"(range {area(lo):.0f}-{area(hi):.0f} mm²)")
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if sign * (area(mid) - target_mm2) < 0:
            lo = mid
        else:
            hi = mid
    return replace(p, **{knob: 0.5 * (lo + hi)})


# =============================================================================
# CAD
# =============================================================================
def _loft(sections, ruled=False):
    import cadquery as cq
    wires = []
    for z, x, y in sections:
        pts = [cq.Vector(float(a), float(b), float(z)) for a, b in zip(x, y)]
        wires.append(cq.Wire.assembleEdges([cq.Edge.makeSpline(pts, periodic=True)]))
    return cq.Solid.makeLoft(wires, ruled=ruled)


def _safe_loft(sections, label):
    """Smooth loft, unless OCC's smooth surface folds over between sections (seen on some optimizer designs: the
    solid comes out inside-out / with the wrong volume). Then fall back to a ruled loft (straight between the
    dense sections), which agrees with the smooth one to ~0.2% when both are valid."""
    smooth, ruled = _loft(sections), _loft(sections, ruled=True)
    vs, vr = smooth.Volume(), ruled.Volume()
    if vs <= 0 or abs(vs - vr) > 0.02 * abs(vr):
        print(f"  (smooth {label} loft folded over: volume {vs/1e3:.0f} vs {vr/1e3:.0f} cm3 ruled - using ruled loft)")
        return ruled
    return smooth


def _round_window_edges(p: Params, body):
    """Fillet the window edges. OCC sometimes builds an invalid solid when all
    edges are filleted together, so every result is validated and, if needed,
    the edges are done in two passes (window outline loops, then the cut-plane
    edges). If nothing works the edges are left sharp - round them in CAD."""
    import cadquery as cq
    yaw = math.radians(p.opening_yaw)
    d = cq.Vector(-math.cos(yaw), -math.sin(yaw), 0)    # direction the window faces

    def select(solid, where):
        out = []
        for e in solid.Edges():
            c = e.Center()
            ahead = c.dot(d) + p.opening_cut_x          # mm in front of the cut plane
            if p.z_sill - 2 < c.z < p.z_top + 2 and ahead > -0.5 and where(ahead, e):
                out.append(e)
        return out

    def try_fillet(solid, edges):
        if not edges:
            return solid
        try:
            f = solid.fillet(p.edge_round, edges)
            return f if f.isValid() else None
        except Exception:  # noqa: BLE001
            return None

    solid = body.val()
    for where in (lambda a, e: True, lambda a, e: e.Length() > 10):
        f = try_fillet(solid, select(solid, where))
        if f is not None:
            return cq.Workplane("XY").add(f)
    f = try_fillet(solid, select(solid, lambda a, e: a > 1))
    if f is not None:
        g = try_fillet(f, select(f, lambda a, e: a <= 1 and e.Length() > 10))
        if g is not None:
            return cq.Workplane("XY").add(g)
        print("  (edge_round: only the window outline was rounded)")
        return cq.Workplane("XY").add(f)
    print("  (edge_round skipped: OCC fillet failed, edges left sharp)")
    return body


# Set False if a design runs out of memory in OCC face merging (Workplane.cut clean step); geometry is identical,
# the STEP just keeps more faces.
CLEAN_CUTS = True


def build(p: Params):
    import cadquery as cq
    p.check()
    outer = _safe_loft(_sections(p, inner=False), "outer")
    inner = _safe_loft(_sections(p, inner=True), "inner")
    hub = cq.Solid.makeCylinder(p.hub_radius, p.hub_height + 0.5)
    body = cq.Workplane("XY").add(outer.fuse(hub).cut(inner).clean())

    if p.lip_depth > 0:   # retaining ledge: flat ring, top face at lip_at, one wall thick, fused into the wall
        z, wall, edge, c = lip_rings(p, 96)
        d = wall - c
        wall_out = c + d * (1 + 0.6 * p.wall / np.linalg.norm(d, axis=1, keepdims=True))   # reach into the wall

        def ring(xy):
            return cq.Wire.assembleEdges([cq.Edge.makeSpline([cq.Vector(float(a), float(b), z) for a, b in xy],
                                                             periodic=True)])
        face = cq.Face.makeFromWires(ring(wall_out), [ring(edge)])
        lip = cq.Solid.extrudeLinear(face, cq.Vector(0, 0, -p.wall)).intersect(outer)   # never poke through the skin
        body = body.union(cq.Workplane("XY").add(lip))

    # window: outline in the plane x = opening_cut_x, extruded toward -x
    win = window_outline(p)
    pts = [cq.Vector(p.opening_cut_x, float(u), float(z)) for u, z in win]
    wire = cq.Wire.assembleEdges([cq.Edge.makeSpline(pts, periodic=True)])
    cutter = cq.Solid.extrudeLinear(cq.Face.makeFromWires(wire), cq.Vector(-300, 0, 0))
    cutter = cutter.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), p.opening_yaw)
    body = body.cut(cq.Workplane("XY").add(cutter), clean=CLEAN_CUTS)

    # A deep window can cut the dome's top off as a separate 'lid' (when the hood's back is inside the cut plane).
    # It would fall off the print, so keep only the main solid.
    solids = body.val().Solids()
    if len(solids) > 1:
        solids = sorted(solids, key=lambda s: -s.Volume())
        print(f"  (window cut leaves {len(solids) - 1} loose piece(s), {sum(s.Volume() for s in solids[1:]) / 1e3:.1f} cm3: removed)")
        body = cq.Workplane("XY").add(solids[0])

    if p.edge_round > 0:
        body = _round_window_edges(p, body)

    # hub details
    if p.hub_flat > 0:
        box = cq.Solid.makeBox(50, 100, p.hub_height + 0.2, cq.Vector(p.hub_flat, -50, -0.1))
        body = body.cut(cq.Workplane("XY").add(box), clean=CLEAN_CUTS)
    for k in range(p.pin_holes):
        a = math.radians(p.pin_hole_angle + 90 * k)
        dirn = cq.Vector(math.cos(a), math.sin(a), 0)
        start = cq.Vector(0, 0, p.pin_hole_z) - dirn * 40
        body = body.cut(cq.Workplane("XY").add(
            cq.Solid.makeCylinder(p.pin_hole_d / 2, 80, start, dirn)), clean=CLEAN_CUTS)
    return body


def mass_properties(p: Params, shape) -> dict:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    gp = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.val().wrapped, gp)
    vol = gp.Mass(); com = gp.CentreOfMass(); I = gp.MatrixOfInertia()
    rho = p.density * p.fill_factor
    k = rho * 1e-15
    return {
        "volume_cm3": round(vol / 1000, 2),
        "mass_kg": rho * vol * 1e-9,
        "com_m": [com.X() / 1000, com.Y() / 1000, com.Z() / 1000],
        "inertia_about_com_kgm2": [[I.Value(i, j) * k for j in (1, 2, 3)] for i in (1, 2, 3)],
    }


def make_catcher(p: Params):
    shape = build(p)
    props = mass_properties(p, shape)
    props["metrics"] = catch_metrics(p)
    props["params"] = asdict(p)
    return shape, props


def export(p: Params, name: str) -> dict:
    import cadquery as cq
    shape, props = make_catcher(p)
    cq.exporters.export(shape, f"{name}.step")
    cq.exporters.export(shape, f"{name}.stl", tolerance=0.1, angularTolerance=0.15)
    try:  # close the odd tessellation gap at fillet corners so the mesh is watertight
        import trimesh
        mesh = trimesh.load(f"{name}.stl")
        if not mesh.is_watertight:
            mesh.merge_vertices(digits_vertex=4)
            trimesh.repair.fill_holes(mesh)
            mesh.export(f"{name}.stl")
    except ImportError:
        pass
    with open(f"{name}.json", "w") as fh:
        json.dump(props, fh, indent=2)
    return props


def _cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Params()
    for f in fields(Params):
        ap.add_argument(f"--{f.name}", type=type(getattr(d, f.name)), default=getattr(d, f.name))
    ap.add_argument("--out", default="hooded_catcher")
    ap.add_argument("--metrics_only", action="store_true", help="skip CAD, print metrics")
    ap.add_argument("--target_opening_area", type=float, default=None,
                    help="mm²; adjusts --fit_knob to hit this opening area")
    ap.add_argument("--fit_knob", default="opening_top_at",
                    choices=["opening_top_at", "opening_sill_at", "opening_half_width"])
    args = vars(ap.parse_args())
    out, only = args.pop("out"), args.pop("metrics_only")
    target, knob = args.pop("target_opening_area"), args.pop("fit_knob")
    p = Params(**args)
    if target is not None:
        p = fit_opening_area(p, target, knob)
        print(f"{knob} = {getattr(p, knob):.4f} gives {target:.0f} mm²")
    if only:
        print(json.dumps(catch_metrics(p), indent=2))
        return
    props = export(p, out)
    m = props["metrics"]
    print(f"wrote {out}.step / .stl / .json")
    print(f"mass {props['mass_kg']*1000:.0f} g | opening {m['opening_area_mm2']:.0f} mm² | "
          f"capture {m['capture_area_mm2']:.0f} mm² | P(enter) {m['p_enter']:.2f}-"
          f"{m['p_enter_upper']:.2f} @ sigma {p.sigma_mm:g} mm | throat {m['throat_depth_mm']:.0f} mm")


if __name__ == "__main__":
    _cli()
