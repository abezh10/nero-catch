"""Free-form layer over a catcher: a smooth radial displacement field d(theta, z) (cup frame, mm).

Every point moves along the cup-frame radial direction by d(theta, z):  (r, theta, z) -> (r + d, theta, z).
For a fixed (theta, z) every r shifts by the same amount, so the map is one-to-one wherever r + d > 0:
  * surfaces can never cross each other  -> a single solid stays a single solid (buildable by construction)
  * the wall keeps its radial thickness  -> inner and outer skins move together
  * the field is 0 below the floor        -> the mount boss and flange interface are untouched
The field is a uniform cubic B-spline, periodic in theta (n_theta columns, column 0 centred on +x = hood side)
and clamped in z (n_z rows spanning floor .. top of the part). Coefficients in mm.

Collision tiles are re-laid by pushing each tile's ball-side face through the map and using the map's
Jacobian for the new tile axes and edge lengths, so neighbouring tiles keep overlapping (no gaps) and the
tile count / types never change (same MJX model structure for every shape -> shape-conditioned training).

    from ffd import Field, deform_geoms, deform_mesh
"""
from __future__ import annotations

import math

import numpy as np

Z_FLOOR = 0.020        # m, matches gen.Z_FLOOR (field ramps in above it)
RAMP = 0.012           # m, smooth ramp height above the floor
D_MAX = 0.025          # m, |d| limit
Z_TOP = 0.100          # m, field spans z = Z_FLOOR .. Z_TOP (cup frame) for every design (= catch/shape_field.py)


def _bspline_w(u):
    """Uniform cubic B-spline weights for local parameter u in [0, 1) -> 4 weights (i-1, i, i+1, i+2)."""
    u2, u3 = u * u, u * u * u
    return np.stack([(1 - u) ** 3, 3 * u3 - 6 * u2 + 4, -3 * u3 + 3 * u2 + 3 * u + 1, u3], axis=-1) / 6.0


class Field:
    def __init__(self, coef_mm, z_top=Z_TOP, z0=Z_FLOOR):
        self.c = np.asarray(coef_mm, float) / 1000.0          # (n_theta, n_z) metres
        self.nt, self.nz = self.c.shape
        self.z0, self.z_top = z0, z_top

    def __call__(self, theta, z):
        theta, z = np.asarray(theta, float), np.asarray(z, float)
        ut = (theta / (2 * np.pi)) % 1.0 * self.nt                     # periodic: column k centred at theta = 2 pi k / nt
        it = np.floor(ut).astype(int); ft = ut - it
        uz = np.clip((z - self.z0) / max(self.z_top - self.z0, 1e-6), 0, 1) * (self.nz - 1)
        iz = np.clip(np.floor(uz).astype(int), 0, self.nz - 2); fz = uz - iz
        wt, wz = _bspline_w(ft), _bspline_w(fz)
        d = np.zeros(np.broadcast(theta, z).shape)
        for a in range(4):
            ci = (it - 1 + a) % self.nt
            for b in range(4):
                zi = np.clip(iz - 1 + b, 0, self.nz - 1)
                d = d + wt[..., a] * wz[..., b] * self.c[ci, zi]
        ramp = np.clip((z - self.z0) / RAMP, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        return np.clip(d * ramp, -D_MAX, D_MAX)

    def map(self, X):
        """Deform points X (..., 3) in the cup frame."""
        X = np.asarray(X, float)
        r = np.hypot(X[..., 0], X[..., 1])
        th = np.arctan2(X[..., 1], X[..., 0])
        d = self(th, X[..., 2])
        d = np.where(r > 1e-6, d, 0.0)
        s = np.where(r > 1e-6, (r + d) / np.maximum(r, 1e-6), 1.0)
        return np.stack([X[..., 0] * s, X[..., 1] * s, X[..., 2]], axis=-1)

    def min_radius_after(self, X):
        Y = self.map(X)
        r0 = np.hypot(X[..., 0], X[..., 1]); r1 = np.hypot(Y[..., 0], Y[..., 1])
        return float(np.min(np.where(r0 > 0.004, r1, np.inf)))


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q); return q / np.linalg.norm(q)


def deform_geoms(geoms, field: Field, eps=1e-4):
    """geoms: gen.collision() list [(name, type, size, pos, quat)]. Boxes are re-laid; other types kept."""
    out = []
    for name, typ, size, pos, quat in geoms:
        if typ != "box":
            out.append((name, typ, size, pos, quat)); continue
        R = quat_to_mat(np.asarray(quat, float)); ex, ey, ez = R[:, 0], R[:, 1], R[:, 2]
        hx, hy, ht = size
        face = np.asarray(pos, float) + ez * ht            # ball-side face centre (tiles lie behind the surface)
        F0 = field.map(face)
        jx = (field.map(face + ex * eps) - field.map(face - ex * eps)) / (2 * eps)
        jy = (field.map(face + ey * eps) - field.map(face - ey * eps)) / (2 * eps)
        sx, sy = np.linalg.norm(jx), np.linalg.norm(jy)
        x = jx / sx
        y = jy - (jy @ x) * x; y /= np.linalg.norm(y)
        z = np.cross(x, y)
        if z @ ez < 0:                                      # keep the ball side (cannot flip for a 1-1 map)
            z, x = -z, -x                                   # (flip x too: stay right-handed)
        Rn = np.column_stack([x, y, z])
        out.append((name, typ, [hx * sx, hy * sy, ht], F0 - z * ht, mat_to_quat(Rn)))
    return out


def deform_mesh(vertices_m, field: Field):
    return field.map(vertices_m)


def random_coef(rng, n_theta=8, n_z=6, amp_mm=8.0):   # grid = catch/shape_field.py NT x NZ
    return rng.normal(size=(n_theta, n_z)) * amp_mm
