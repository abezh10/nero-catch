"""JAX port of design/legacy/ffd.py: radial displacement field over the catcher + per-env re-laid collision tiles.

Used by catch/cam_env.py for shape-conditioned training (each env gets its own catcher shape, same MJX model
structure). Must match design/legacy/ffd.py exactly (checked by scripts/design/shape_field_check.py).
"""
import jax
import jax.numpy as jp
import numpy as np

Z_FLOOR, RAMP, D_MAX = 0.020, 0.012, 0.025
Z_TOP = 0.100                     # field spans cup-frame z = Z_FLOOR .. Z_TOP for every design (fixed)
NT, NZ = 8, 6                     # field grid: theta columns x z rows (48 coefficients)


def _w(u):
    u2, u3 = u * u, u * u * u
    return jp.stack([(1 - u) ** 3, 3 * u3 - 6 * u2 + 4, -3 * u3 + 3 * u2 + 3 * u + 1, u3], axis=-1) / 6.0


def field(coef_m, theta, z, z_top=Z_TOP, z0=Z_FLOOR):
    nt, nz = coef_m.shape
    ut = (theta / (2 * jp.pi)) % 1.0 * nt
    it = jp.floor(ut).astype(jp.int32); ft = ut - it
    uz = jp.clip((z - z0) / jp.maximum(z_top - z0, 1e-6), 0, 1) * (nz - 1)
    iz = jp.clip(jp.floor(uz).astype(jp.int32), 0, nz - 2); fz = uz - iz
    wt, wz = _w(ft), _w(fz)
    d = 0.0
    for a in range(4):
        ci = (it - 1 + a) % nt
        for b in range(4):
            zi = jp.clip(iz - 1 + b, 0, nz - 1)
            d = d + wt[..., a] * wz[..., b] * coef_m[ci, zi]
    ramp = jp.clip((z - z0) / RAMP, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    return jp.clip(d * ramp, -D_MAX, D_MAX)


def fmap(coef_m, X, z_top=Z_TOP):
    r = jp.sqrt(X[0] ** 2 + X[1] ** 2)
    th = jp.arctan2(X[1], X[0])
    d = jp.where(r > 1e-6, field(coef_m, th, X[2], z_top), 0.0)
    s = jp.where(r > 1e-6, (r + d) / jp.maximum(r, 1e-6), 1.0)
    return jp.array([X[0] * s, X[1] * s, X[2]])


def _q2m(q):
    w, x, y, z = q
    return jp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _m2q(m):
    """Rotation matrix -> quaternion (w first), branch-free enough for jit (Shepperd via jp.where)."""
    t = jp.trace(m)
    qs = [jp.array([1 + t, m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]),
          jp.array([m[2, 1] - m[1, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]]),
          jp.array([m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], 1 - m[0, 0] + m[1, 1] - m[2, 2], m[1, 2] + m[2, 1]]),
          jp.array([m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], 1 - m[0, 0] - m[1, 1] + m[2, 2]])]
    k = jp.argmax(jp.array([t, m[0, 0], m[1, 1], m[2, 2]]))
    q = jp.stack(qs)[k]
    q = q / jp.linalg.norm(q)
    return q * jp.where(q[0] < 0, -1.0, 1.0)


def deform_tiles(coef_mm, pos, quat, size, z_top=Z_TOP):
    """pos (n,3), quat (n,4), size (n,3) of box tiles in the cup frame -> deformed (pos, quat, size)."""
    c = coef_mm / 1000.0

    def one(p, q, s):
        R = _q2m(q); ex, ey, ez = R[:, 0], R[:, 1], R[:, 2]
        face = p + ez * s[2]
        f = lambda X: fmap(c, X, z_top)
        F0, jx = jax.jvp(f, (face,), (ex,))
        _, jy = jax.jvp(f, (face,), (ey,))
        sx, sy = jp.linalg.norm(jx), jp.linalg.norm(jy)
        x = jx / sx
        y = jy - (jy @ x) * x; y = y / jp.linalg.norm(y)
        z = jp.cross(x, y)
        flip = z @ ez < 0                     # keep the ball side; flip x too so the frame stays right-handed
        z = jp.where(flip, -z, z); x = jp.where(flip, -x, x)
        Rn = jp.stack([x, y, z], axis=1)
        return F0 - z * s[2], _m2q(Rn), jp.array([s[0] * sx, s[1] * sy, s[2]])
    return jax.vmap(one)(pos, quat, size)


def base_tiles(m, cup_body):
    """Box tiles of the catcher body (compiled MjModel) -> (geom ids, pos, quat, size)."""
    import mujoco
    ids = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == cup_body and m.geom_contype[i] != 0
                    and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX])
    return ids, m.geom_pos[ids].copy(), m.geom_quat[ids].copy(), m.geom_size[ids].copy()
