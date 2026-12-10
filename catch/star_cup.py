"""From-scratch catcher shape family ("star cup"): any smooth wall around the cup axis.

Cup frame (as everywhere): z = cup axis, mount face at z = 0, floor at Z_FLOOR, +x = back of the catcher (away from
the thrower), the ball arrives from -x. A design is a 57-number code u in [0, 1]^57:

  R  (8 x 6): wall distance from the axis at 8 angles x 6 heights   [R_LO .. R_HI]   (periodic / clamped B-spline)
  H  (8)    : rim height at 8 angles (cup-frame z)                     [H_LO .. H_HI]   -> tall back = hood, low front
  rf (1)    : floor radius                                             [RF_LO .. RF_HI]

Wall point at angle theta and normalised height s in [0, 1]:  z = Z_FLOOR + s (H(theta) - Z_FLOOR),
r = rf + (R(theta, s) - rf) * ramp(s)  (the wall starts at the floor edge). The wall is one closed sheet around the
axis with a constant thickness behind it, so every design is a single solid on the standard mount; R >= R_LO
(> ball radius) keeps a path for the ball all the way down; inward curl near the rim (R falling with s) = a lip.

Collision model: a fixed grid of NTT x NST box tiles on the wall + one floor cylinder (same MJX model structure for
every design), tile axes from the surface tangents, edges stretched so neighbours overlap. Pure JAX, so the
training env can give every throw its own design; design tools call the same functions on CPU.
"""
import jax
import jax.numpy as jp
import numpy as np

Z_FLOOR = 0.020                 # m (top of the mount boss, as gen.py)
BALL_R = 0.0335
TILE_T = 0.003                  # collision tile thickness (behind the surface)
WALL_T = 0.0025                 # printed wall
R_LO, R_HI = 0.037, 0.090       # wall radius bounds (m): ball (33.5 mm) passes; <= 180 mm wide
H_LO, H_HI = 0.045, 0.200       # rim height bounds (m, cup-frame z)
RF_LO, RF_HI = 0.010, 0.045     # floor radius (m)
NT, NS = 8, 6                   # wall control grid
NTT, NST = 24, 9                # tile grid (216 wall tiles)
RAMP_S = 0.12
N_CODE = NT * NS + NT + 1       # 57
# Optional internal ribs (catcher "star_rib"): NRIB ledges sticking inward from the wall, each = height s, tilt, and
# depth at RIB_NT angles (periodic spline; depth 0 = no rib there). Code = the 57 numbers + NRIB * (2 + RIB_NT).
NRIB, RIB_NT = 2, 4
N_RIB = NRIB * (2 + RIB_NT)     # 12
N_CODE_RIB = N_CODE + N_RIB     # 69
RIB_S_LO, RIB_S_HI = 0.35, 0.95             # rib height on the wall (normalised)
RIB_TILT_LO, RIB_TILT_HI = -0.52, 0.79      # rad; + = inner edge points up (printable upright when >= ~0.79)
RIB_D_MAX = 0.022                           # m, how far a rib sticks out from the wall
RIB_T = 0.003                               # m, printed rib thickness


def split(u):
    u = jp.clip(jp.asarray(u, jp.float32), 0.0, 1.0)
    R = R_LO + u[:NT * NS].reshape(NT, NS) * (R_HI - R_LO)
    H = H_LO + u[NT * NS:NT * NS + NT] * (H_HI - H_LO)
    rf = RF_LO + u[NT * NS + NT] * (RF_HI - RF_LO)
    return R, H, rf


def rib_params(u):
    """-> s (NRIB,), tilt (NRIB,), depth control values (NRIB, RIB_NT) in metres."""
    r = jp.clip(jp.asarray(u, jp.float32)[N_CODE:N_CODE + N_RIB], 0.0, 1.0).reshape(NRIB, 2 + RIB_NT)
    s = RIB_S_LO + r[:, 0] * (RIB_S_HI - RIB_S_LO)
    tilt = RIB_TILT_LO + r[:, 1] * (RIB_TILT_HI - RIB_TILT_LO)
    return s, tilt, r[:, 2:] * RIB_D_MAX


def has_ribs(u):
    return jp.asarray(u).shape[-1] >= N_CODE_RIB


def n_tiles(ribs):
    return NTT * NST + (NRIB * NTT if ribs else 0)


def _frame(u, t, s):
    """Surface point, tangent lengths and right-handed frame (x along -theta, y up the wall, n inward)."""
    f = lambda tt, sv: surface(u, tt, sv)
    P, Tt = jax.jvp(lambda tt: f(tt, s), (t,), (jp.float32(1.0),))
    _, Ts = jax.jvp(lambda sv: f(t, sv), (s,), (jp.float32(1.0),))
    x = -Tt / jp.linalg.norm(Tt)
    y = Ts - (Ts @ x) * x; y = y / jp.linalg.norm(y)
    n = jp.cross(x, y)
    return P, Tt, Ts, x, y, n


def rib_depth(u, theta):
    """(NRIB, ...) rib depth at angle(s) theta."""
    _, _, dc = rib_params(u)
    return jp.stack([jp.maximum(_per(dc[k], theta), 0.0) for k in range(NRIB)])


def rib_tiles(u):
    """Box per rib per tile column: the ledge plate (thickness RIB_T), rooted 1 mm inside the wall."""
    s_r, tilt, _ = rib_params(u)
    dth = 2 * jp.pi / NTT
    th = (jp.arange(NTT) + 0.5) * dth
    dep = rib_depth(u, th)                                # (NRIB, NTT)

    def one(t, s, a, d):
        P, Tt, _, x, y, n = _frame(u, t, s)
        n2 = jp.cos(a) * n + jp.sin(a) * y               # plate direction (tilted about x)
        y2 = jp.cross(n2, x)                             # (x, y2, n2) right-handed
        L = d + 0.001
        hx = jp.linalg.norm(Tt) * dth / 2 * 1.15 + 0.001
        Rm = jp.stack([x, y2, n2], axis=1)
        return P + n2 * (L / 2 - 0.001), _m2q(Rm), jp.array([hx, RIB_T / 2, L / 2])
    TH = jp.tile(th, NRIB); SS = jp.repeat(s_r, NTT); AA = jp.repeat(tilt, NTT); DD = dep.ravel()
    return jax.vmap(one)(TH, SS, AA, DD)


def _w(t):
    t2, t3 = t * t, t * t * t
    return jp.stack([(1 - t) ** 3, 3 * t3 - 6 * t2 + 4, -3 * t3 + 3 * t2 + 3 * t + 1, t3], axis=-1) / 6.0


def _per(c, theta):            # periodic cubic B-spline over theta, c: (nt,) or (nt, k)
    nt = c.shape[0]
    ut = (theta / (2 * jp.pi)) % 1.0 * nt
    it = jp.floor(ut).astype(jp.int32); w = _w(ut - it)
    return sum(w[..., a, None] * c[(it - 1 + a) % nt] for a in range(4)) if c.ndim == 2 else \
        sum(w[..., a] * c[(it - 1 + a) % nt] for a in range(4))


def _clamp(c, s):              # clamped (end-interpolating-ish) cubic B-spline over s in [0, 1], c: (..., ns)
    ns = c.shape[-1]
    us = jp.clip(s, 0, 1) * (ns - 1)
    i = jp.clip(jp.floor(us).astype(jp.int32), 0, ns - 2); w = _w(us - i)
    return sum(w[..., a] * jp.take_along_axis(c, jp.clip(i - 1 + a, 0, ns - 1)[..., None], axis=-1)[..., 0]
               for a in range(4))


def surface(u, theta, s):
    """Inner wall point(s) for angle theta and normalised height s (broadcast)."""
    R, H, rf = split(u)
    theta, s = jp.broadcast_arrays(jp.asarray(theta, jp.float32), jp.asarray(s, jp.float32))
    Rt = _per(R, theta)                                 # (..., NS) radius profile at this angle
    r_wall = _clamp(Rt, s)
    ramp = jp.clip(s / RAMP_S, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
    r = rf + (r_wall - rf) * ramp
    z = Z_FLOOR + s * (_per(H, theta) - Z_FLOOR)
    return jp.stack([r * jp.cos(theta), r * jp.sin(theta), z], axis=-1)


def inside(u, X):
    """Is a ball centre at X (cup frame) inside the cup: above the floor, below the rim at its angle, within the wall?"""
    R, H, rf = split(u)
    r = jp.sqrt(X[0] ** 2 + X[1] ** 2); th = jp.arctan2(X[1], X[0])
    s = (X[2] - Z_FLOOR) / (_per(H, th) - Z_FLOOR)
    P = surface(u, th, jp.clip(s, 0.0, 1.0))
    r_wall = jp.sqrt(P[0] ** 2 + P[1] ** 2)
    return (s >= 0.0) & (s <= 1.0) & (r <= r_wall)


def _m2q(m):
    t = jp.trace(m)
    qs = jp.stack([jp.array([1 + t, m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]),
                   jp.array([m[2, 1] - m[1, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]]),
                   jp.array([m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], 1 - m[0, 0] + m[1, 1] - m[2, 2], m[1, 2] + m[2, 1]]),
                   jp.array([m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], 1 - m[0, 0] - m[1, 1] + m[2, 2]])])
    q = qs[jp.argmax(jp.array([t, m[0, 0], m[1, 1], m[2, 2]]))]
    q = q / jp.linalg.norm(q)
    return q * jp.where(q[0] < 0, -1.0, 1.0)


def tiles(u):
    """-> pos (NTT*NST, 3), quat (.., 4), size (.., 3) of the wall tiles; floor cylinder (pos, size)."""
    dth, ds = 2 * jp.pi / NTT, 1.0 / NST
    th = (jp.arange(NTT) + 0.5) * dth
    ss = (jp.arange(NST) + 0.5) * ds
    TH, SS = [a.ravel() for a in jp.meshgrid(th, ss, indexing="ij")]

    def one(t, s):
        f = lambda tt, sv: surface(u, tt, sv)
        P, Tt = jax.jvp(lambda tt: f(tt, s), (t,), (jp.float32(1.0),))
        _, Ts = jax.jvp(lambda sv: f(t, sv), (s,), (jp.float32(1.0),))
        x = -Tt / jp.linalg.norm(Tt)                    # clockwise tangent, so (x, y, n) is right-handed
        y = Ts - (Ts @ x) * x; y = y / jp.linalg.norm(y)
        n = jp.cross(x, y)                              # = (Ts x Tt) direction: inward (ball side)
        Rm = jp.stack([x, y, n], axis=1)
        hx = jp.linalg.norm(Tt) * dth / 2 * 1.15 + 0.001
        hy = jp.linalg.norm(Ts) * ds / 2 * 1.10 + 0.001
        return P - n * TILE_T / 2, _m2q(Rm), jp.array([hx, hy, TILE_T / 2])
    pos, quat, size = jax.vmap(one)(TH, SS)
    if has_ribs(u):
        rp, rq, rs = rib_tiles(u)
        pos, quat, size = jp.concatenate([pos, rp]), jp.concatenate([quat, rq]), jp.concatenate([size, rs])
    _, _, rf = split(u)
    floor_pos = jp.array([0.0, 0.0, Z_FLOOR - 0.0025])
    floor_size = jp.array([rf + 0.004, 0.0025, 0.0])
    return pos, quat, size, floor_pos, floor_size


def rest_point(u, n_th=48, n_s=60, n_z=160):
    """Where a ball comes to rest on the axis (lowest centre height clearing the wall and the floor)."""
    th = jp.arange(n_th) * 2 * jp.pi / n_th
    s = jp.linspace(0.0, 1.0, n_s)
    P = surface(u, th[:, None], s[None, :]).reshape(-1, 3)
    zc = Z_FLOOR + BALL_R + jp.linspace(0.0, 0.15, n_z)
    d = jp.linalg.norm(P[None, :, :] - jp.stack([jp.zeros(n_z), jp.zeros(n_z), zc], -1)[:, None, :], axis=-1)
    ok = jp.all(d >= BALL_R - 1e-4, axis=1)
    return jp.array([0.0, 0.0, jp.where(ok.any(), zc[jp.argmax(ok)], zc[-1])])


# mass: same calibration as design/legacy/gen.py (generated volume scaled so gen's v3-like design is the printed 120 g)
BASE_VOL_CM3 = 20.0
G_PER_CM3 = None


def mass_g(u, g_per_cm3):
    pos, quat, size, fp, fs = tiles(u)
    nw = NTT * NST
    area = jp.sum(4 * size[:nw, 0] * size[:nw, 1]) / (1.15 * 1.10)   # undo the overlap stretch (approx.)
    vol = BASE_VOL_CM3 + (area * WALL_T + jp.pi * fs[0] ** 2 * 0.003) * 1e6
    if has_ribs(u):                                                   # ledge plates: width x depth x RIB_T
        vol = vol + jp.sum(2 * size[nw:, 0] / 1.15 * (2 * size[nw:, 2] - 0.001) * RIB_T) * 1e6
    return vol * g_per_cm3


def code_obs(u):
    """Policy input for a design: the code mapped to [-1, 1]."""
    return 2.0 * jp.clip(u, 0, 1) - 1.0


def random_code(key, spread=0.25):
    """Training prior: per-design mean levels + correlated noise (smooth after the B-spline)."""
    k = jax.random.split(key, 5)
    mR = jax.random.uniform(k[0], (), minval=0.1, maxval=0.8)
    mH = jax.random.uniform(k[1], (), minval=0.1, maxval=0.9)
    R = jp.clip(mR + spread * jax.random.normal(k[2], (NT * NS,)), 0, 1)
    H = jp.clip(mH + spread * jax.random.normal(k[3], (NT,)), 0, 1)
    rf = jax.random.uniform(k[4], (1,))
    return jp.concatenate([R, H, rf])


def random_rib(key, p_none=0.3):
    """Training prior for the rib numbers: uniform, each rib absent (depth 0) with probability p_none."""
    k = jax.random.split(key, 2)
    r = jax.random.uniform(k[0], (NRIB, 2 + RIB_NT))
    off = jax.random.uniform(k[1], (NRIB, 1)) < p_none
    r = r.at[:, 2:].set(jp.where(off, 0.0, r[:, 2:]))
    return r.ravel()


def pad_code(u, ribs):
    """57-number design -> rib code (ribs absent) or back."""
    u = np.asarray(u, np.float32)
    if ribs and len(u) == N_CODE:
        r = np.tile(np.array([0.5, 0.5] + [0.0] * RIB_NT, np.float32), NRIB)
        return np.concatenate([u, r])
    return u if ribs else u[:N_CODE]


def _rib_mesh(u, n_th):
    import trimesh
    s_r, tilt, _ = [np.asarray(a) for a in rib_params(u)]
    th = np.arange(n_th) * 2 * np.pi / n_th
    dep = np.asarray(rib_depth(u, jp.asarray(th)))
    out = []
    for k in range(NRIB):
        if dep[k].max() < 0.0015:
            continue
        rings = []
        for j, t in enumerate(th):
            P, _, _, x, y, n = [np.asarray(a) for a in _frame(u, jp.float32(t), jp.float32(s_r[k]))]
            n2 = np.cos(tilt[k]) * n + np.sin(tilt[k]) * y; y2 = np.cross(n2, x)
            root, tip = P - n * 0.0015, P + n2 * max(dep[k, j], 0.0)
            h = RIB_T / 2
            rings.append([root - y2 * h, tip - y2 * h, tip + y2 * h, root + y2 * h])
        V = np.array(rings).reshape(-1, 3); F = []
        for j in range(n_th):
            a, b = j * 4, ((j + 1) % n_th) * 4
            for c in range(4):
                c2 = (c + 1) % 4
                F += [[a + c, b + c, b + c2], [a + c, b + c2, a + c2]]
        m = trimesh.Trimesh(V, np.array(F), process=True)
        if m.volume < 0:
            m.invert()
        out.append(m)
    return out


def mesh(u, n_th=144, n_s=60):
    """Printable solid (numpy, metres): wall shell (inner surface + WALL_T along the outward normal, closed at rim
    and floor edge) + floor disk + mount boss, union -> single watertight body (trimesh + manifold3d)."""
    import trimesh
    th = np.arange(n_th) * 2 * np.pi / n_th
    s = np.linspace(0.0, 1.0, n_s)
    P = np.asarray(surface(u, th[:, None], s[None, :]))                  # (n_th, n_s, 3)
    dT = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    dS = np.gradient(P, axis=1)
    n_in = np.cross(dS, dT); n_in /= np.linalg.norm(n_in, axis=-1, keepdims=True)
    Q = P - n_in * WALL_T                                                 # outer skin
    V = np.concatenate([P.reshape(-1, 3), Q.reshape(-1, 3)])
    idx = lambda k, j, outer: (k % n_th) * n_s + j + (n_th * n_s if outer else 0)
    F = []
    for k in range(n_th):
        for j in range(n_s - 1):
            a, b, c, d = idx(k, j, 0), idx(k + 1, j, 0), idx(k + 1, j + 1, 0), idx(k, j + 1, 0)
            F += [[a, c, b], [a, d, c]]                                   # inner (normals toward the ball)
            a, b, c, d = idx(k, j, 1), idx(k + 1, j, 1), idx(k + 1, j + 1, 1), idx(k, j + 1, 1)
            F += [[a, b, c], [a, c, d]]
        for j in (0, n_s - 1):                                            # close the bottom edge and the rim
            a, b, c, d = idx(k, j, 0), idx(k + 1, j, 0), idx(k + 1, j, 1), idx(k, j, 1)
            F += ([[a, b, c], [a, c, d]] if j == 0 else [[a, c, b], [a, d, c]])
    wall = trimesh.Trimesh(V, np.array(F), process=True)
    if wall.volume < 0:
        wall.invert()
    _, _, rf = split(u)
    rf = float(rf)
    floor = trimesh.creation.cylinder(radius=rf + WALL_T + 0.001, height=0.003, sections=n_th,
                                      transform=trimesh.transformations.translation_matrix([0, 0, Z_FLOOR - 0.0015]))
    boss = trimesh.creation.cylinder(radius=0.0195, height=Z_FLOOR - 0.001, sections=n_th,
                                     transform=trimesh.transformations.translation_matrix([0, 0, (Z_FLOOR - 0.001) / 2]))
    parts = [wall, floor, boss] + (_rib_mesh(u, n_th) if has_ribs(u) else [])
    return wall, trimesh.boolean.union(parts, engine="manifold")


def roughness(u):
    """Bumpiness of the wall code: mean squared second difference of the R grid (around: periodic, up: clamped)
    and of the rim heights (periodic), in code units. 0 = perfectly even steps."""
    u = jp.clip(jp.asarray(u, jp.float32), 0.0, 1.0)
    R = u[:NT * NS].reshape(NT, NS); H = u[NT * NS:NT * NS + NT]
    d_th = jp.roll(R, 1, 0) - 2 * R + jp.roll(R, -1, 0)
    d_s = R[:, :-2] - 2 * R[:, 1:-1] + R[:, 2:]
    d_h = jp.roll(H, 1) - 2 * H + jp.roll(H, -1)
    return (jp.mean(d_th ** 2) + jp.mean(d_s ** 2) + jp.mean(d_h ** 2)) / 3


def smoothed(u, k=0.25, it=3):
    """Laplacian-smoothed copy of a design (walls and rim only; floor and ribs unchanged)."""
    u = np.array(u, np.float32)
    R = u[:NT * NS].reshape(NT, NS).copy(); H = u[NT * NS:NT * NS + NT].copy()
    for _ in range(it):
        Rp = np.pad(R, ((0, 0), (1, 1)), mode="edge")
        R = R + k * ((np.roll(R, 1, 0) - 2 * R + np.roll(R, -1, 0)) + (Rp[:, :-2] - 2 * R + Rp[:, 2:]))
        H = H + k * (np.roll(H, 1) - 2 * H + np.roll(H, -1))
    u[:NT * NS] = np.clip(R.ravel(), 0, 1); u[NT * NS:NT * NS + NT] = np.clip(H, 0, 1)
    return u


def smoothed_j(u, k=0.25, it=3):
    """JAX version of smoothed() (for the training prior)."""
    u = jp.clip(jp.asarray(u, jp.float32), 0.0, 1.0)
    R = u[:NT * NS].reshape(NT, NS); H = u[NT * NS:NT * NS + NT]
    for _ in range(it):
        Rp = jp.pad(R, ((0, 0), (1, 1)), mode="edge")
        R = R + k * ((jp.roll(R, 1, 0) - 2 * R + jp.roll(R, -1, 0)) + (Rp[:, :-2] - 2 * R + Rp[:, 2:]))
        H = H + k * (jp.roll(H, 1) - 2 * H + jp.roll(H, -1))
    return u.at[:NT * NS].set(jp.clip(R.ravel(), 0, 1)).at[NT * NS:NT * NS + NT].set(jp.clip(H, 0, 1))


def lowpass(u, keep=2):
    """Keep only angular Fourier modes 0..keep of every wall row and of the rim height (the 8-angle grid holds
    modes 0..4): removes wiggles around the cup, keeps front/back asymmetry (mode 1) and ovality (mode 2), and the
    up-the-wall profile unchanged."""
    u = np.array(u, np.float32)
    R = u[:NT * NS].reshape(NT, NS); H = u[NT * NS:NT * NS + NT]
    F = np.fft.rfft(R, axis=0); F[keep + 1:] = 0; R = np.fft.irfft(F, n=NT, axis=0)
    G = np.fft.rfft(H); G[keep + 1:] = 0; H = np.fft.irfft(G, n=NT)
    u[:NT * NS] = np.clip(R.ravel(), 0, 1); u[NT * NS:NT * NS + NT] = np.clip(H, 0, 1)
    return u


def wiggle(u, keep=2):
    """Share of the wall/rim code's angular variation in modes above `keep` (0 = no wiggles)."""
    u = np.asarray(u, np.float32)
    R = u[:NT * NS].reshape(NT, NS); H = u[NT * NS:NT * NS + NT]
    P = np.abs(np.fft.rfft(R, axis=0)) ** 2; Q = np.abs(np.fft.rfft(H)) ** 2
    hi = P[keep + 1:].sum() + Q[keep + 1:].sum(); tot = P[1:].sum() + Q[1:].sum()
    return float(hi / max(tot, 1e-9))
