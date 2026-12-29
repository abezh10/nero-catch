"""Estimate how bouncy a tennis ball is off a lined cup wall (COR), and the sim ball damping that gives that bounce.

1-D impact: the ball (linear spring + damper, set by its rigid-wall COR and a 5 ms contact, which also gives the
simulator's ~11 mm sink at catch speed) presses into a liner of thickness t on a rigid wall. The liner is loaded over
the ball's flattened contact patch (taken as fixed at its size two thirds of the way in, ~21 mm radius, so the liner
is a plain spring and energy is conserved), with compressive modulus E and loss factor eta (the share of stored energy
it turns to heat, per radian of a load cycle). A foam or felt bottoms out on the wall at its densification strain; a solid
elastomer (Sorbothane) can't change volume, so a thin bonded layer under a wide patch is stiffened by its shape factor.
The material numbers are rough handbook values, good to maybe a factor of 2: measure the real bounce with a drop test
(254 cm onto the lined plate; COR = sqrt(rebound / 254)) and use that instead.
    python scripts/physics/liner_bounce.py                # table for the built-in liners, nominal and lively ball
"""
import math
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bounce_cal import SCENE, rebound  # noqa: E402
from catch.cam_env import BALL_K, BALL_DAMP  # noqa: E402

M, R, V0, T_C = 0.0577, 0.0335, 7.06, 0.005     # ball mass (kg), radius (m), drop-test impact speed (m/s), contact (s)
A_PATCH = math.pi * 2 * R * 0.0073               # contact patch (m^2): the ball flattened 7.3 mm, 2/3 of its 11 mm
# name: (label, thickness m, E Pa, loss factor, densification strain, solid elastomer)
LINERS = {
    "felt1": ("adhesive craft felt, 1 mm", 0.0010, 0.3e6, 0.30, 0.50, False),
    "felt3": ("adhesive wool felt, 3 mm", 0.0032, 1.5e6, 0.25, 0.40, False),
    "eva2": ("adhesive EVA craft foam, 2 mm", 0.0020, 0.4e6, 0.20, 0.70, False),
    "eva6": ("EVA cosplay foam, 6 mm", 0.0060, 0.8e6, 0.20, 0.70, False),
    "neo3": ("adhesive neoprene sponge, 3 mm", 0.0032, 0.2e6, 0.15, 0.70, False),
    "sorb3": ("Sorbothane 50 duro, 1/8 in", 0.0032, 1.0e6, 0.50, 0.90, True),
    "sorb6": ("Sorbothane 50 duro, 1/4 in", 0.0064, 1.0e6, 0.50, 0.90, True),
    "mem6": ("memory foam, 6 mm", 0.0064, 0.03e6, 0.60, 0.80, False),       # slow-recovery viscoelastic PU
    "mem12": ("memory foam, 12 mm", 0.0127, 0.03e6, 0.60, 0.80, False),
}


def ball(e0, dt=1e-6):
    """Spring and damper (kb, cb) giving a T_C contact and rigid-wall COR e0 when the ball can push but not pull."""
    def bounce(zeta):
        wn = math.pi / T_C / math.sqrt(1 - zeta ** 2)
        kb, cb = M * wn ** 2, 2 * zeta * M * wn
        y, vy = 0.0, V0
        while y >= 0 or vy > 0:
            vy -= max(0.0, kb * y + cb * vy) / M * dt
            y += vy * dt
        return -vy / V0, kb, cb
    lo, hi = 0.0, 0.5
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bounce(mid)[0] > e0 else (lo, mid)
    return bounce((lo + hi) / 2)[1:]


def cor(e0, liner=None, dt=2e-7):
    """COR of a ball with rigid-wall COR e0 hitting the liner (None = bare wall) at V0."""
    if liner is None:
        return e0
    _, t, E, eta, eps_d, solid = liner
    kb, cb = ball(e0)
    w, mi, k_wall = math.pi / T_C, 2e-4, 5e6          # load frequency, liner surface mass (kg), wall behind (N/m)
    ec = E * (1 + 2 * (math.sqrt(A_PATCH / math.pi) / (2 * t)) ** 2) if solid else E   # shape factor: bonded solid
    kl, cl = ec * A_PATCH / t, eta * ec * A_PATCH / t / w
    y, vy, u, vu = 0.0, V0, 0.0, 0.0                  # ball travel past first touch, liner compression (m, m/s)
    while True:
        xb, dxb = y - u, vy - vu
        fb = max(0.0, kb * xb + cb * dxb) if xb > 0 else 0.0
        if xb < 0 and vy < 0:
            return -vy / V0
        fl = kl * u + cl * vu + (k_wall * (u - eps_d * t) if u > eps_d * t else 0.0)
        fl = max(0.0, fl)
        vy -= fb / M * dt
        vu += (fb - fl) / mi * dt
        y += vy * dt
        u += vu * dt
        if u < 0:
            u, vu = 0.0, max(vu, 0.0)


def damping_for(target, lo=15.0, hi=600.0):
    """Sim ball damping (stiff contact) whose ITF drop-test COR is target, by bisection on bounce_cal's drop."""
    model = mujoco.MjModel.from_xml_path(str(SCENE)); data = mujoco.MjData(model)
    g = model.geom("ball").id

    def c(b):
        model.geom_solref[g] = [-BALL_K, -b]
        return math.sqrt(rebound(model, data) / 2.54)
    for _ in range(14):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if c(mid) > target else (lo, mid)
    return math.sqrt(lo * hi)


def main():
    print(f"bare wall: nominal ball COR 0.758 (damping {BALL_DAMP:.0f}), lively ball 0.790")
    print(f"{'liner':34s} {'COR nominal':>11s} {'E/2..2E':>11s} {'damping':>8s} {'COR lively':>11s} {'damping':>8s}"
          f"  rebound from 254 cm")
    for k, lin in LINERS.items():
        cn, cl = cor(0.758, lin), cor(0.790, lin)
        soft, hard = (cor(0.758, (*lin[:2], lin[2] * f, *lin[3:])) for f in (0.5, 2.0))
        print(f"{k:6s} {lin[0]:27s} {cn:11.3f} {soft:5.3f}-{hard:5.3f} {damping_for(cn):8.0f} {cl:11.3f}"
              f" {damping_for(cl):8.0f}  {254 * cn ** 2:4.0f} / {254 * cl ** 2:4.0f} cm")


if __name__ == "__main__":
    main()
