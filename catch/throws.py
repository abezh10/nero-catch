"""Underhand throw generator with quadratic air drag (numpy; shared by previews and the RL env).

Frame: arm base at the origin, +x points toward the thrower, z up.
A throw is defined by where it should arrive (a catch point in front of the arm) and how long it is
in the air; the release velocity is solved by shooting so that drag is accounted for.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = np.array([0.0, 0.0, -9.81])
RHO_AIR = 1.225


@dataclass
class ThrowConfig:
    # thrower release point (underhand release ~hip height), meters
    release_x: tuple = (3.0, 5.0)   # thrower stands 3-5 m away
    release_y: tuple = (-0.3, 0.3)
    release_z: tuple = (0.8, 1.1)
    # where the throw is aimed. Reachable with the cup facing the ball (scripts/physics/reach_map.py): roughly
    # 0.3-0.7 m high within ~0.45 m of the base; higher catches are blocked by joint 6's narrow range.
    target_x: tuple = (0.20, 0.45)
    target_y: tuple = (-0.20, 0.20)
    target_z: tuple = (0.35, 0.70)
    flight_time: tuple = (0.9, 1.4)      # s; sets the arc height (moderate underhand lob over 3-5 m)
    # tennis ball
    radius: tuple = (0.0327, 0.0343)
    mass: tuple = (0.0560, 0.0594)
    drag_cd: tuple = (0.50, 0.65)


def drag_accel(v, cd, radius, mass):
    area = np.pi * radius ** 2
    return -0.5 * RHO_AIR * cd * area / mass * np.linalg.norm(v, axis=-1, keepdims=True) * v


def fly(p0, v0, t_end, cd, radius, mass, dt=0.002):
    """Integrate ballistic flight with drag (semi-implicit Euler, same dt as the sim)."""
    n = int(round(t_end / dt))
    p, v = p0.copy(), v0.copy()
    traj = np.empty((n + 1, 3)); traj[0] = p
    for i in range(n):
        v = v + (G + drag_accel(v, cd, radius, mass)) * dt
        p = p + v * dt
        traj[i + 1] = p
    return traj, v


def solve_release(p0, p_target, T, cd, radius, mass, iters=6):
    v0 = (p_target - p0 - 0.5 * G * T ** 2) / T          # drag-free guess
    for _ in range(iters):
        traj, _ = fly(p0, v0, T, cd, radius, mass)
        v0 = v0 + (p_target - traj[-1]) / T
    return v0


def sample_throw(rng: np.random.Generator, cfg: ThrowConfig = ThrowConfig()):
    u = lambda r: rng.uniform(*r)
    p0 = np.array([u(cfg.release_x), u(cfg.release_y), u(cfg.release_z)])
    pt = np.array([u(cfg.target_x), u(cfg.target_y), u(cfg.target_z)])
    T, cd, radius, mass = u(cfg.flight_time), u(cfg.drag_cd), u(cfg.radius), u(cfg.mass)
    v0 = solve_release(p0, pt, T, cd, radius, mass)
    _, v_arrive = fly(p0, v0, T, cd, radius, mass)
    return dict(p0=p0, v0=v0, target=pt, T=T, cd=cd, radius=radius, mass=mass, v_arrive=v_arrive)
