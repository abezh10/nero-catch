"""Forward and inverse kinematics of the Nero arm to the cup's `cup_center` site, in JAX (jit- and vmap-able).

Built once from the MjModel's body offsets and hinge axes, so it matches MuJoCo without running mjx.kinematics over
the cup's hundreds of collision tiles. The cup's opening points along the site's z axis.

    kin = ArmKinematics(env.mj_model)
    pos, R = kin.fk(q)                                  # cup centre and orientation (R[:, 2] = opening direction)
    q = kin.ik(q0, pos_goal, axis_goal, q_pref)         # a few damped least-squares steps from q0 (warm start)
    q = kin.ik(q0, pos_goal, axis_goal, q_pref, xdir=x_goal) # also turn the cup about its axis: its +x along x_goal
"""
import jax
import jax.numpy as jp
import mujoco
import numpy as np


def _quat_mat(q):
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, float))
    return out.reshape(3, 3)


def _axis_angle(axis, th):
    K = jp.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return jp.eye(3) + jp.sin(th) * K + (1.0 - jp.cos(th)) * (K @ K)


class ArmKinematics:
    def __init__(self, mj_model, site: str = "cup_center", ori_weight: float = 0.3, damping: float = 1e-3,
                 pull: float = 0.5, margin: float = 0.05):
        m = mj_model
        sid = m.site(site).id
        chain, b = [], int(m.site_bodyid[sid])
        while b != 0:
            chain.append(b)
            b = int(m.body_parentid[b])
        self.links = []          # per body: offset and rotation in its parent, then its hinge (qpos index, axis, anchor, q0)
        for b in reversed(chain):
            js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
            assert len(js) <= 1 and all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in js), m.body(b).name
            hinge = None
            if js:
                j = js[0]
                adr = int(m.jnt_qposadr[j])
                hinge = (adr, jp.array(m.jnt_axis[j]), jp.array(m.jnt_pos[j]), float(m.qpos0[adr]))
            self.links.append((jp.array(m.body_pos[b]), jp.array(_quat_mat(m.body_quat[b])), hinge))
        self.n = sum(h is not None for _, _, h in self.links)
        assert sorted(h[0] for _, _, h in self.links if h) == list(range(self.n)), "arm joints must be qpos[0:n]"
        self.site_pos, self.site_R = jp.array(m.site_pos[sid]), jp.array(_quat_mat(m.site_quat[sid]))
        lo, hi = m.jnt_range[:self.n, 0], m.jnt_range[:self.n, 1]
        self.lo, self.hi = jp.array(lo + margin), jp.array(hi - margin)   # IK keeps joints this far inside limits
        self.w, self.lam, self.pull = ori_weight, damping, pull

    def fk(self, q):
        """q (n,) -> cup centre position (3,) and rotation (3, 3), world frame."""
        p, R = jp.zeros(3), jp.eye(3)
        for off, rot, hinge in self.links:
            p, R = p + R @ off, R @ rot
            if hinge is not None:
                adr, axis, anchor, q0 = hinge
                Rj = _axis_angle(axis, q[adr] - q0)
                p, R = p + R @ (anchor - Rj @ anchor), R @ Rj    # turn about the hinge axis through its anchor
        return p + R @ self.site_pos, R @ self.site_R

    def residual(self, q, pos, axis, xdir=None):
        """Position error and (weighted) error of the cup's opening direction, plus, with xdir, of its +x axis; zero
        when the cup is on target. Vector differences, not cross products: those vanish when the cup faces backwards."""
        p, R = self.fk(q)
        r = [p - pos, self.w * (R[:, 2] - axis)]
        if xdir is not None:
            r.append(self.w * (R[:, 0] - xdir))
        return jp.concatenate(r)

    def ik(self, q0, pos, axis, q_pref, iters: int = 3, xdir=None):
        """Damped least squares from q0 toward cup centre pos with its opening along unit axis (and its +x along xdir,
        if given). The spare freedom (the redundant joint, and the spin about the axis without xdir) is pulled toward
        q_pref; joints stay inside their limits."""
        def step(q, _):
            r = self.residual(q, pos, axis, xdir)
            J = jax.jacfwd(self.residual)(q, pos, axis, xdir)
            Jp = J.T @ jp.linalg.inv(J @ J.T + self.lam * jp.eye(J.shape[0]))
            dq = -Jp @ r + (jp.eye(self.n) - Jp @ J) @ (self.pull * (q_pref - q))
            return jp.clip(q + jp.clip(dq, -0.3, 0.3), self.lo, self.hi), None
        q, _ = jax.lax.scan(step, jp.clip(q0, self.lo, self.hi), None, length=iters)
        return q
