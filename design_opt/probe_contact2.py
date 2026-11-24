"""Stiffer ball contact with the same COR (~0.75): does it stop tunnelling through 2 mm tiles? Also oblique hits."""
import mujoco, numpy as np
XML = """<mujoco><option timestep="0.002" integrator="implicitfast" gravity="0 0 0"/>
<worldbody><geom name="tile" type="box" size="0.03 0.03 0.001" pos="0 0 -0.001" friction="0.6 0.005 0.0001"/>
<geom name="floor" type="plane" size="1 1 .1" pos="0.5 0 -0.001" />
<body name="ball" pos="0 0 0.1"><freejoint/><geom name="ball" type="sphere" size="0.0335" mass="0.0577"
 solref="{sr}" friction="0.8 0.01 0.001"/></body></worldbody></mujoco>"""
def b_for(k, e):
    z = -np.log(e) / np.sqrt(np.pi**2 + np.log(e)**2); return 2 * z * np.sqrt(k)
for k in (20000, 60000, 150000, 400000):
    sr = f"-{k} -{b_for(k, 0.75):.0f}"
    m = mujoco.MjModel.from_xml_string(XML.format(sr=sr)); d = mujoco.MjData(m)
    for x0, v in ((0, 4.0), (0, 6.7), (0, 9.0), (0.5, 6.7)):
        mujoco.mj_resetData(m, d); d.qpos[0] = x0; d.qpos[2] = 0.0335 + 0.03; d.qvel[2] = -v
        minz = 1
        for _ in range(300):
            mujoco.mj_step(m, d); minz = min(minz, d.qpos[2])
        print(f"ball solref {sr:14s} {'tile ' if x0==0 else 'plane'} v={v:3.1f}: pen {1000*(0.0335-minz):6.1f} mm  e={d.qvel[2]/v:+.2f}")
