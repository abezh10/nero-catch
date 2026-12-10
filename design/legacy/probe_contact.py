"""Ball vs a single 2 mm collision tile (like the catcher tiles): penetration, COR, tunnelling, per solref."""
import mujoco, numpy as np
XML = """<mujoco><option timestep="0.002" integrator="implicitfast" gravity="0 0 0"/>
<worldbody><geom name="tile" type="box" size="0.02 0.02 0.001" pos="0 0 -0.001" friction="0.6 0.005 0.0001" {pri}/>
<body name="ball" pos="0 0 0.1"><freejoint/><geom name="ball" type="sphere" size="0.0335" mass="0.0577"
 solref="-20000 -28" friction="0.8 0.01 0.001"/></body></worldbody></mujoco>"""
for lab, pri in [("rigid (ball solref)", ""), ("liner k20000 b61 (e~.5)", 'priority="1" solref="-20000 -61"'),
                 ("liner k20000 b101 (e~.3)", 'priority="1" solref="-20000 -101"'),
                 ("liner k8000 b64 (soft, e~.3)", 'priority="1" solref="-8000 -64"'),
                 ("liner k40000 b143 (stiff, e~.3)", 'priority="1" solref="-40000 -143"'),
                 ("rigid timestep-solref 0.004 1", 'priority="1" solref="0.004 1"')]:
    m = mujoco.MjModel.from_xml_string(XML.format(pri=pri)); d = mujoco.MjData(m)
    for v in (3.0, 6.7):
        mujoco.mj_resetData(m, d); d.qpos[2] = 0.0335 + 0.02; d.qvel[2] = -v
        minz = 1
        for _ in range(300):
            mujoco.mj_step(m, d); minz = min(minz, d.qpos[2])
        print(f"{lab:34s} v={v:3.1f}: max penetration {1000*(0.0335-minz):5.1f} mm, out vz {d.qvel[2]:+.2f} -> e={d.qvel[2]/v:+.2f}")
