import sys, time
import mujoco
m = mujoco.MjModel.from_xml_path("models/scene_v2t.xml"); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 200, 320); cam = mujoco.MjvCamera(); cam.lookat[:] = [1.6, 0, 0.8]; cam.distance = 4.2; cam.azimuth = 90
from OpenGL import GL
print("GL renderer:", GL.glGetString(GL.GL_RENDERER).decode(), flush=True)
for flags_off in (False, True):
    if flags_off:
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    r.update_scene(d, camera=cam); r.render()
    t = time.time()
    for _ in range(30):
        r.update_scene(d, camera=cam)
        if flags_off:
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        r.render()
    print(f"  shadows/reflections {'OFF' if flags_off else 'on '}: {30/(time.time()-t):6.1f} renders/s", flush=True)
