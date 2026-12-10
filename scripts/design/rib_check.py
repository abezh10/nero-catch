"""Sanity checks for the rib feature: r3 + ribs -> tiles, mass, single watertight STL; render the collision tiles."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu"); os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
import json, sys
from pathlib import Path
import numpy as np, jax, jax.numpy as jp, mujoco
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch import star_cup as SC  # noqa: E402
import star_build  # noqa: E402
u57 = np.array(json.loads((ROOT / "design/star/designs/r3_best.json").read_text())["u"], np.float32)
u0 = SC.pad_code(u57, True)
print("r3 (57) mass", float(SC.mass_g(jp.asarray(u57), 1.0058)), " r3 padded, no ribs:", float(SC.mass_g(jp.asarray(u0), 1.0058)))
designs = {"no ribs": u0}
u1 = u0.copy(); u1[SC.N_CODE:] = [0.55, 0.3, 1, 1, 1, 1, 0.8, 0.9, 0, 0, 0, 0]        # one full ring rib + nothing
designs["full ring"] = u1
u2 = u0.copy(); u2[SC.N_CODE:] = [0.5, 0.6, 1, 0.6, 0, 0.6, 0.85, 0.2, 0.8, 0.3, 0, 0.3]   # two partial ribs (back)
designs["back ribs"] = u2
for k in range(3):
    designs[f"random {k}"] = np.concatenate([u57, np.asarray(SC.random_rib(jax.random.PRNGKey(k)))])
imgs = []
for name, u in designs.items():
    r = star_build.check(u); solid = r.pop("solid")
    print(f"{name:10s}", r, "tiles", SC.tiles(jp.asarray(u))[0].shape[0], flush=True)
    scene, info = star_build.write_model(u, "ribchk_tmp")
    m = mujoco.MjModel.from_xml_path(str(scene))
    for f in (ROOT / "models/nero_catcher_ribchk_tmp.xml", scene):
        f.unlink(missing_ok=True)
    cup = m.body("cup").id
    for i in range(m.ngeom):
        if m.geom_bodyid[i] == cup and m.geom(i).name.startswith("cup_col"):
            m.geom_group[i] = 2; m.geom_rgba[i] = [0.95, 0.55, 0.15, 1.0]
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    rr = mujoco.Renderer(m, 360, 360, max_geom=4000)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera(); cam.lookat[:] = d.site_xpos[m.site("cup_center").id]; cam.distance = 0.5; cam.azimuth = 200; cam.elevation = -55
    rr.update_scene(d, camera=cam, scene_option=opt); img = rr.render().copy()
    import cv2; cv2.putText(img, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1); imgs.append(img)
import imageio.v3 as iio
iio.imwrite(ROOT / "design/star/figures/rib_check.png", np.concatenate(imgs, 1))
star_build.plot_sections([designs[k] for k in ("no ribs", "full ring", "back ribs")], ["no ribs", "full ring", "back ribs"], ROOT / "design/star/figures/rib_sections.png")
print("wrote design/star/figures/rib_check.png, rib_sections.png")
