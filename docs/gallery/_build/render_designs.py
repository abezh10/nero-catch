"""Render every catcher design STL (MuJoCo offscreen, EGL) to docs/gallery/designs/render_<name>.png + a contact sheet,
then the star-cup winners (rounds 1-3) side by side (designs/star_r3.png, + a copy of the star section figures) and the
main cups in the order they were made, at one scale (designs/cup_lineage.png), and the deeper round-7/8 cups next to
r3 (designs/deeper_cups.png).
    MUJOCO_GL=egl python docs/gallery/_build/render_designs.py [extra_name=path.stl ...]
    MUJOCO_GL=egl python docs/gallery/_build/render_designs.py star lineage deeper     # only these figures
"""
import json
import os
import shutil
import tempfile
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["GALLIUM_DRIVER"] = "llvmpipe"; os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"  # d3d12 (Intel iGPU) BSODs Windows
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "gallery" / "designs"
DESIGNS = [
    ("v1 cup", "design/manual/Nero_Catcher_Cup.stl", (0.55, 0.60, 0.68)),
    ("v2 / v2t hooded", "design/manual/catcher_v2.stl", (0.16, 0.47, 0.84)),
    ("v2 widened 130%", "design/manual/catcher_v2_w130.stl", (0.16, 0.47, 0.84)),
    ("v2 widened 150%", "design/manual/catcher_v2_w150.stl", (0.16, 0.47, 0.84)),
    ("v3 (printed, roof)", "design/manual/catcher_v3.stl", (0.92, 0.41, 0.20)),
    ("rigid_1 (optimized)", "design/legacy/stl/catcher_rigid_1.stl", (0.11, 0.69, 0.48)),
    ("rigid_3 (optimized)", "design/legacy/stl/catcher_rigid_3.stl", (0.11, 0.69, 0.48)),
    ("compact_1 (optimized)", "design/legacy/stl/catcher_compact_1.stl", (0.11, 0.69, 0.48)),
    ("liner30_1 (optimized, foam)", "design/legacy/stl/catcher_liner30_1.stl", (0.38, 0.31, 0.84)),
]
W = H = 560
STAR = [("Round 1 winner", "design/star/designs/r1_best.json", None, (0.62, 0.64, 0.67)),   # r1 has no STL: built from its code
        ("Round 2 winner", "design/star/designs/r2_best.json", "design/star/stl/star_r2_best_mm.stl", (0.62, 0.64, 0.67)),
        ("Round 3 winner (current)", "design/star/designs/r3_best.json", "design/star/stl/star_r3_best_mm.stl",
         (0.11, 0.69, 0.48))]
STAR_FIGURES = ["star_r123.png"]                 # from design/star/figures/: sections of the three winners
LINEAGE = [("v1 (by hand)", "design/manual/Nero_Catcher_Cup.stl", (0.55, 0.60, 0.68)),
           ("v2t (by hand)", "design/manual/catcher_v2.stl", (0.16, 0.47, 0.84)),
           ("v3 (by hand, printed)", "design/manual/catcher_v3.stl", (0.92, 0.41, 0.20)),
           ("e2 (parametric search)", "design/legacy/stl/catcher_rigidE2_2_mm_merged.stl", (0.38, 0.31, 0.84)),
           ("star r3 (current)", "design/star/stl/star_r3_best_mm.stl", (0.11, 0.69, 0.48))]
DEEPER = [("r3, 185 g printed", "design/star/stl/star_r3_best_mm.stl", (0.62, 0.64, 0.67)),     # masses: OrcaSlicer, no support
          ("r7d, 205 g printed", "design/star/stl/star_r7d_best_mm.stl", (0.16, 0.47, 0.84)),
          ("r8a (current), 91 g thin", "design/star/stl/star_r8a_best_thin_mm.stl", (0.11, 0.69, 0.48))]


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s.split(" (")[0]).strip("_").lower()


def render(label, path, rgb, out=None, azimuth=30, elevation=-32, scale_to=None, font_size=22):
    mesh = trimesh.load(path)
    if mesh.extents.max() > 2:          # mm -> m
        mesh.apply_scale(0.001)
    c = mesh.bounds.mean(0); size = float(mesh.extents.max())
    xml = f"""<mujoco><compiler meshdir="{Path(path).parent.as_posix()}"/>
<visual><global offwidth="{W}" offheight="{H}"/><headlight ambient="0.35 0.35 0.35" diffuse="0.55 0.55 0.55"/>
 <quality shadowsize="4096"/></visual>
<asset><texture name="sky" type="skybox" builtin="flat" rgb1=".988 .988 .984" rgb2=".988 .988 .984" width="16" height="16"/>
 <mesh name="m" file="{Path(path).name}" scale="{0.001 if trimesh.load(path).extents.max() > 2 else 1} {0.001 if trimesh.load(path).extents.max() > 2 else 1} {0.001 if trimesh.load(path).extents.max() > 2 else 1}"/></asset>
<worldbody><light pos="-0.6 -0.8 1.2" dir="0.4 0.6 -1" diffuse="0.6 0.6 0.6" castshadow="false"/>
 <geom type="mesh" mesh="m" rgba="{rgb[0]} {rgb[1]} {rgb[2]} 1"/>
</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera(); cam.lookat[:] = c; cam.distance = 2.3 * (scale_to or size); cam.azimuth = azimuth; cam.elevation = elevation
    r.update_scene(d, camera=cam)
    img = Image.fromarray(r.render())
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    dr.text((16, 14), label, fill=(11, 11, 11), font=font)
    dr.text((16, H - 12 - font_size), f"{mesh.extents[0]*1000:.0f} x {mesh.extents[1]*1000:.0f} x {mesh.extents[2]*1000:.0f} mm",
            fill=(82, 81, 78), font=font)
    out = out or OUT / f"render_{slug(label)}.png"; img.save(out)
    r.close()
    return out


def render_star():
    """designs/star_r3.png: the three star-cup winners at the same scale and viewpoint, the current one in colour."""
    sys.path.insert(0, str(ROOT))
    import jax.numpy as jp
    from catch import star_cup
    panels = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (label, code, stl, rgb) in enumerate(STAR):
            meta = json.loads((ROOT / code).read_text())
            if stl is None:
                stl = Path(tmp) / f"star_{k}.stl"; star_cup.mesh(jp.asarray(meta["u"], jp.float32))[1].export(stl)
            panels.append(render(f"{label}, {meta['mass_g']:.0f} g", str(ROOT / stl), rgb, Path(tmp) / f"panel_{k}.png",
                                 azimuth=-20, elevation=-40))           # shows the swept rim and the wall lobes
        sheet = Image.new("RGB", (len(panels) * W, H), (252, 252, 251))
        for k, p in enumerate(panels):
            sheet.paste(Image.open(p), (k * W, 0))
    sheet.save(OUT / "star_r3.png")
    for f in STAR_FIGURES:
        shutil.copyfile(ROOT / "design/star/figures" / f, OUT / f)
    print("rendered star_r3.png, copied", STAR_FIGURES)


def render_row(cups, name, scale=0.8, elevation=-35):
    """designs/<name>: the given (label, stl, rgb) cups side by side, same scale and viewpoint, large labels."""
    extents = [float(trimesh.load(ROOT / p).extents.max()) for _, p, _ in cups]
    size = max(e * (0.001 if e > 2 else 1) for e in extents)     # mm -> m, as in render()
    with tempfile.TemporaryDirectory() as tmp:
        panels = [render(label, str(ROOT / p), rgb, Path(tmp) / f"row_{k}.png", azimuth=-20, elevation=elevation,
                         scale_to=scale * size, font_size=34) for k, (label, p, rgb) in enumerate(cups)]
        sheet = Image.new("RGB", (len(panels) * W, H), (252, 252, 251))
        for k, p in enumerate(panels):
            sheet.paste(Image.open(p), (k * W, 0))
    sheet.save(OUT / name)
    print("rendered", name)


def render_lineage():
    render_row(LINEAGE, "cup_lineage.png")


def render_deeper():
    render_row(DEEPER, "deeper_cups.png", scale=0.85, elevation=-20)    # low view: shows the wall height


if __name__ == "__main__":
    args = sys.argv[1:]
    only = {"star": render_star, "lineage": render_lineage, "deeper": render_deeper}
    if args and all(a in only for a in args):
        for a in args:
            only[a]()
        sys.exit()
    items = list(DESIGNS)
    for a in args:
        name, p = a.split("=", 1); items.append((name, p, (0.84, 0.32, 0.51)))
    outs = [render(l, str(ROOT / p) if not Path(p).is_absolute() else p, c) for l, p, c in items]
    cols = 3; rows = (len(outs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * H), (252, 252, 251))
    for i, o in enumerate(outs):
        sheet.paste(Image.open(o), ((i % cols) * W, (i // cols) * H))
    sheet.save(OUT / "all_designs.png")
    print("rendered", [o.name for o in outs])
    render_star(); render_lineage(); render_deeper()
