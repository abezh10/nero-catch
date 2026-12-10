"""Build a candidate the way models/build_model.py would (STL -> k-means surface tiles + bowl_rest_and_rim) and write
its MJCF under design/legacy/gen/ (NOT models/), so its scripted score can be compared with the analytic-tile model.

    python design/legacy/pipeline_check.py <candidate key> [n_tiles]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen  # noqa: E402
from build_model import bowl_rest_and_rim, fmt, surface_tiles  # noqa: E402

key = sys.argv[1]; n_tiles = int(sys.argv[2]) if len(sys.argv) > 2 else 200
p = json.loads((HERE / "candidates.json").read_text())[key]
stl = HERE / "stl" / f"catcher_{key}.stl"
if not stl.exists():
    stl.parent.mkdir(exist_ok=True); gen.write_stl(p, stl)
mesh = trimesh.load(stl)
tiles = surface_tiles(mesh, n_tiles)
rest_bm, rim, _ = bowl_rest_and_rim(mesh)
rest = gen.rest_and_rim(p)[0]   # build_model's finder ignores a wide flat floor (uses slice min radius) -> use analytic
# reuse the analytic writer for the arm/inertia, then swap the collision geoms and sites
scene, info = gen.write_mjcf(p, f"{key}_kmeans", stl_path=stl)
xml = gen.OUT / f"nero_catcher_{key}_kmeans.xml"
txt = xml.read_text()
lines = [l for l in txt.split("\n") if '<geom class="cup_col"' not in l and 'name="cup_center"' not in l and 'name="cup_rim"' not in l]
i = next(k for k, l in enumerate(lines) if 'mesh="cup"' in l and "visual" in l)
pad = re.match(r"\s*", lines[i]).group(0)
new = [f'{pad}<geom class="cup_col" name="cup_col{j}" type="{t}" size="{fmt(s)}" pos="{fmt(c)}" quat="{fmt(q)}"/>'
       for j, (t, s, c, q) in enumerate(tiles)]
new += [f'{pad}<site name="cup_center" pos="0 0 {rest:.4f}" size="0.004" rgba="0 1 0 1"/>',
        f'{pad}<site name="cup_rim" pos="0 0 {rim:.4f}" size="0.004" rgba="1 0 0 1"/>']
lines[i + 1:i + 1] = new
xml.write_text("\n".join(lines))
print(f"{key}: k-means tiles {len(tiles)}, build_model rest {rest_bm*1000:.1f} mm (analytic, used: {rest*1000:.1f}), rim {rim*1000:.1f} mm -> {scene}")
