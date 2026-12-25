"""Printed mass of a cup, estimated the way a slicer counts plastic: slice the solid into layers and, in each layer, fill
the walls (perimeters), thin gaps and top/bottom skins solid and the rest at the infill density. Vase mode prints one
outer perimeter per layer above solid bottom layers. It skips supports, brim, seams and flow details.

Checked against the two cups we printed and weighed: v2 (110 g) and v3 (120 g) come out 12% and 17% heavier than
this estimate for 2 walls and 15% infill. "On your printer" multiplies by CAL = 1.14, which matches both prints to 2%.

    python scripts/design/print_mass.py design/star/designs/r3_best.json        # a design code (radial or loft)
    python scripts/design/print_mass.py design/star/stl/star_r3_best_mm.stl     # or an STL (mm or metres)
Prints the mass for a few common print profiles; --walls/--infill/--line/--layer/--top_bottom/--material/--vase set one.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import shapely
import trimesh
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DENSITY = {"PLA": 1.24, "PETG": 1.27, "ABS": 1.04, "ASA": 1.07, "TPU": 1.21}   # g/cm3
CAL = 1.14   # real / estimated mass of the printed v2 (110 g) and v3 (120 g), 2 walls, 15% infill


def layers(m, layer):
    """Cross-section (shapely geometry, mm) at the middle of every layer."""
    z = np.arange(m.bounds[0, 2] + layer / 2, m.bounds[1, 2], layer)
    out = []
    for p in m.section_multiplane([0, 0, 0], [0, 0, 1], z):
        out.append(shapely.union_all(p.polygons_full) if p is not None and len(p.polygons_full) else shapely.Polygon())
    return out


def printed_mass(m, walls=2, infill=0.15, line=0.45, layer=0.2, top_bottom=4, material="PLA", vase=False, sections=None):
    """-> dict(grams, solid_grams, vase_ok). m: trimesh solid in mm."""
    P = sections if sections is not None else layers(m, layer)
    rho = DENSITY[material] / 1000                                    # g/mm3
    area = 0.0
    vase_ok = True
    for i, p in enumerate(P):
        if p.is_empty:
            continue
        if vase and i >= top_bottom:                                  # one outer loop, about 0.9 x a rectangle's flow
            polys = list(getattr(p, "geoms", [p]))
            vase_ok &= len(polys) == 1
            area += sum(q.exterior.length for q in polys) * line * 0.9
            continue
        inner = p.buffer(-walls * line, join_style="mitre")
        wide = inner.buffer(-line).buffer(line)                       # thinner than ~2 lines: gap fill, solid
        lo, hi = max(0, i - top_bottom), min(len(P), i + top_bottom + 1)
        covered = shapely.intersection_all([P[j] for j in range(lo, hi) if j != i]) if hi - lo == 2 * top_bottom + 1 \
            else shapely.Polygon()                                    # first/last layers: all skin
        sparse = wide.intersection(covered)
        area += p.area - sparse.area + infill * sparse.area
    return dict(grams=area * layer * rho, solid_grams=m.volume * DENSITY[material] / 1000, vase_ok=vase_ok)


def load(path):
    if path.endswith(".stl"):
        m = trimesh.load(path)
        if m.extents.max() < 2:                                       # an STL in metres
            m.apply_scale(1000)
        return m
    from catch import star_cup as SC
    import jax.numpy as jp
    u = np.asarray(json.loads(Path(path).read_text())["u"], np.float32)
    solid = SC.mesh(jp.asarray(u))[1]
    return trimesh.Trimesh(solid.vertices * 1000, solid.faces)        # metres -> mm


PROFILES = [("2 walls, 15% infill", {}), ("3 walls, 15% infill", dict(walls=3)), ("2 walls, 0% infill", dict(infill=0.0)),
            ("vase mode, 0.45 mm line", dict(vase=True)), ("vase mode, 0.8 mm line", dict(vase=True, line=0.8))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="design JSON with 'u' or an STL in mm")
    ap.add_argument("--walls", type=int); ap.add_argument("--infill", type=float); ap.add_argument("--line", type=float)
    ap.add_argument("--layer", type=float); ap.add_argument("--top_bottom", type=int)
    ap.add_argument("--material", choices=list(DENSITY)); ap.add_argument("--vase", action="store_true")
    a = ap.parse_args()
    m = load(a.model)
    one = {k: v for k, v in vars(a).items() if k != "model" and v not in (None, False)}
    profiles = [("your settings", one)] if one else PROFILES
    sec = {}
    print(f"{a.model}: solid volume {m.volume / 1000:.1f} cm3, height {m.bounds[1, 2] - m.bounds[0, 2]:.0f} mm,"
          f" watertight {m.is_watertight}")
    for name, kw in profiles:
        layer = kw.get("layer", 0.2)
        sec.setdefault(layer, layers(m, layer))
        r = printed_mass(m, sections=sec[layer], **kw)
        note = "" if r["vase_ok"] else "  (not vase-printable: some layers have more than one loop)"
        print(f"  {name:28s} {r['grams']:6.1f} g, on your printer ~{r['grams'] * CAL:4.0f} g"
              f"   ({r['grams'] / r['solid_grams'] * 100:3.0f}% of solid {kw.get('material', 'PLA')}, {r['solid_grams']:.0f} g){note}")


if __name__ == "__main__":
    main()
