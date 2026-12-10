"""Checks for the free-form layer: zero field reproduces the base design; random fields stay buildable.

    python design/legacy/ffd_test.py
"""
import json, sys, tempfile, time
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen, ffd  # noqa: E402
import replay_eval as rv  # noqa: E402

ROOT = HERE.parents[1]


def ffd_scene(p, coef, name):
    p = gen.repair(p)
    fld = ffd.Field(coef)
    return gen.write_mjcf(p, name, deform=lambda g: ffd.deform_geoms(g, fld)), fld


def export_stl(p, fld, out_path):
    """Deformed, merged, watertight single solid (mm). Returns (n_bodies_before_union, watertight, volume_cm3)."""
    import trimesh, manifold3d  # noqa: F401
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.stl"
        gen.write_stl(gen.repair(p), raw)
        mesh = trimesh.load(raw)
    parts = mesh.split(only_watertight=False)
    out = []
    for part in parts:
        v, f = trimesh.remesh.subdivide_to_size(part.vertices, part.faces, max_edge=0.003)
        out.append(trimesh.Trimesh(fld.map(v), f, process=True))
    u = trimesh.boolean.union(out, engine="manifold") if len(out) > 1 else out[0]
    u.apply_scale(1000.0)
    u.export(out_path)
    return len(parts), len(u.split(only_watertight=False)), bool(u.is_watertight), u.volume / 1000.0


def main():
    base = json.loads((HERE / "candidates.json").read_text())["rigidE2_2"]
    _, ref_site, _ = rv.cup_geoms_from_scene(ROOT / "models/scene_e2.xml")
    rec = rv.Records(rv.REC, ref_site=ref_site)
    idx = np.random.default_rng(0).permutation(rec.usable)[:500]
    rng = np.random.default_rng(1)
    cases = [("zero", np.zeros((8, 6)))] + [(f"rand{a:g}_{k}", ffd.random_coef(rng, amp_mm=a)) for a in (4, 8) for k in range(3)]
    for tag, coef in cases:
        t = time.time()
        (scene, info), fld = ffd_scene(base, coef, f"ffdtest_{tag}")
        gs, site, ballp = rv.cup_geoms_from_scene(scene)
        model = rv.build_replay_model(gs, site, ballp, np.array([0, 0, ref_site[2] - site[2]]))
        data = mujoco.MjData(model)
        ok = np.array([rv.replay_one(model, data, rec, i) for i in idx])
        line = f"{tag:9s} replay {ok.mean()*100:5.1f}%  tiles {info['n_geoms']}"
        if tag in ("zero", "rand8_0"):
            nb, nu, wt, vol = export_stl(base, fld, HERE / "stl" / f"ffdtest_{tag}_mm.stl")
            line += f" | STL: {nb} raw solids -> {nu} body after union, watertight {wt}, {vol:.0f} cm3"
        print(line + f"  [{time.time()-t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
