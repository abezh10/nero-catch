"""Printed mass of a cup, from OrcaSlicer: Bambu P1S, Bambu PLA Basic, 0.20 mm Standard (2 walls, 15% infill), tree
supports on (profiles in design/print/). Reports the cup's own filament; support is listed apart and left out.

    python scripts/design/slice_mass.py design/star/stl/star_r3_best_mm.stl          # STL in mm
    python scripts/design/slice_mass.py design/star/designs/r3_loft.json --thin      # design code, thin wall (THIN_T)
    python scripts/design/slice_mass.py --fit 20      # refit catch/star_cup.py PRINT_FIT (r3 + 20 random loft cups)
Needs `bash env/setup.sh orcaslicer` (OrcaSlicer 2.5.4 in .cache/orcaslicer).
"""
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from catch import star_cup as SC  # noqa: E402

ORCA = ROOT / ".cache" / "orcaslicer"
PROFILES = ROOT / "design" / "print"


def slice_g(stl):
    """-> (cup g, support g) for an STL in mm."""
    with tempfile.TemporaryDirectory() as d:
        proc = json.loads((PROFILES / "standard_0.20mm.json").read_text()) | {"enable_support": "1"}
        (Path(d) / "process.json").write_text(json.dumps(proc))
        libs = ":".join(str(ORCA / "hostlib" / x) for x in ("ffmpeg", "usr/lib/x86_64-linux-gnu", "lib/x86_64-linux-gnu"))
        cmd = [ORCA / "squashfs-root/bin/orca-slicer", "--load-settings", f"{PROFILES / 'bambu_p1s.json'};{Path(d) / 'process.json'}",
               "--load-filaments", PROFILES / "bambu_pla_basic.json", "--ensure-on-bed", "--arrange", "1", "--slice", "0",
               "--export-statistics", "--outputdir", d, stl]
        r = subprocess.run([str(c) for c in cmd], env=dict(os.environ, LD_LIBRARY_PATH=libs), capture_output=True, text=True)
        f = Path(d) / "plate_1.statistics.json"
        if not f.exists():
            sys.exit(f"OrcaSlicer failed on {stl}:\n{(r.stdout + r.stderr)[-2000:]}")
        fil = json.loads(f.read_text())["summary"]["filaments"][0]
        return fil["model"]["weight"], fil["support"]["weight"]


def design_stl(u, thin, path):
    solid = SC.mesh(u, wall_t=SC.THIN_T if thin else SC.WALL_T)[1]
    solid.apply_scale(1000.0)
    solid.export(path)
    return path


def fit(n, jobs):
    """Slice r3 and n random printable loft cups, both walls; least squares for SC.PRINT_FIT (SC.print_features)."""
    import jax
    us = [SC.to_loft(json.loads((ROOT / "design/star/designs/r3_best.json").read_text())["u"])]
    for k in jax.random.split(jax.random.PRNGKey(1), 500):
        if len(us) > n:
            break
        u = np.asarray(SC.random_code(k, 0.25, family="loft"))
        if SC.printable(u)[0]:
            us.append(u)
    X = np.array([np.asarray(SC.print_features(u), float) for u in us])
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(jobs) as pool:
        for mode, thin in (("normal", False), ("thin", True)):
            stls = [design_stl(u, thin, Path(d) / f"{mode}_{i}.stl") for i, u in enumerate(us)]
            g = np.array([m for m, _ in pool.map(slice_g, stls)])
            c = np.linalg.lstsq(X, g, rcond=None)[0]
            err = X @ c / g - 1
            print(f'"{mode}": ({c[0]:.2f}, {c[1]:.4f}, {c[2]:.4f}, {c[3]:.4f}),   # {len(us)} cups, {g.min():.0f}-{g.max():.0f} g, '
                  f'fit within {np.abs(err).max() * 100:.1f}% (r3 {g[0]:.1f} g)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*", help="STL files (mm) or design JSONs with 'u'")
    ap.add_argument("--thin", action="store_true", help="design JSONs: export with the thin wall (SC.THIN_T)")
    ap.add_argument("--fit", type=int, default=0, help="refit SC.PRINT_FIT on r3 + this many random printable loft cups (20)")
    ap.add_argument("--jobs", type=int, default=4, help="slices at once")
    a = ap.parse_args()
    if a.fit:
        fit(a.fit, a.jobs)
    with tempfile.TemporaryDirectory() as d:
        for p in map(Path, a.inputs):
            note = ""
            if p.suffix == ".json":
                u = np.array(json.loads(p.read_text())["u"], np.float32)
                mode = "thin" if a.thin else "normal"
                note = f"  (quick model {float(SC.mass_g(u, print_mode=mode)):.0f} g, {mode} wall)"
                p = design_stl(u, a.thin, Path(d) / (p.stem + ".stl"))
            m, s = slice_g(p)
            print(f"{p.stem}: {m:.1f} g printed, support {s:.1f} g left out{note}", flush=True)


if __name__ == "__main__":
    main()
