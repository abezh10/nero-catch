"""Star-cup (catch/star_cup.py) tools: build the MJCF template, check designs, export STL, plot sections.

    python design/star/star_build.py --template            # models/nero_catcher_star.xml + scene_star.xml (216 tiles)
    python design/star/star_build.py --check 12            # random designs: tiles / rest point / mass / single watertight solid
    python design/star/star_build.py --check 12 --family loft   # same for random loft designs, + SC.printable()
    python design/star/star_build.py --loft_figure         # figures/loft_examples.png: r3 as a loft code + leaning/hooked variants
    python design/star/star_build.py --export code.json name   # STL (mm) of one design
    python design/star/star_build.py --export code.json name --thin   # same with the thin wall (SC.THIN_T, ~half the mass)
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import jax, jax.numpy as jp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "design" / "legacy")]
from catch import star_cup as sc  # noqa: E402
import gen  # noqa: E402


def g_per_cm3():
    """gen.py's calibration: generated volume scaled so the v3-like design is the printed 120 g."""
    return gen.mass_cal_g(gen.V3_LIKE) / gen.volume_cm3(gen.V3_LIKE)


def geoms_of(u):
    pos, quat, size, fp, fs = [np.asarray(a) for a in sc.tiles(jp.asarray(u))]
    out = [(f"cup_col_w{i}", "box", list(s), p, q) for i, (p, q, s) in enumerate(zip(pos, quat, size))]
    out.append(("cup_col_floor", "cylinder", [float(fs[0]), float(fs[1])], fp, np.array([1.0, 0, 0, 0])))
    return out


def write_model(u, name, out_dir=ROOT / "models"):
    """MJCF for one design (also the template for shape-conditioned training: tile COUNT is what matters)."""
    rest = np.asarray(sc.rest_point(jp.asarray(u)))
    mass = float(sc.mass_g(jp.asarray(u), g_per_cm3())) / 1000 + 0.008
    scene, info = gen.write_mjcf(gen.V3_LIKE, f"_star_tmp_{name}", mass_kg=mass, deform=lambda g: geoms_of(u))
    cat = gen.OUT / f"nero_catcher__star_tmp_{name}.xml"
    txt = cat.read_text()
    txt = re.sub(r'meshdir="[^"]*"', 'meshdir="assets"', txt)
    txt = re.sub(r'<site name="cup_center" pos="[^"]*"', f'<site name="cup_center" pos="{rest[0]:.4f} 0 {rest[2]:.4f}"', txt)
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"nero_catcher_{name}.xml").write_text(txt, encoding="utf-8")
    sc_txt = (ROOT / "models" / "scene_v3.xml").read_text().replace("nero_catcher_v3.xml", f"nero_catcher_{name}.xml")
    (out_dir / f"scene_{name}.xml").write_text(sc_txt, encoding="utf-8")
    for f in (cat, scene):
        f.unlink(missing_ok=True)
    return out_dir / f"scene_{name}.xml", dict(mass_g=round(mass * 1000 - 8, 1), rest_mm=round(rest[2] * 1000, 1))


def check(u, thin=False):
    wall, solid = sc.mesh(jp.asarray(u), wall_t=sc.THIN_T if thin else sc.WALL_T)
    parts = solid.split(only_watertight=False)
    ok, why = sc.printable(u)
    return dict(printable=ok, why=why, bodies=len(parts), watertight=bool(solid.is_watertight), vol_cm3=round(solid.volume * 1e6, 1),
                mass_g=round(float(sc.mass_g(jp.asarray(u), g_per_cm3())), 1),
                printed_g=round(float(sc.mass_g(jp.asarray(u), print_mode="thin" if thin else "normal")), 1),
                rest_mm=round(float(sc.rest_point(jp.asarray(u))[2]) * 1000, 1),
                width_mm=round(2 * float(np.max(np.hypot(solid.vertices[:, 0], solid.vertices[:, 1]))) * 1000, 1),
                height_mm=round(float(solid.vertices[:, 2].max()) * 1000, 1), solid=solid)


def plot_sections(us, labels, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(us), figsize=(3.2 * len(us), 3.6))
    for ax, u, lab in zip(np.atleast_1d(axs), us, labels):
        s = np.linspace(0, 1, 80)
        for th, col in ((0.0, "C3"), (np.pi, "C0"), (np.pi / 2, "0.6")):   # back/front: x at y = 0; side: y
            P = np.asarray(sc.surface(jp.asarray(u), jp.full(80, th), jp.asarray(s)))
            ax.plot((P[:, 1] if th == np.pi / 2 else P[:, 0]) * 1000, P[:, 2] * 1000, color=col)
        rest = np.asarray(sc.rest_point(jp.asarray(u))) * 1000
        ax.add_patch(plt.Circle((rest[0], rest[2]), 33.5, fill=False, ls="--", color="g"))
        ax.set_aspect("equal"); ax.set_xlim(-100, 100); ax.set_ylim(0, 210); ax.set_title(lab, fontsize=9)
        ax.axhline(20, color="k", lw=0.5)
    fig.suptitle("star cups: back (+x, red) / front (-x, blue) / side (grey) sections, ball at rest (green)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110)


def plot_rings(us, labels, path):
    """Ring view: top row 3D (the wall, and the NS control rings at s = k/(NS-1)), bottom row the y = 0 cut
    (back +x, front -x) with the ball at rest."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    th = np.linspace(0, 2 * np.pi, 97)
    s = np.linspace(0, 1, 61)
    fig = plt.figure(figsize=(4.2 * len(us), 8.4))
    for i, (u, lab) in enumerate(zip(us, labels)):
        uj = jp.asarray(u)
        S = np.asarray(sc.surface(uj, th[None, :], s[:, None])) * 1000                  # (n_s, n_th, 3)
        ax = fig.add_subplot(2, len(us), i + 1, projection="3d")
        ax.plot_surface(S[..., 0], S[..., 1], S[..., 2], color="#9ec5e8", alpha=0.35, linewidth=0)
        for sk in np.linspace(0, 1, sc.NS):
            C = np.asarray(sc.surface(uj, th, np.full_like(th, sk))) * 1000
            ax.plot(C[:, 0], C[:, 1], C[:, 2], color="#1f5f99", lw=1.3)
        ax.set_box_aspect((1, 1, 1)); ax.set_xlim(-95, 95); ax.set_ylim(-95, 95); ax.set_zlim(0, 190)
        ax.view_init(elev=24, azim=-130); ax.set_title(lab, fontsize=9)
        ax = fig.add_subplot(2, len(us), len(us) + i + 1)
        for j in (0, len(th) // 2):
            ax.plot(S[:, j, 0], S[:, j, 2], color="#1f5f99", lw=2)
        rest = np.asarray(sc.rest_point(uj)) * 1000
        ax.add_patch(plt.Circle((rest[0], rest[2]), 33.5, fill=False, ls="--", color="#666"))
        ok, why = sc.printable(u)
        ax.set_title("printable" if ok else "not printable:\n" + "\n".join(why), fontsize=8)
        ax.set_aspect("equal"); ax.set_xlim(-100, 100); ax.set_ylim(0, 210); ax.grid(alpha=0.3)
        ax.set_xlabel("x (mm, thrower at -x)"); ax.set_ylabel("z (mm)")
    fig.suptitle("Loft star cups: rings (blue) joined up the wall; y = 0 cut below, ball at rest dashed", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--template_rib", action="store_true")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--export", nargs=2, default=None)
    ap.add_argument("--family", default="radial", choices=["radial", "loft"], help="--check: design family")
    ap.add_argument("--thin", action="store_true", help="--export: thin wall (SC.THIN_T) instead of SC.WALL_T")
    ap.add_argument("--loft_figure", action="store_true")
    a = ap.parse_args()
    if a.template:
        u = np.full(sc.N_CODE, 0.5)
        scene, info = write_model(u, "star")
        print("template", scene, info)
    if a.template_rib:
        scene, info = write_model(np.full(sc.N_CODE_RIB, 0.5), "star_rib")
        print("template", scene, info)
    if a.check:
        keys = jax.random.split(jax.random.PRNGKey(0), a.check)
        us = [np.asarray(sc.random_code(k, family=a.family)) for k in keys]
        for i, u in enumerate(us):
            r = check(u); r.pop("solid")
            print(i, r, flush=True)
        plot_sections(us[:6], [f"random {i}" for i in range(6)], HERE / "figures" / "star_random.png")
    if a.loft_figure:
        r3 = sc.to_loft(json.loads((ROOT / "design/star/designs/r3_best.json").read_text())["u"])
        lean, hook = r3.copy(), r3.copy()
        lean[sc.N_CODE:sc.N_CODE + sc.NS] = 0.5 - np.linspace(0, 0.5, sc.NS)          # rings lean toward the thrower
        hook[sc.N_CODE + sc.NS:] = np.array([1, 2, 3, 5.0, 4.0]) / 5 / sc.HK_MAX         # top ring lower ...
        hook[sc.NS - 1:sc.NT * sc.NS:sc.NS] -= 0.45                                      # ... and smaller: hooked lip
        both = hook.copy(); both[sc.N_CODE:sc.N_CODE + sc.NS] = lean[sc.N_CODE:sc.N_CODE + sc.NS]
        plot_rings([r3, lean, hook, both], ["r3 as a loft code (same cup)", "r3, rings leaning toward the thrower",
                                            "r3, top ring lower and smaller: hooked lip", "both"], HERE / "figures" / "loft_examples.png")
    if a.export:
        u = np.array(json.loads(Path(a.export[0]).read_text())["u"])
        r = check(u, a.thin)
        out = HERE / "stl" / f"star_{a.export[1]}{'_thin' if a.thin else ''}_mm.stl"
        r["solid"].apply_scale(1000.0); r["solid"].export(out)
        r.pop("solid"); print(out, r)


if __name__ == "__main__":
    main()
