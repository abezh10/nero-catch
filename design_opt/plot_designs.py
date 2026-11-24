"""Cross-section drawings of parametric designs (XZ: thrower on the left, hood on the right; YZ), ball at rest.

    python design_opt/plot_designs.py out.png label1=<json params or key in candidates.json> ...
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen  # noqa: E402


def in_sector(th, ta, tb):
    return (th - ta) % (2 * math.pi) <= (tb - ta) + 1e-9


def draw(ax, p, plane="xz", title=""):
    S, p = gen.surfaces(p)
    angs = (0.0, math.pi) if plane == "xz" else (math.pi / 2, -math.pi / 2)
    for th, sgn in zip(angs, (1, -1)):
        for name, poly, ta, tb in S:
            if not in_sector(th, ta, tb):
                continue
            poly = np.asarray(poly); out = gen._outer(poly, gen.WALL_T)
            col = {"bowl": "k", "lip": "tab:red", "hood": "tab:blue", "roof": "tab:purple"}[name]
            ax.fill(np.r_[poly[:, 0], out[::-1, 0]] * 1000 * sgn, np.r_[poly[:, 1], out[::-1, 1]] * 1000, color=col, lw=0)
        rf = S[0][1][0, 0]
        ax.fill([0, rf * 1000 * sgn, rf * 1000 * sgn, 0], [20, 20, 17, 17], color="k")
    ax.fill([-19.5, 19.5, 19.5, -19.5], [0, 0, 19, 19], color="0.6")
    if p.get("cap") and p["hood_h"] > 0:
        rt, zt = p["r_mouth"] + p["hood_lean"], p["z_rim"] + p["hood_h"]
        ax.fill([-rt, rt, rt, -rt], [zt, zt, zt + 2.5, zt + 2.5], color="tab:purple")
    rest, rim = gen.rest_and_rim(p)
    ax.add_patch(plt.Circle((0, rest * 1000), gen.BALL_R * 1000, fill=False, color="yellowgreen", lw=1.5))
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlim(-95, 95); ax.set_ylim(-5, 250)
    ax.set_title(title, fontsize=9)
    if plane == "xz":
        ax.annotate("", xy=(-30, 150), xytext=(-75, 230), arrowprops=dict(arrowstyle="->", color="orange"))
        ax.text(-92, 236, "ball ~60 deg\n(tilt 0)", fontsize=7, color="orange")


def main():
    out = sys.argv[1]
    cands = json.loads((gen.ROOT / "design_opt" / "candidates.json").read_text()) if (gen.ROOT / "design_opt" / "candidates.json").exists() else {}
    items = []
    for a in sys.argv[2:]:
        lab, val = a.split("=", 1)
        items.append((lab, cands[val] if val in cands else (getattr(gen, val) if hasattr(gen, val) else json.loads(val))))
    fig, axs = plt.subplots(2, len(items), figsize=(3.3 * len(items), 8.5), squeeze=False)
    for c, (lab, p) in enumerate(items):
        m = gen.mass_cal_g(gen.repair(p))
        draw(axs[0, c], p, "xz", f"{lab}  XZ (thrower <- | -> hood)\n~{m:.0f} g")
        draw(axs[1, c], p, "yz", f"{lab}  YZ")
    plt.tight_layout(); plt.savefig(out, dpi=90)
    print("wrote", out)


if __name__ == "__main__":
    main()
