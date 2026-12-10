"""Gallery charts (PNG). Run in WSL with the training venv (needs matplotlib, mujoco):
    python docs/gallery/_build/make_charts.py
Palette: reference data-viz palette, first three categorical slots (validated all-pairs) + slot 4 where 4 series.
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "gallery" / "charts"; OUT.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#8a8984"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]   # slots 1,2,3 + violet (slot 7) for a 4th, non-adjacent to blue in use

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2.0})


def evals(run, offset=0):
    rows = list(csv.DictReader(open(ROOT / "runs/rl" / run / "metrics.csv")))
    ev = [(int(r["step"]) + offset, float(r["eval/episode_caught"]), float(r.get("eval/episode_reached") or 0))
          for r in rows if r.get("eval/episode_caught")]
    return np.array(ev)


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none"))
    ax.plot([x], [y], "o", ms=8, color=color, mec=SURF, mew=2, zorder=5)


def pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))


def chart_webcam_progress():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    series = [("Mono webcam (v2t_cam)", evals("v2t_cam"), S[2]),
              ("Stereo, first recipe (scratch)", evals("v2t_stereo_scratch"), S[1]),
              ("Stereo + measured arm + v2 inputs", np.vstack([evals("v2t_stereo_v2"), evals("v2t_stereo_v2b", 72_089_600)]), S[0])]
    for name, ev, c in series:
        ax.plot(ev[:, 0] / 1e6, ev[:, 1] * 100, color=c, label=name)
        i = int(np.argmax(ev[:, 1])); end_label(ax, ev[i, 0] / 1e6, ev[i, 1] * 100, f"best {ev[i,1]*100:.1f}%", c, 8)
    ax.axhline(67.6, color=REF, lw=1.2, ls=(0, (4, 3)))
    ax.text(2, 69, "perfect-information policy, 67.6% (upper reference)", color=INK2, fontsize=9.5)
    ax.axvline(72.09, color=REF, lw=0.8, ls=":")
    ax.text(74, 3, "resumed after eGPU unplug", color=INK2, fontsize=9, rotation=90, va="bottom")
    ax.set_xlabel("training steps (millions)"); ax.set_ylabel("eval catch rate, full realism"); pct(ax)
    ax.set_ylim(0, 75); ax.set_xlim(0, 330)
    ax.set_title("Webcam policies on catcher v2t: catch rate during training")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.88))
    fig.text(0.01, 0.005, "Soft ball contact (before the 2026-11-23 fix). Each eval = 2048 throws.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "training_webcam_v2t.png", dpi=110); plt.close(fig)


def v2t_control():
    """Run C: crashed at 10.5M steps (2026-11-23), resumed from its 6.55M checkpoint as v2t_stereo_v2c_s_r."""
    a = evals("v2t_stereo_v2c_s")
    r = ROOT / "runs/rl/v2t_stereo_v2c_s_r/metrics.csv"
    if not r.exists():
        return a
    b = evals("v2t_stereo_v2c_s_r", 6_553_600)
    b = b[b[:, 0] > 6_553_600] if len(b) else b
    return np.vstack([a[a[:, 0] <= 6_553_600], b]) if len(b) else a


def chart_v3_vs_v2t():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ft_s = evals("v3_stereo_ft_s")
    best_step = ft_s[int(np.argmax(ft_s[:, 1])), 0]
    series = [("v3, soft contact (ball passes through roof)", evals("v3_stereo_ft"), S[1]),
              ("v3, realistic contact", ft_s, S[0]),
              ("v3, realistic + privileged critic", evals("v3_stereo_pc_s", best_step), S[3]),
              ("v2t, realistic contact (control)", v2t_control(), S[2])]
    for name, ev, c in series:
        if len(ev) == 0:
            continue
        ax.plot(ev[:, 0] / 1e6, ev[:, 1] * 100, color=c, label=name, marker="o" if len(ev) < 3 else None, ms=6)
        end_label(ax, ev[-1, 0] / 1e6, ev[-1, 1] * 100, f"{ev[-1,1]*100:.1f}%", c)
    ax.set_xlabel("fine-tuning steps (millions)"); ax.set_ylabel("eval catch rate, full realism"); pct(ax)
    ax.set_ylim(0, 30)
    ax.set_title("New catcher v3 vs v2t, before and after the contact fix")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.005, "All start from the best v2t webcam policy.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "training_v3_vs_v2t.png", dpi=110); plt.close(fig)


def grouped_bars(fname, title, groups, series, ylabel, note, ymax=100):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for k, (name, vals, c) in enumerate(series):
        xs = x - 0.4 + w * (k + 0.5)
        ax.bar(xs, vals, w - 0.03, color=c, label=name, zorder=3)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + ymax * 0.012, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x, groups); ax.set_ylabel(ylabel); pct(ax); ax.set_ylim(0, ymax)
    ax.grid(axis="x", visible=False); ax.set_title(title); ax.legend(loc="upper right")
    fig.text(0.01, 0.005, note, color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=110); plt.close(fig)


def chart_designs_static():
    rows = [("v3 (printed, with roof)", 0.00), ("v2t (hooded)", 0.29), ("compact_1 (optimized)", 0.39),
            ("rigid_1 (optimized)", 0.52), ("rigidE2_2 (round 2, trained on)*", 0.57),
            ("hoodM_2 (your script, ~284 g)*", 0.60), ("hoodB_2 as buildable (no loose lid)*", 0.19),
            ("liner30_1 + foam liner (optimized)", 0.87)]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.4))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] * 100 for r in rows], 0.6, color=S[0], zorder=3)
    for yi, (n, v) in zip(y, rows):
        ax.text(v * 100 + 1, yi, f"{v*100:.0f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.set_title("Static catch test: catcher held still in the ball's path")
    ax.set_xlabel("catch rate (best 3 holding angles, 1.5 cm aim error, realistic contact)")
    fig.text(0.01, 0.005, "Held-out throws. *tested at tilts up to 60°, others up to 45°.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "designs_static.png", dpi=110); plt.close(fig)


def chart_e2():
    """Webcam policy fine-tuned on the round-2 rigid winner (e2), vs the v2t control and the (unbuildable) hood h1c."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    e2 = evals("e2_stereo_ft_s")
    best = e2[int(np.argmax(e2[:, 1])), 0]
    series = [("e2 = rigidE2_2 catcher", e2, S[0]),
              ("e2 + privileged critic (from e2 best)", evals("e2_stereo_pc_s", int(best)), S[3]),
              ("v2t (previous best catcher)", v2t_control(), S[2]),
              ("h1c = hoodB_2 (not buildable: loose lid)", evals("h1c_stereo_ft_s"), S[1])]
    for name, ev, c in series:
        if len(ev) == 0:
            continue
        ax.plot(ev[:, 0] / 1e6, ev[:, 1] * 100, color=c, label=name)
        if "privileged" in name:   # starts from e2's best policy: label its latest eval instead
            end_label(ax, ev[-1, 0] / 1e6, ev[-1, 1] * 100, f"latest {ev[-1,1]*100:.1f}%", c, -10)
        else:
            i = int(np.argmax(ev[:, 1])); end_label(ax, ev[i, 0] / 1e6, ev[i, 1] * 100, f"best {ev[i,1]*100:.1f}%", c, 8)
    ax.set_xlabel("fine-tuning steps (millions)"); ax.set_ylabel("eval catch rate, full realism"); pct(ax)
    ax.set_ylim(0, 50)
    ax.set_title("Webcam policy on the new rigid catcher (realistic contact)")
    ax.legend(loc="lower right")
    fig.text(0.01, 0.005, "All start from the best v2t webcam policy. Each eval = 2048 throws.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "training_e2.png", dpi=110); plt.close(fig)


def chart_sysid():
    """Real arm step responses vs the sim before/after system identification."""
    import mujoco
    stem = str(ROOT / "rig/arm/logs/20261121_235032_L1")
    sys.argv = ["fit_arm.py", stem]
    sys.path.insert(0, str(ROOT / "rig" / "arm"))
    import fit_arm as F
    fit = json.load(open(stem + "_fit.json"))
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_v2t.xml")); d = mujoco.MjData(m)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, j in zip(axes, (2, 5)):
        segs = [s for s in F.segs_for(j) if "step+" in s[0]]
        name, t, cmd, q = segs[0]
        a = j - 1; kp0, kv0 = m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 2]
        f = fit[f"J{j}"]
        q_real = (q - np.median(q[t < 0.25])) * 1000
        old = F.simulate(m, d, j, t, cmd, 0, 0.0, kp0, kv0, 1.0, 1.0) * 1000
        new = F.simulate(m, d, j, t, cmd, int(round(f["delay_s"] / 0.002)), f["tau_s"], kp0, kv0, f["kp"] / kp0, f["kv"] / kv0) * 1000
        c = (cmd[:, a] - cmd[0, a]) * 1000
        ax.plot(t, c, color=REF, lw=1.2, ls=(0, (4, 3)), label="command")
        ax.plot(t, old, color=S[1], label=f"old sim guess (RMS {f['rms_nominal_mrad']:.1f} mrad)")
        ax.plot(t, new, color=S[2], label=f"fitted sim (RMS {f['rms_mrad']:.1f} mrad)")
        ax.plot(t, q_real, color=S[0], label="real arm")
        ax.set_xlim(0.2, 0.9); ax.set_title(f"Joint {j}: {name.split('_')[-1]} rad step")
        ax.set_xlabel("time (s)"); ax.set_ylabel("joint angle change (mrad)"); ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("System identification: real Nero arm vs simulator", fontweight="bold")
    fig.text(0.01, 0.005, "Measured over CAN at 200 Hz with the 110 g catcher cup. Fit: ~70 ms command filter + stiff servo.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "sysid_step_response.png", dpi=110); plt.close(fig)


def chart_hood_opt():
    logs = [(ROOT / "design/legacy/logs/hood_hoodA.jsonl", "start: v3 without roof", S[0]),
            (ROOT / "design/legacy/logs/hood_hoodB.jsonl", "start: v3 as printed", S[1])]
    fig, ax = plt.subplots(figsize=(9, 4.4)); any_ = False
    for path, name, c in logs:
        if not path.exists():
            continue
        R = [json.loads(l) for l in open(path)]
        if not R:
            continue
        gens = sorted({r["gen"] for r in R})
        best = np.maximum.accumulate([max(r["s"] for r in R if r["gen"] == g) for g in gens])
        ax.plot(gens, best * 100, color=c, label=name); any_ = True
        end_label(ax, gens[-1], best[-1] * 100, f"{best[-1]*100:.0f}%", c)
    if not any_:
        plt.close(fig); return
    ax.axhline(4.4, color=REF, lw=1.2, ls=(0, (4, 3))); ax.text(0.2, 5.5, "printed v3: 4%", color=INK2, fontsize=9.5)
    ax.set_xlabel("CMA-ES generation (12 designs each)"); ax.set_ylabel("best static catch rate so far"); pct(ax)
    ax.set_ylim(0, max(60, ax.get_ylim()[1])); ax.legend(loc="lower right")
    ax.set_title("Optimizing your parametric hooded catcher (21 knobs)")
    fig.text(0.01, 0.005, "In-sample score: 30 throws x 15 holding settings, 1.5 cm aim error, realistic contact.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "hood_optimizer.png", dpi=110); plt.close(fig)


# ---- Star cup (current best, 2026-12-10). Numbers are read from runs/eval/*.out and runs/rl/<run>/metrics.csv. ----
TEACHER = ("star_teacher_s", "policy given the true ball state (r2 cup)")


def cam_catch(name):
    """Every webcam catch rate (%) in a runs/eval/ log, in order."""
    return [float(x) for x in re.findall(r"\[cam\s*\] catch\s+([\d.]+)%", (ROOT / "runs/eval" / name).read_text())]


def best_eval(run):
    """(step, catch %) of the best eval; the last one on ties, as train_mjx.py picks params_best.pkl."""
    ev = evals(run); i = np.flatnonzero(ev[:, 1] == ev[:, 1].max())[-1]
    return int(ev[i, 0]), ev[i, 1] * 100


def teacher_line(ax, x):
    v = best_eval(TEACHER[0])[1]
    ax.axhline(v, color=REF, lw=1.2, ls=(0, (4, 3)))
    ax.text(x, v + 1, f"{TEACHER[1]}: {v:.1f}%", color=INK2, fontsize=9.5)
    return v


def chart_star_training():
    """The star-cup chain: each run restores the previous run's checkpoint, so x = training steps along the chain."""
    kinds = [("one policy for a family of cups (scored on random cups around the last winner)", S[0]),
             ("specialist for one cup", S[1]), ("round 4: family with internal ribs (dropped)", S[2])]
    runs = [("star_sc1_s", "round 1", 0, (22, 23)), ("star_sc2_s", "round 2", 0, (66, 74)),   # (label x in M steps, y in %)
            ("star_spec_s", "r2 specialist", 1, (78, 89)), ("star_sc3_s", "round 3", 0, (100, 75.5)),
            ("star_spec3_s", "r3 specialist", 1, (130, 92)), ("star_sc4_s", "round 4 (ribs)", 2, (158, 65))]
    fig, ax = plt.subplots(figsize=(10, 5.2)); start, seen = {}, set()
    for run, name, kind, (tx, ty) in runs:
        restore = Path(json.load(open(ROOT / "runs/rl" / run / "config.json"))["restore"])
        parent = restore.parent.name
        offset = 0 if parent not in start else start[parent] + (
            best_eval(parent)[0] if restore.stem == "params_best" else int(restore.stem.split("_")[1]))
        start[run] = offset
        ev = evals(run); label, c = kinds[kind]
        ax.plot((ev[:, 0] + offset) / 1e6, ev[:, 1] * 100, color=c, marker="o", ms=4,
                label=None if kind in seen else label); seen.add(kind)
        step, v = best_eval(run)
        ax.plot([(step + offset) / 1e6], [v], "o", ms=9, color=c, mec=SURF, mew=2, zorder=5)
        ax.text(tx, ty, f"{name}: best {v:.1f}%", fontsize=9.5, color=INK)
    teacher_line(ax, 2)
    ax.set_xlabel("training steps along the chain (millions; round 1 starts from the e2 policy)")
    ax.set_ylabel("eval catch rate, full realism"); pct(ax); ax.set_ylim(0, 105)
    ax.set_title("Star-cup training runs, each starting from the one before")
    ax.legend(loc="lower right", fontsize=9.5)
    fig.text(0.01, 0.005, "Each eval = 2048 throws at full realism. Family and specialist runs are scored on different cups:"
             " compare like with like. Large dots = each run's best eval.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "training_star.png", dpi=110); plt.close(fig)


def chart_generations():
    """Best catch rate of each cup generation (webcam policy, full realism, realistic contact), with its throw count."""
    star, e2 = cam_catch("final_headtohead.out")

    def best(run):
        return best_eval(run)[1], f"best of {len(evals(run))}\nevals x 2048"
    rows = [("v3\nhand-made", *best("v3_stereo_ft_s"), 0), ("v2t\nhand-made", *best("v2t_stereo_v2c_s_r"), 0),
            ("e2\noptimizer", *best("e2_stereo_ft_s"), 0), ("e2\nsame cup", e2, "2048", 1),
            ("star r1\nfamily policy", cam_catch("star_sc2_r1best.out")[0], "1024*", 1),
            ("star r2", cam_catch("star_r2.out")[0], "1024*", 1), ("star r3", star, "2048", 1)]
    eras = [("30 fps webcams, 6-state tracker (to 2026-11-25)", "#b9b8b3"), ("60 fps webcams, spin-aware tracker", S[0])]
    fig, ax = plt.subplots(figsize=(10, 5.4)); x = np.arange(len(rows))
    for era, (label, c) in enumerate(eras):
        xs = [i for i, r in enumerate(rows) if r[3] == era]
        ax.bar(xs, [rows[i][1] for i in xs], 0.62, color=c, label=label, zorder=3)
    for i, (_, v, n, _) in enumerate(rows):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
        ax.text(i, v + 6.2, n if "best" in n else f"n = {n}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    teacher_line(ax, -0.4)
    ax.set_xticks(x, [r[0] for r in rows]); ax.set_ylabel("catch rate, full realism"); pct(ax); ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False); ax.legend(loc="upper left", bbox_to_anchor=(0, 0.92), fontsize=9.5)
    ax.set_title("Catch rate by cup generation: each cup with its best webcam policy")
    fig.text(0.01, 0.005, "n = test throws. 30 fps bars: best of the run's training evals (optimistic).  *Count not logged;"
             " 1024 inferred from run time.  Standard error ~1 point at n = 1024.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "catch_by_generation.png", dpi=110); plt.close(fig)


def chart_sense_sweep():
    """runs/eval/sense_sweep.out: the round-3 system with smaller calibration / detection errors (same 1024 throws)."""
    names = {("1", "1"): "today's simulated errors", ("0.33", "1"): "calibration 3x better", ("0", "1"): "perfect calibration",
             ("1", "0.5"): "detection 2x better", ("1", "0"): "perfect detection",
             ("0.33", "0.5"): "calibration 3x + detection 2x better", ("0", "0"): "perfect calibration + detection"}
    rows = re.findall(r"calib ([\d.]+) det ([\d.]+) : .*?catch\s+([\d.]+)%", (ROOT / "runs/eval/sense_sweep.out").read_text())
    n = 1024
    fig, ax = plt.subplots(figsize=(9, 4.4)); y = np.arange(len(rows))[::-1]
    v = np.array([float(r[2]) for r in rows]); se = 100 * np.sqrt(v / 100 * (1 - v / 100) / n)
    ax.errorbar(v, y, xerr=se, fmt="o", ms=8, color=S[0], mec=SURF, mew=2, elinewidth=1.5, capsize=0, zorder=4)
    for yi, vi in zip(y, v):
        ax.text(vi + 1.6, yi, f"{vi:.1f}%", va="center", fontsize=10, color=INK)
    ax.axvline(v[0], color=GRID, lw=1.2, zorder=1)
    t = best_eval(TEACHER[0])[1]
    ax.axvline(t, color=REF, lw=1.2, ls=(0, (4, 3)))
    ax.text(t - 0.3, y[1], f"policy given the\ntrue ball state (r2 cup)\n{t:.1f}%", color=INK2, fontsize=9, ha="right",
            va="center")
    ax.set_yticks(y, [names.get(r[:2], f"calib {r[0]}, det {r[1]}") for r in rows]); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(82, 100); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:.0f}%"))
    ax.grid(axis="y", visible=False); ax.set_xlabel("catch rate, full realism")
    ax.set_title("Round-3 system with smaller sensing errors")
    fig.text(0.01, 0.005, f"The same {n} throws in every row; bars = \u00b11 standard error. '3x better' = errors scaled to 1/3.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "sense_sweep.png", dpi=110); plt.close(fig)


def chart_camera_spacing():
    """runs/eval/baseline_sweep.out: stereo camera spacing 1.2-3.0 m, today's sensing vs better sensing (1024 throws)."""
    rows = re.findall(r"baseline ([\d.]+) m calib ([\d.]+) det ([\d.]+) : .*?catch\s+([\d.]+)%",
                      (ROOT / "runs/eval/baseline_sweep.out").read_text())
    series = [(("1", "1"), "today's calibration and detection", S[0]),
              (("0.33", "0.5"), "calibration 3x + detection 2x better", S[1])]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for key, name, c in series:
        pts = sorted((float(r[0]), float(r[3])) for r in rows if r[1:3] == key)
        xs, vs = zip(*pts)
        ax.plot(xs, vs, color=c, marker="o", ms=8, mec=SURF, mew=2, label=name)
        for xi, vi in pts:
            ax.annotate(f"{vi:.1f}%", (xi, vi), xytext=(0, 9 if c == S[1] else -15), textcoords="offset points",
                        ha="center", fontsize=9.5, color=INK)
    ax.axvline(1.2, color=GRID, lw=1.2, zorder=1); ax.text(1.23, 94, "chosen: 1.2 m", color=INK2, fontsize=9.5)
    ax.set_xticks([1.2, 1.8, 2.4, 3.0], ["1.2 m", "1.8 m", "2.4 m", "3.0 m"]); ax.set_xlim(1.0, 3.2)
    ax.set_ylim(60, 96); pct(ax); ax.set_xlabel("distance between the two webcams"); ax.set_ylabel("catch rate, full realism")
    ax.legend(loc="lower left"); ax.set_title("Round-3 system: stereo camera spacing")
    fig.text(0.01, 0.005, "1024 throws per point (standard error ~1 point). Cameras ~1.2 m behind the arm, aimed 0.9 m down "
             "the throw line.", color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "camera_spacing.png", dpi=110); plt.close(fig)


def chart_diagnosis():
    """runs/rl/e2_stereo_ft_s/diagnose.out: the 43% webcam policy (cup e2, 30 fps) with one realism factor changed."""
    rows = dict((k, float(v)) for k, v in re.findall(r"^\s+(\w+)\s+caught\s+([\d.]+)%",
                                                     (ROOT / "runs/rl/e2_stereo_ft_s/diagnose.out").read_text(), re.M))
    names = [("cam1", "one webcam instead of two"), ("fps60", "60 fps instead of 30"),
             ("arm_nominal", "arm exactly as measured"), ("calib_perfect", "perfect camera calibration"),
             ("noise0", "perfect ball detector"), ("lat20", "latency fixed at 20 ms"),
             ("spin0", "no spin on the ball"), ("ideal", "ideal sensing, nominal arm")]
    vals = [rows[k] for k, _ in names]
    fig, ax = plt.subplots(figsize=(9, 4.4)); y = np.arange(len(names))
    ax.barh(y, vals, 0.62, color=[S[1] if k == "spin0" else S[0] for k, _ in names], zorder=3)
    for yi, v in zip(y, vals):
        ax.text(v + 1, yi, f"{v:.1f}%", va="center", fontsize=10, color=INK)
    ax.axvline(rows["base"], color=INK2, lw=1.2, zorder=4)
    ax.text(rows["base"] + 0.8, len(names) - 0.45, f"as trained: {rows['base']:.1f}%", color=INK2, fontsize=9.5)
    ax.set_yticks(y, [n for _, n in names]); ax.set_xlim(0, 105); ax.set_ylim(-0.6, len(names) - 0.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False); ax.set_xlabel("catch rate, everything else as trained (full realism)")
    ax.set_title("The 43% webcam policy: one factor changed at a time")
    fig.text(0.01, 0.005, "Cup e2, 30 fps webcams, realistic contact. Same policy and the same 2048 throws in every row.",
             color=INK2, fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "diagnosis.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    chart_webcam_progress(); chart_v3_vs_v2t()
    grouped_bars("difficulty_sweep.png", "Best webcam policy across realism levels (512 throws each)",
                 ["ideal sensing\n(d = 0)", "halfway\n(d = 0.5)", "full realism\n(d = 1)"],
                 [("previous stereo run", [37.9, 27.1, 11.7], S[1]), ("measured arm + v2 inputs", [54.9, 46.5, 24.4], S[0])],
                 "catch rate", "Soft ball contact (before the fix).", ymax=70)
    grouped_bars("contact_fix.png", "The contact bug: same policies, soft vs realistic ball contact",
                 ["v2t policy on v2t", "v3 policy on v3"],
                 [("soft contact (ball sinks 40 mm)", [23.0, 12.1], S[1]), ("realistic contact (11 mm)", [19.1, 0.0], S[0])],
                 "catch rate, full realism", "256 throws each. v3's catches all came from the ball passing through its roof.", ymax=30)
    chart_designs_static(); chart_hood_opt(); chart_e2()
    chart_star_training(); chart_generations(); chart_sense_sweep(); chart_camera_spacing(); chart_diagnosis()
    try:
        chart_sysid()
    except Exception as e:  # noqa: BLE001
        print("sysid chart skipped:", e)
    print("charts:", sorted(p.name for p in OUT.glob("*.png")))
