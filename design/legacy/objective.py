"""Design fitness = scripted catch rate (static catcher, IK placement) averaged the way RL would use the design.

score = mean catch fraction over the best K (tilt, aim) settings, every throw with a 3-D aim error of sigma `err` cm,
        unreachable throws count as misses, minus a mild mass penalty (0.05 per 100 g above 100 g).
Contact model: 'stiff' ball (-150000 -71, COR ~0.75, ~15 mm max penetration at 6.7 m/s; no tunnelling through 3 mm
tiles) by default; 'base' = the project's current ball (-20000 -28) which tunnels through thin walls at >~4.5 m/s.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fasteval import ROOT, aim_errors, apply_contact, evaluate, make_throws  # noqa: E402
import gen  # noqa: E402

CONTACTS = {"base": None, "stiff": (-150000.0, -71.0)}
LINERS = {None: None, "e50": "e50", "e30": "e30"}


def liner_solref(ball_sr, e):
    k = -ball_sr[0] if ball_sr is not None else 20000.0
    z = -np.log(e) / np.sqrt(np.pi ** 2 + np.log(e) ** 2)
    return (-k, -2 * z * np.sqrt(k))


def load(scene, contact="stiff", liner=None, liner_prefix="cup_col"):
    model = mujoco.MjModel.from_xml_path(str(scene))
    sr = CONTACTS[contact]
    apply_contact(model, sr, None if liner is None else liner_solref(sr, liner), liner_prefix)
    return model


def score_scene(scene, n=30, tilts=(0, 15, 30), aims=(-15, 0, 15), err=1.5, k_best=3, contact="stiff", liner=None,
                mode="full", liner_prefix="cup_col", errs=None):
    """errs: tuple of aim errors (cm) -> mean over errors of the top-k settings at that error (default: just `err`)."""
    model = load(scene, contact, liner, liner_prefix)
    errs_cm = tuple(errs) if errs else (err,)
    throws, aerr = make_throws(n), aim_errors(n)
    settings = [(t, a, e) for e in errs_cm for t in tilts for a in aims]
    res = evaluate(model, settings, throws, aerr, mode)
    s = np.mean([np.mean(sorted((c / nn for (t, a, e), (c, r, nn) in res.items() if e == ec), reverse=True)[:k_best])
                 for ec in errs_cm])
    return float(s), res


def score_params(p, name, mass_pen=0.05, **kw):
    scene, info = gen.write_mjcf(p, name)
    s, res = score_scene(scene, **kw)
    m = info["mass_g"]
    return s - mass_pen * max(0.0, m - 100) / 100, s, res, info
