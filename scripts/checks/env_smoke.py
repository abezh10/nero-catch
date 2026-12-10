"""Smoke test + throughput: random and zero actions in CatchEnv for both catchers."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from catch.legacy.env import CatchEnv

for catcher in ("v1", "v2"):
    env = CatchEnv(catcher, seed=0)
    obs, _ = env.reset()
    assert obs.shape == (41,) and np.all(np.isfinite(obs)), obs
    steps, eps, t0, rets, succ = 0, 0, time.time(), [], 0
    ret = 0.0
    while eps < 30:
        a = env.action_space.sample() if eps % 2 else np.zeros(7)
        obs, r, term, trunc, info = env.step(a)
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
        ret += r; steps += 1
        if term or trunc:
            eps += 1; rets.append(ret); succ += info["is_success"]; ret = 0.0; env.reset()
    dt = time.time() - t0
    print(f"{catcher}: {steps/dt:,.0f} env steps/s on one core ({steps} steps, {eps} episodes), "
          f"mean return {np.mean(rets):.2f}, successes {succ}, ep len {steps/eps:.0f} steps")
