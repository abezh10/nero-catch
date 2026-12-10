"""Record how the trained policy brings the catcher to the ball, for catcher-shape co-design.

Runs the webcam policy (full realism) and saves, per throw and per control step:
  cup body (mount) world pose, ball world position/velocity, plus per-throw ball radius/mass and outcome.
design/legacy/replay_eval.py then replays the recorded cup motion (kinematically) against any catcher shape,
so the shape is scored on the policy's real aim errors, approach directions and catching motion.

    python scripts/eval/record_catches.py --run e2_stereo_ft_s --catcher e2 --n 2048 --fps 60 --spin_model magnus
Writes runs/catch_records/<run>_<tag>.npz
"""
import argparse, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
import catch.cam_env as ce  # noqa: E402
import diagnose as dg  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2_stereo_ft_s"); ap.add_argument("--catcher", default="e2")
    ap.add_argument("--n", type=int, default=2048); ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--spin_model", default="magnus"); ap.add_argument("--tracker", default="ekf6")
    ap.add_argument("--set", default="", help="tracker constants K=V,K=V")
    ap.add_argument("--tag", default="60fps")
    a = ap.parse_args()
    for kv in filter(None, a.set.split(",")):
        k, v = kv.split("="); setattr(ce, k, float(v))
    path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
    env = dg.make_env(a.catcher, tracker=a.tracker, spin_model=a.spin_model, fps=a.fps)
    policy = load_policy(path, env.observation_size, env.action_size)
    cb = env.cup_body

    def episode(key):
        st = env.reset(key)

        def body(c, k):
            st, alive = c
            act, _ = policy(st.obs[None], k)
            st2 = env.step(st, act[0])
            d = st2.pipeline_state
            out = (d.xpos[cb], d.xquat[cb], d.qpos[env.adr:env.adr + 3], d.qvel[env.vadr:env.vadr + 3],
                   alive.astype(jp.float32), st2.metrics["caught"] * alive)
            return (st2, alive & (st2.done < 0.5)), out
        _, outs = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, dg.STEPS))
        return outs + (st.info["c_rball"], st.info["c_mb"], st.info["c_cdrag"], st.info["c_spin"], st.info["c_sr"])
    outs = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(a.seed), a.n))
    cup_p, cup_q, bp, bv, alive, caught, rb, mb, cd, spin, sr = [np.asarray(o) for o in outs]
    out = ROOT / "runs" / "catch_records" / f"{a.run}_{a.tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cup_p=cup_p, cup_q=cup_q, bp=bp, bv=bv, alive=alive, caught=caught.sum(1) > 0,
                        radius=rb, mass=mb, cdrag=cd, spin=spin, solref_d=sr, spin_model=a.spin_model,
                        dt=float(env.ctrl_dt), policy=label, catcher=a.catcher)
    print(f"{out}: {a.n} throws, caught {np.mean(caught.sum(1) > 0) * 100:.1f}% (dt {env.ctrl_dt})")


if __name__ == "__main__":
    main()
