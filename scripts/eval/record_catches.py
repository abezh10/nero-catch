"""Record a policy's throws on a fixed set of throws: how the cup moves, where the ball goes, and the outcome.

Runs the webcam policy (full realism) and saves, per throw and per 10 ms control step: cup body (mount) world pose,
cup centre (`cup_center` site), ball position/velocity, arm joint angles, the policy's (deterministic) action and
whether the ball is inside the cup, plus per-throw ball radius/mass/drag/spin and the outcome.
  - scripts/eval/calm_metrics.py turns a record into catch rate + how much the cup moved;
  - scripts/eval/compare_runs.py compares two records made on the same throws (same --seed and --n);
  - design/legacy/replay_eval.py replays the recorded cup motion against other catcher shapes.

    python scripts/eval/record_catches.py                     # the default record: e2_stereo_ft_s on cup e2
    python scripts/eval/record_catches.py --run star_spec3_s --catcher star --design design/star/designs/r3_best.json \\
        --tracker magnus --seed 2024 --tag r3                 # the current best, on final_headtohead's 2048 throws
    ... --env "obs=v3,reward=v2"                              # extra CatchCamMJX arguments (for new env versions)
Writes runs/catch_records/<run>_<tag>.npz
"""
import argparse, json, pickle, sys
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
import catch.cam_env as ce  # noqa: E402
from catch import star_cup as SC  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402


def parse_env(s):
    """'obs=v3,cushion=0' -> {'obs': 'v3', 'cushion': 0.0} (numbers become floats, true/false booleans)."""
    out = {}
    for kv in filter(None, s.split(",")):
        k, v = kv.split("=")
        try:
            v = float(v)
        except ValueError:
            v = {"true": True, "false": False}.get(v.lower(), v)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2_stereo_ft_s"); ap.add_argument("--catcher", default="e2")
    ap.add_argument("--design", default=None, help="star design JSON (catcher star)")
    ap.add_argument("--n", type=int, default=2048); ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--spin_model", default="magnus"); ap.add_argument("--tracker", default="ekf6")
    ap.add_argument("--set", default="", help="tracker constants K=V,K=V")
    ap.add_argument("--env", default="", help="extra CatchCamMJX arguments K=V,K=V")
    ap.add_argument("--params", default=None, help="checkpoint to use instead of the run's best")
    ap.add_argument("--tag", default="60fps")
    a = ap.parse_args()
    for kv in filter(None, a.set.split(",")):
        k, v = kv.split("="); setattr(ce, k, float(v))
    u = None if a.design is None else np.asarray(json.loads(Path(a.design).read_text())["u"], np.float32)
    kw = dict(difficulty="full", n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff",
              tracker=a.tracker, spin_model=a.spin_model, fps=a.fps, star_code=u)
    env = ce.CatchCamMJX(a.catcher, **{**kw, **parse_env(a.env)})
    if a.params:
        path, label = Path(a.params), Path(a.params).name
    else:
        path, label = newest_params(ROOT / "runs/rl" / a.run, "best")
    with path.open("rb") as f:   # inputs the checkpoint was trained on (a v2 policy runs on v3 inputs minus the 6 extras)
        mean = pickle.load(f)[0].mean
    n_in = (mean["state"] if isinstance(mean, dict) else mean).shape[-1]
    policy = load_policy(path, n_in, env.action_size)
    keep = np.arange(n_in)   # the inputs the checkpoint reads
    if getattr(env, "star_loft", False) and env.observation_size - n_in == SC.N_CODE_LOFT - SC.N_CODE:
        at = n_in - (6 if env.obs_ver == "v3" else 0)   # radial checkpoint on a loft cup: skip the loft numbers,
        keep = np.r_[:at, at + SC.N_CODE_LOFT - SC.N_CODE:env.observation_size]   # as train_mjx's warm start places them
    cb, site = env.cup_body, env.site

    def episode(key):
        st = env.reset(key)

        def body(c, k):
            st, alive = c
            act, _ = policy(st.obs[None, keep], k)
            st2 = env.step(st, act[0])
            d = st2.pipeline_state
            bp = d.qpos[env.adr:env.adr + 3]
            if env.star:
                ins = SC.inside(st.info["c_star"], d.xmat[cb].T @ (bp - d.xpos[cb]))
            else:
                ins = jp.linalg.norm(bp - d.site_xpos[site]) < 0.06
            out = (d.xpos[cb], d.xquat[cb], d.site_xpos[site], bp, d.qvel[env.vadr:env.vadr + 3], d.qpos[:7], act[0],
                   ins & alive, alive.astype(jp.float32), st2.metrics["caught"] * alive)
            return (st2, alive & (st2.done < 0.5)), out
        _, outs = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, env.episode_steps))
        return outs + (st.info["c_rball"], st.info["c_mb"], st.info["c_cdrag"], st.info["c_spin"], st.info["c_sr"])
    run = jax.jit(jax.vmap(episode))
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(a.seed), a.n))
    chunks = [run(k) for k in np.array_split(keys, max(1, a.n // 256))]
    outs = [np.concatenate([np.asarray(c[i]) for c in chunks]) for i in range(len(chunks[0]))]
    cup_p, cup_q, cup_c, bp, bv, qpos, act, inside, alive, caught, rb, mb, cd, spin, sr = outs
    out = ROOT / "runs" / "catch_records" / f"{a.run}_{a.tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, cup_p=cup_p, cup_q=cup_q, cup_c=cup_c, bp=bp, bv=bv, qpos=qpos, act=act, inside=inside,
                        alive=alive, caught=caught.sum(1) > 0, radius=rb, mass=mb, cdrag=cd, spin=spin, solref_d=sr,
                        spin_model=a.spin_model, dt=float(env.ctrl_dt), policy=label, catcher=a.catcher,
                        design=a.design or "", seed=a.seed, env=a.env, tracker=a.tracker)
    print(f"{out}: {a.n} throws, caught {np.mean(caught.sum(1) > 0) * 100:.1f}% (policy {label}, seed {a.seed})")


if __name__ == "__main__":
    main()
