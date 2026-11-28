"""Check the webcam env: tracker accuracy and how an existing policy does with camera-based observations.

    python scripts/eval/cam_check.py --run v2t_gpu --n 128
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v2t_gpu")
    ap.add_argument("--params", default="best")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()
    env = CatchCamMJX("v2t")
    path, label = newest_params(ROOT / "runs/rl" / a.run, a.params)
    policy = load_policy(path, env.observation_size, env.action_size)
    print("policy", label, flush=True)

    def one_step(st, key):
        act, _ = policy(st.obs[None], key)
        st2 = env.step(st, act[0])
        d = st2.pipeline_state
        bp_true = d.qpos[env.adr:env.adr + 3]
        bp_est, bv_est = env._ball_now(st2.info, d.time)
        c = env._cup(d)[0]
        err = jp.linalg.norm(bp_est - bp_true)
        verr = jp.linalg.norm(bv_est - d.qvel[env.vadr:env.vadr + 3])
        return st2, (err, verr, jp.linalg.norm(bp_true - c), st2.metrics["caught"], st2.metrics["reached"],
                     st2.done, st2.info["c_init"], d.time)

    def episode(key):
        k0, k1 = jax.random.split(key)
        st = env.reset(k0)

        def body(carry, k):
            st, alive = carry
            st2, out = one_step(st, k)
            alive2 = alive & (st2.done < 0.5)
            return (st2, alive2), out + (alive,)
        _, outs = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(k1, 260))
        return outs

    t0 = time.time()
    run = jax.jit(jax.vmap(episode))
    err, verr, dist, caught, reached, done, init, tt, alive = [np.asarray(x) for x in run(jax.random.split(jax.random.PRNGKey(3), a.n))]
    print(f"compiled+ran {a.n} episodes in {time.time()-t0:.0f} s", flush=True)
    alive = alive.astype(bool)
    caught = (caught * alive).sum(1) > 0
    reached = (reached * alive).sum(1) > 0
    first_init = np.array([tt[i][np.argmax(init[i])] if init[i].any() else np.nan for i in range(a.n)])
    print(f"tracker first lock: median {np.nanmedian(first_init)*1000:.0f} ms after release; never locked: {np.isnan(first_init).mean()*100:.0f}%")
    for lo, hi in [(1.0, 3.0), (0.5, 1.0), (0.2, 0.5), (0.06, 0.2)]:
        mask = alive & (dist >= lo) & (dist < hi)
        e, v = err[mask], verr[mask]
        print(f"ball {lo:.2f}-{hi:.2f} m from catcher: position error median {np.median(e)*100:5.1f} cm  "
              f"p90 {np.percentile(e,90)*100:5.1f} cm | velocity error median {np.median(v):.2f} m/s")
    print(f"existing policy with webcam observations: caught {caught.mean()*100:.1f}%  reached {reached.mean()*100:.1f}%  (n={a.n})")


if __name__ == "__main__":
    main()
