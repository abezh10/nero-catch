"""Teacher-student distillation (DAgger) for the camera policy.

Teacher: a policy trained with sense="perfect" (sees the true ball state; catch/cam_env.py). Student: the normal
camera policy (tracker estimate only). Each iteration rolls out the STUDENT's own throws (with a decaying chance
of executing the teacher's action instead, so early data covers good catches too), labels every visited state
with the teacher's action (computed from the perfect-sensing view of the SAME simulator state), and regresses the
student's action mean onto it. The student starts from a camera policy; the best student (by catch rate on
held-out throws, student acting alone) is saved in the normal checkpoint format, so PPO can continue from it.

    python scripts/train/distill.py --teacher runs/rl/T/params_best.pkl --student runs/rl/S/params_best.pkl \
        --catcher star --star_code design.json --name distill_x
"""
import argparse, functools, json, pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
import optax
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
from catch.cam_env import CatchCamMJX  # noqa: E402

STEPS = 260


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True); ap.add_argument("--student", required=True)
    ap.add_argument("--catcher", default="star"); ap.add_argument("--star_code", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--beta0", type=float, default=0.0, help="initial chance of executing the teacher's action")
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--mb", type=int, default=8192); ap.add_argument("--n_eval", type=int, default=2048)
    ap.add_argument("--cushion", type=float, default=0.0)
    a = ap.parse_args()
    out = ROOT / "runs/rl" / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus",
              fps=60.0, cushion=a.cushion)
    if a.star_code:
        kw["star_code"] = json.loads(Path(a.star_code).read_text())["u"]
    env_s = CatchCamMJX(a.catcher, difficulty="full", sense="cam", **kw)
    env_t = CatchCamMJX(a.catcher, difficulty="full", sense="perfect", **kw)
    nets = ppo_networks.make_ppo_networks(env_s.observation_size, env_s.action_size,
                                          preprocess_observations_fn=running_statistics.normalize,
                                          policy_hidden_layer_sizes=(256,) * 3, value_hidden_layer_sizes=(256,) * 3)
    T = pickle.load(open(a.teacher, "rb")); S = pickle.load(open(a.student, "rb"))
    norm_s, pol_s = S[0], S[1]
    loc = lambda norm, pol, o: nets.policy_network.apply(norm, pol, o)[..., :env_s.action_size]

    def rollout(pol, key, beta, n):
        """n throws, student acting (teacher action with prob beta). Returns student obs, teacher loc, alive, caught."""
        keys = jax.random.split(key, n)

        def ep(k):
            st = env_s.reset(k)

            def body(c, kk):
                s, alive = c
                o_s = s.obs
                o_t = env_t._obs(s.pipeline_state, s.info)
                lt = loc(T[0], T[1], o_t); ls = loc(norm_s, pol, o_s)
                use_t = jax.random.uniform(kk) < beta
                act = jp.tanh(jp.where(use_t, lt, ls))
                s2 = env_s.step(s, act)
                return (s2, alive & (s2.done < 0.5)), (o_s, lt, alive, s2.metrics["caught"] * alive)
            _, (o, lt, al, ca) = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(k, STEPS))
            return o, lt, al, ca.sum() > 0
        return jax.vmap(ep)(keys)
    rollout = jax.jit(rollout, static_argnums=(3,))

    opt = optax.adam(a.lr); opt_state = opt.init(pol_s)

    @jax.jit
    def train_step(pol, opt_state, o, lt, w):
        def loss_fn(p):
            ls = loc(norm_s, p, o)
            # match the executed action (tanh) closely + keep the raw mean near the teacher's
            l = jp.sum((jp.tanh(ls) - jp.tanh(lt)) ** 2, -1) + 0.05 * jp.sum((ls - lt) ** 2, -1)
            return jp.sum(l * w) / jp.maximum(jp.sum(w), 1.0)
        l, g = jax.value_and_grad(loss_fn)(pol)
        up, opt_state = opt.update(g, opt_state, pol)
        return optax.apply_updates(pol, up), opt_state, l

    eval_key = jax.random.PRNGKey(4242)

    def evaluate(pol, teacher=False):
        o, lt, al, ca = rollout(pol, eval_key, 1.0 if teacher else 0.0, a.n_eval)
        return float(np.mean(np.asarray(ca)))
    t0 = time.time()
    ev0 = evaluate(pol_s)
    print(f"[{a.name}] teacher alone {evaluate(pol_s, True)*100:.1f}%  student start {ev0*100:.1f}%"
          f"  [{time.time()-t0:.0f}s]", flush=True)
    best = ev0                                   # never hand on a student worse than the one we started from
    with open(out / "params_best.pkl", "wb") as f:
        pickle.dump(jax.device_get(S), f)
    rng = np.random.default_rng(0)
    for it in range(a.iters):
        t = time.time()
        beta = a.beta0 * max(0.0, 1 - it / (0.6 * a.iters))
        o, lt, al, ca = rollout(pol_s, jax.random.PRNGKey(1000 + it), beta, a.envs)
        o = o.reshape(-1, o.shape[-1]); lt = lt.reshape(-1, lt.shape[-1]); w = al.reshape(-1).astype(jp.float32)
        keep = np.flatnonzero(np.asarray(w) > 0)
        ls_ = []
        for ep_ in range(a.epochs):
            rng.shuffle(keep)
            for i in range(0, len(keep) - a.mb + 1, a.mb):
                idx = jp.asarray(keep[i:i + a.mb])
                pol_s, opt_state, l = train_step(pol_s, opt_state, o[idx], lt[idx], w[idx])
                ls_.append(float(l))
        ev = evaluate(pol_s)
        msg = (f"[{a.name}] iter {it:3d}  beta {beta:.2f}  rollout catch {float(np.mean(np.asarray(ca)))*100:5.1f}%"
               f"  loss {np.mean(ls_):.4f}  EVAL student catch {ev*100:5.1f}%  [{time.time()-t:.0f}s]")
        print(msg, flush=True)
        params = (norm_s, pol_s) + tuple(S[2:])
        with open(out / f"params_{it:04d}.pkl", "wb") as f:
            pickle.dump(jax.device_get(params), f)
        if ev >= best:
            best = ev
            with open(out / "params_best.pkl", "wb") as f:
                pickle.dump(jax.device_get(params), f)
    print(f"[{a.name}] best student {best*100:.1f}%  ({(time.time()-t0)/60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
