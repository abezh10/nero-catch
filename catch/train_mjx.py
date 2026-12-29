"""GPU training: Brax PPO on the MJX catching environment.

    python -m catch.train_mjx --catcher v1 --envs 8192 --steps 120_000_000 --name v1_gpu

Writes runs/rl/<name>/: metrics.csv (training + eval curves), params_<step>.pkl (policy + normalizer),
params_best.pkl (highest eval catch rate), train.log.
"""
from __future__ import annotations

import argparse
import functools
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

if "device_put_replicated" not in vars(jax):
    # brax 0.14 still calls this; JAX 0.12 removed it. Single-GPU equivalent: add a leading device axis.
    def _device_put_replicated(x, devices):
        return jax.tree.map(lambda a: jax.device_put(jnp.stack([jnp.asarray(a)] * len(devices)), devices[0]), x)
    jax.device_put_replicated = _device_put_replicated

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from catch.mjx_env import CatchMJX, wrap_fresh_light
from catch import star_cup as SC

ROOT = Path(__file__).resolve().parents[1]


def priv_restore(env, restore, name, n_envs=256, n_steps=260):
    """Turn a checkpoint trained with plain (array) observations into one for the privileged critic:
    the policy and its normalizer stats are kept as they are under "state"; the critic's extra inputs get
    normalizer stats measured from a rollout of the restored policy (a fresh normalizer can't be used, because
    brax's running stats share one sample count, which is already huge, so new stats would never move)."""
    from brax.training.acme import running_statistics
    norm, pol_params = restore[0], restore[1]
    n = norm.mean.shape[-1]
    net = ppo_networks.make_ppo_networks(n, env.action_size, preprocess_observations_fn=running_statistics.normalize,
                                         policy_hidden_layer_sizes=(256, 256, 256), value_hidden_layer_sizes=(256, 256, 256))
    policy = ppo_networks.make_inference_fn(net)((norm, pol_params), deterministic=True)
    reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
    st = reset(jax.random.split(jax.random.PRNGKey(123), n_envs))
    xs, key = [], jax.random.PRNGKey(7)
    for i in range(n_steps):
        key, k = jax.random.split(key)
        act, _ = policy(st.obs["state"], k)
        st = step(st, act)
        xs.append(np.asarray(st.obs["privileged_state"][:, n:]))
    X = np.concatenate(xs)
    m_e, v_e = X.mean(0), np.maximum(X.var(0), 0.25 ** 2)   # extras are hand-scaled ~unit; floor keeps rare flags (held, in-cup) from blowing up
    cnt = float(norm.count.hi) * 2.0 ** 32 + float(norm.count.lo) if hasattr(norm.count, "hi") else float(norm.count)
    var_old = np.asarray(norm.summed_variance) / cnt
    mean = {"state": norm.mean, "privileged_state": jnp.concatenate([jnp.asarray(norm.mean), jnp.asarray(m_e, norm.mean.dtype)])}
    var_p = np.concatenate([var_old, v_e])
    summed = {"state": norm.summed_variance, "privileged_state": jnp.asarray(var_p * cnt, norm.mean.dtype)}
    std = {"state": norm.std, "privileged_state": jnp.asarray(np.sqrt(var_p), norm.mean.dtype)}
    new_norm = norm.replace(mean=mean, summed_variance=summed, std=std)
    print(f"[{name}] privileged critic: {X.shape[1]} extra inputs, normalizer stats from {X.shape[0]:,} samples "
          f"(|mean| max {np.abs(m_e).max():.2f}, std range {np.sqrt(v_e).min():.3f}-{np.sqrt(v_e).max():.2f})", flush=True)
    return (new_norm, pol_params) + tuple(restore[2:])


def extend_obs_restore(restore, n_new, name, at=None):
    """Checkpoint with n_old inputs -> n_new inputs (new inputs inserted at index `at`, default appended, e.g. the
    catcher shape code):
    first-layer weights for the new inputs start at 0 (the restored policy behaves exactly as before), and the
    normalizer gets mean 0 / std 1 for them (they are already unit-scaled; brax's running stats share one huge
    sample count, so they would barely move from whatever they start at)."""
    norm = restore[0]
    n_old = norm.mean.shape[-1]
    k = n_new - n_old
    cnt = float(norm.count.hi) * 2.0 ** 32 + float(norm.count.lo) if hasattr(norm.count, "hi") else float(norm.count)
    at = n_old if at is None else at
    ins = lambda x, fill: jnp.concatenate([x[:at], jnp.full((k,) + x.shape[1:], fill, x.dtype), x[at:]])
    new_norm = norm.replace(mean=ins(norm.mean, 0.0), summed_variance=ins(norm.summed_variance, cnt),
                            std=ins(norm.std, 1.0))

    def pad(p):
        p = jax.tree_util.tree_map(lambda x: x, p)
        h0 = dict(p["params"]["hidden_0"])
        h0["kernel"] = ins(h0["kernel"], 0.0)
        return {"params": dict(p["params"], hidden_0=h0)}
    print(f"[{name}] restore: observation {n_old} -> {n_new} inputs ({k} new at {at}, zero weight)", flush=True)
    return (new_norm, pad(restore[1]), pad(restore[2])) + tuple(restore[3:])


def residual_init(network_factory, obs_size, action_size, seed, noise=0.05):
    """Fresh policy for a residual on the catch planner: zero last layer (mean residual 0) and exploration noise
    `noise`, so training starts from the planner alone. -> restore tuple with a fresh normalizer (use a fresh critic)."""
    from brax.training.acme import running_statistics, specs
    net = network_factory(obs_size, action_size, preprocess_observations_fn=running_statistics.normalize)
    pol = net.policy_network.init(jax.random.PRNGKey(seed))
    last = pol["params"]["hidden_3"]                   # outputs: mean, then raw std (std = softplus(raw) + 0.001)
    bias = jnp.concatenate([jnp.zeros(action_size), jnp.full(action_size, float(np.log(np.expm1(noise - 0.001))))])
    pol = {"params": {**pol["params"], "hidden_3": {"kernel": jnp.zeros_like(last["kernel"]), "bias": bias}}}
    norm = running_statistics.init_state(specs.Array((obs_size,), jnp.dtype("float32")))
    return norm, pol, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catcher", default="v1")
    ap.add_argument("--fps", type=float, default=30.0, help="cam env: camera frame rate")
    ap.add_argument("--shape_amp", type=float, default=0.0,
                    help="cam env: shape-conditioned training - each throw gets a random free-form catcher (radial "
                         "displacement field, coefficients ~ N(0, amp mm)); the policy sees the shape code")
    ap.add_argument("--shape_zero_frac", type=float, default=0.2, help="fraction of throws on the unmodified catcher")
    ap.add_argument("--star_spread", type=float, default=0.25,
                    help="--catcher star: spread of the random design prior (catch/star_cup.py random_code)")
    ap.add_argument("--star_center", default=None,
                    help="--catcher star: JSON file with a design code 'u'; the prior is centred on it (later rounds)")
    ap.add_argument("--star_smooth", action="store_true", help="--star_center prior: smooth the sampled designs")
    ap.add_argument("--star_code", default=None, help="--catcher star: JSON with 'u': train on this ONE design (specialist)")
    ap.add_argument("--star_family", default="radial", choices=["radial", "loft"],
                    help="--catcher star: loft = 68-number designs with leaning rings and free ring heights")
    ap.add_argument("--star_print", default=None, choices=["normal", "thin"],
                    help="--catcher star: cup mass as printed on the Bambu P1S (catch/star_cup.py PRINT_FIT), normal "
                         "or thin wall; default: the simulator's original, heavier mass model")
    ap.add_argument("--cushion", type=float, default=0.0,
                    help="cam env: reward weight for matching the ball's velocity at/in the cup (soft catch, fewer bounce-outs)")
    ap.add_argument("--sense", default="cam", choices=["cam", "perfect"],
                    help="cam env: perfect = policy sees the true ball state (TEACHER for teacher-student only)")
    ap.add_argument("--calib", type=float, default=1.0, help="cam env: scale on camera calibration errors")
    ap.add_argument("--cushion_mode", default="match", choices=["match", "give"],
                    help="cushion reward: match = v1 Gaussian velocity match; give = move with the ball before entry + cradle")
    ap.add_argument("--spin_model", default="const", choices=["const", "magnus"],
                    help="cam env ball physics: const = constant side push; magnus = spin vector x velocity (realistic)")
    ap.add_argument("--tracker", default="ekf6", choices=["ekf6", "spin", "magnus"],
                    help="cam env: ball tracker. spin = also estimates the spin push from the path's curve (9-state EKF)")
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=120_000_000)
    ap.add_argument("--evals", type=int, default=8)
    ap.add_argument("--eval_envs", type=int, default=2048)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", default="base", choices=["base", "cam"],
                    help="base = delayed noisy true ball state; cam = simulated webcam + tracker + heavy randomization")
    ap.add_argument("--restore", default=None, help="params_*.pkl to start from (same observation layout)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--difficulty", default="full", choices=["full", "mixed"],
                    help="cam env only: mixed = each TRAINING throw draws a difficulty 0-1 (eval is always full)")
    ap.add_argument("--cams", type=int, default=1, help="cam env only: number of webcams (2 = stereo)")
    ap.add_argument("--arm", default="fit", choices=["fit", "legacy"], help="cam env only: measured arm response or the old guess")
    ap.add_argument("--obs", default="v1", choices=["v1", "v2", "v3"],
                    help="cam env only: v2 = no release time, + tracker state, action history; v3 = v2 with a drag-aware "
                         "meeting point + its uncertainty and tracker health")
    ap.add_argument("--reward", default="v1", choices=["v1", "v2"],
                    help="cam env only: v2 = intercept/align shaping against the true path with drag and spin (v1: drag-free)")
    ap.add_argument("--aim", default="shortcut", choices=["shortcut", "exact"],
                    help="cam env only: exact = throws really pass through the target box (shortcut arrives ~0.3 m high)")
    ap.add_argument("--entropy", type=float, default=5e-3, help="PPO entropy cost (exploration)")
    ap.add_argument("--effort", type=float, default=0.0, help="cam env: cost per metre the cup moves")
    ap.add_argument("--rot_effort", type=float, default=0.0, help="cam env: cost per radian the cup's axis turns")
    ap.add_argument("--still", type=float, default=0.0, help="cam env: cost per (m/s)^2 of cup speed while holding the ball")
    ap.add_argument("--effort_ramp", type=float, default=0.0,
                    help="cam env: training steps over which the three motion costs ramp in from 0")
    ap.add_argument("--caps", default=None, metavar="LAM_T,LAM_S",
                    help="CAPS smoothness loss on the mean action (catch/smooth_loss.py), e.g. 0.1,0.05")
    ap.add_argument("--dpow", type=float, default=1.0,
                    help="mixed difficulty: d = U**dpow (0.5 = skewed toward full realism, mean 0.67)")
    ap.add_argument("--control", default="policy", choices=["policy", "planner"],
                    help="cam env: planner = catch/catch_planner.py moves the arm and the policy learns a residual on top "
                         "(fresh policy starting at zero unless --restore)")
    ap.add_argument("--residual_scale", type=float, default=0.25, help="--control planner: largest residual action")
    ap.add_argument("--residual_penalty", type=float, default=0.05, help="--control planner: cost per |residual|^2 per step")
    ap.add_argument("--live_gaps", action="store_true",
                    help="cam env: the real loop's timing and dropouts (wait before release, unseen throws, jitter, delays)")
    ap.add_argument("--act_tau", type=float, default=0.0,
                    help="cam env: low-pass time constant (s) on the velocity command, 0 = off (e.g. 0.05)")
    ap.add_argument("--joint_vel_cost", type=float, default=0.0005,
                    help="cam env: cost per (rad/s)^2 of joint speed per step, summed over joints (e.g. 0.005)")
    ap.add_argument("--ball_damp", default=None,
                    help="cam env: ball contact damping drawn log-uniformly between these multiples of the nominal, "
                         "'lo,hi' (default nominal +-20%%; 0.46,1.92 = drop-test COR 0.85-0.65)")
    ap.add_argument("--ready_pose", default="",
                    help="cam env: JSON with the start/wait pose 'q' (e.g. models/catch_ready_pose.json); default Q_READY")
    ap.add_argument("--lr_sched", default="none", choices=["none", "adaptive_kl"])
    ap.add_argument("--fresh_critic", action="store_true", help="with --restore: keep the policy, start a new value network")
    ap.add_argument("--contact", default="soft", choices=["soft", "stiff"],
                    help="cam env only: ball contact stiffness. soft = original (ball can pass through thin walls); stiff = realistic")
    ap.add_argument("--priv", action="store_true",
                    help="cam env only: asymmetric actor-critic - the critic also sees the true ball state and this throw's "
                         "randomization (policy unchanged). With --restore this implies a fresh critic.")
    a = ap.parse_args()
    name = a.name or f"{a.catcher}_gpu"
    out = ROOT / "runs/rl" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    if a.env == "cam":
        from catch.cam_env import CatchCamMJX
        kw = dict(n_cams=a.cams, incup_latch=True, arm=a.arm, obs=a.obs, priv=a.priv, contact=a.contact, tracker=a.tracker, spin_model=a.spin_model, fps=a.fps,
                  shape_amp=a.shape_amp, shape_zero_frac=a.shape_zero_frac, cushion=a.cushion, cushion_mode=a.cushion_mode,
                  sense=a.sense, calib=a.calib, reward=a.reward, aim=a.aim,
                  effort=a.effort, rot_effort=a.rot_effort, still=a.still, effort_ramp=a.effort_ramp / a.envs,
                  control=a.control, residual_scale=a.residual_scale, residual_penalty=a.residual_penalty,
                  live_gaps=a.live_gaps, act_tau=a.act_tau, joint_vel_cost=a.joint_vel_cost,
                  ready_pose=a.ready_pose, ball_damp=None if a.ball_damp is None else [float(x) for x in a.ball_damp.split(",")])
        if a.catcher in ("star", "star_rib"):
            kw.update(star_spread=a.star_spread, star_smooth=a.star_smooth, star_family=a.star_family, star_print=a.star_print)
            if a.star_center:
                kw.update(star_center=json.loads(Path(a.star_center).read_text())["u"])
            if a.star_code:
                kw.update(star_code=json.loads(Path(a.star_code).read_text())["u"])
        env = CatchCamMJX(a.catcher, difficulty=a.difficulty, dpow=a.dpow, **kw)
        eval_env = CatchCamMJX(a.catcher, difficulty="full", **kw)
    else:
        env = CatchMJX(a.catcher, randomize=True)
        eval_env = CatchMJX(a.catcher, randomize=True)
    restore = None
    if a.restore:
        with open(a.restore, "rb") as f:
            restore = pickle.load(f)
        print(f"[{name}] starting from {a.restore}", flush=True)
        n_old = restore[0].mean.shape[-1]
        if not a.priv and n_old < env.observation_size:
            at = None   # radial checkpoint -> loft env: the 11 loft numbers follow the design code (before obs v3's 6)
            if getattr(env, "star_loft", False) and env.observation_size - n_old == SC.N_CODE_LOFT - SC.N_CODE:
                at = n_old - (6 if a.obs == "v3" else 0)
            restore = extend_obs_restore(restore, env.observation_size, name, at)
        if a.priv and not isinstance(restore[0].mean, dict):
            restore = priv_restore(env, restore, name)
            a.fresh_critic = True
    t0 = time.time()
    rows, best = [], [-1.0]

    def progress(step, metrics):
        row = {"wall_min": round((time.time() - t0) / 60, 2), "step": int(step)}
        for k, v in metrics.items():
            if any(s in k for s in ("caught", "reached", "reward", "length", "hold_r", "intercept_r", "sps", "caps")):
                row[k] = float(np.asarray(v))
        rows.append(row)
        keys = sorted({k for r in rows for k in r})
        with (out / "metrics.csv").open("w") as f:
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
        ev = row.get("eval/episode_caught")
        tr = row.get("episode/caught")
        msg = f"[{name}] {row['wall_min']:7.1f} min  step {step:>12,}"
        if tr is not None:
            msg += f"  train catch {tr*100:5.1f}%  reach {row.get('episode/reached', 0)*100:5.1f}%"
        if ev is not None:
            msg += f"  EVAL catch {ev*100:5.1f}%  reach {row.get('eval/episode_reached', 0)*100:5.1f}%"
        print(msg, flush=True)
        # brax calls policy_params_fn (save_params) BEFORE evaluating those params, so the best copy is made
        # here, once the eval score for this step's checkpoint is known.
        ckpt = out / f"params_{int(step):012d}.pkl"
        if ev is not None and ev >= best[0] and ckpt.exists():
            best[0] = ev
            (out / "params_best.pkl").write_bytes(ckpt.read_bytes())

    def save_params(step, make_policy, params):
        with (out / f"params_{int(step):012d}.pkl").open("wb") as f:
            pickle.dump(jax.device_get(params), f)

    network_factory = functools.partial(ppo_networks.make_ppo_networks,
                                        policy_hidden_layer_sizes=(256, 256, 256),
                                        value_hidden_layer_sizes=(256, 256, 256),
                                        **(dict(policy_obs_key="state", value_obs_key="privileged_state") if a.priv else {}))
    if a.env == "cam" and a.control == "planner" and restore is None:
        restore = residual_init(network_factory, env.observation_size, env.action_size, a.seed)
        a.fresh_critic = True
        print(f"[{name}] residual policy on the catch planner: starts at zero, noise 0.05", flush=True)
    if a.caps:
        from catch.smooth_loss import install_caps
        install_caps(*map(float, a.caps.split(",")))
        print(f"[{name}] CAPS smoothness loss on: lam_t, lam_s = {a.caps}", flush=True)
    print(f"[{name}] PPO on {a.catcher}: {a.envs} envs, {a.steps:,} steps, devices {jax.devices()}", flush=True)
    make_inference_fn, params, _ = ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrap_fresh_light,
        num_timesteps=a.steps, episode_length=getattr(env, "episode_steps", 260), action_repeat=1,
        num_envs=a.envs, num_eval_envs=a.eval_envs, num_evals=a.evals, deterministic_eval=True,
        learning_rate=a.lr, entropy_cost=a.entropy, restore_params=restore, restore_value_fn=not a.fresh_critic,
        learning_rate_schedule=None if a.lr_sched == "none" else "ADAPTIVE_KL", desired_kl=0.01, discounting=0.99, gae_lambda=0.95,
        unroll_length=20, batch_size=1024, num_minibatches=32, num_updates_per_batch=4,
        normalize_observations=True, reward_scaling=1.0, clipping_epsilon=0.2, max_grad_norm=1.0,
        network_factory=network_factory, seed=a.seed,
        log_training_metrics=True, training_metrics_steps=2_000_000,
        progress_fn=progress, policy_params_fn=save_params)
    with (out / "params_final.pkl").open("wb") as f:
        pickle.dump(jax.device_get(params), f)
    print(f"[{name}] done in {(time.time()-t0)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
