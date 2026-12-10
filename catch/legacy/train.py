"""Train a catching policy with PPO (Stable-Baselines3, CPU, parallel MuJoCo envs).

    python -m catch.legacy.train --catcher v1 --envs 6 --hours 8 --name v1_ppo

Writes runs/rl/<name>/:
    progress.csv     training curves (reward, episode length, success rate during training)
    evaluations.npz  periodic evaluation: 100 throws with the deterministic policy
    eval_log.csv     same, human-readable: time, steps, success rate, touch rate, mean return
    best_model.zip / vecnormalize_best.pkl   policy with the best eval success so far
    checkpoints/     periodic snapshots
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize, sync_envs_normalization

from catch.legacy.env import CatchEnv

ROOT = Path(__file__).resolve().parents[2]


def make_env(catcher, seed, randomize=True):
    def _f():
        return CatchEnv(catcher, randomize=randomize, seed=seed)
    return _f


class EvalAndDeadline(BaseCallback):
    """Every `every` steps: run `n_eval` throws deterministically, log, keep the best. Stop at the deadline."""

    def __init__(self, eval_env, out: Path, deadline: float, every: int, n_eval: int = 100):
        super().__init__()
        self.eval_env, self.out, self.deadline, self.every, self.n_eval = eval_env, out, deadline, every, n_eval
        self.next_eval, self.best, self.t0 = every, -1.0, time.time()
        self.csv = out / "eval_log.csv"
        if not self.csv.exists():
            self.csv.write_text("wall_hours,timesteps,success_rate,touch_rate,mean_return,fps\n")

    def _evaluate(self):
        sync_envs_normalization(self.training_env, self.eval_env)
        n_par = self.eval_env.num_envs
        obs = self.eval_env.reset()
        done_count, succ, touch, rets = 0, 0, 0, []
        ret = np.zeros(n_par)
        while done_count < self.n_eval:
            act, _ = self.model.predict(obs, deterministic=True)
            obs, r, dones, infos = self.eval_env.step(act)
            ret += self.eval_env.get_original_reward()
            for i, dn in enumerate(dones):
                if dn:
                    done_count += 1
                    succ += infos[i].get("is_success", False)
                    touch += infos[i].get("touched", False)
                    rets.append(ret[i]); ret[i] = 0
        sr, tr = succ / done_count, touch / done_count
        hours = (time.time() - self.t0) / 3600
        fps = self.num_timesteps / max(1e-6, time.time() - self.t0)
        with self.csv.open("a") as f:
            f.write(f"{hours:.3f},{self.num_timesteps},{sr:.3f},{tr:.3f},{np.mean(rets):.2f},{fps:.0f}\n")
        self.logger.record("eval/success_rate", sr)
        self.logger.record("eval/touch_rate", tr)
        self.logger.record("eval/mean_return", float(np.mean(rets)))
        if sr >= self.best:
            self.best = sr
            self.model.save(self.out / "best_model")
            self.training_env.save(str(self.out / "vecnormalize_best.pkl"))

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self._evaluate()
        if time.time() > self.deadline:
            print("deadline reached, stopping", flush=True)
            return False
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catcher", default="v1")
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1_000_000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    name = a.name or f"{a.catcher}_ppo"
    out = ROOT / "runs/rl" / name
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.hours * 3600

    venv = VecMonitor(SubprocVecEnv([make_env(a.catcher, a.seed * 1000 + i) for i in range(a.envs)]))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.995, clip_obs=10.0)
    eval_env = VecMonitor(SubprocVecEnv([make_env(a.catcher, 10_000 + a.seed * 1000 + i) for i in range(2)]))
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = PPO("MlpPolicy", venv, n_steps=2048, batch_size=2048, n_epochs=5, gamma=0.995, gae_lambda=0.95,
                learning_rate=3e-4, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5),
                seed=a.seed, device="cpu", verbose=0)
    model.set_logger(configure(str(out), ["csv", "stdout"]))
    callbacks = CallbackList([
        EvalAndDeadline(eval_env, out, deadline, a.eval_every),
        CheckpointCallback(save_freq=max(1, 5_000_000 // a.envs), save_path=str(out / "checkpoints"),
                           name_prefix="ppo", save_vecnormalize=True),
    ])
    print(f"[{name}] training until {time.ctime(deadline)} with {a.envs} envs, pid {os.getpid()}", flush=True)
    model.learn(total_timesteps=10_000_000_000, callback=callbacks, progress_bar=False)
    model.save(out / "final_model")
    venv.save(str(out / "vecnormalize_final.pkl"))
    print(f"[{name}] done at {model.num_timesteps:,} steps", flush=True)


if __name__ == "__main__":
    main()
