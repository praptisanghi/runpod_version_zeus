#!/usr/bin/env python3
"""
train_hw.py - retrain z1_softland_tol05 on the robot's own sensor definitions
(source/zeus_env_hw.py). Same network, same PPO settings, same reward.

    cd experiments/z2_hwobs
    ZEUS_MESHDIR=/path/to/zeus_8dof_deploy/zeus_description/meshes \
        python train_hw.py --run z2_hwobs_ft --steps 3000000

The baseline's training script (train_zeus.py) is not in any repository we have.
Its settings are recovered from the policy itself - final.zip stores every PPO
hyperparameter SB3 used, final_vecnorm.pkl the normaliser's - and from the
bundle's config.json. They are written into this run's config.json.

Warm start (--init, default the deployed bundle): the baseline's weights AND its
observation/reward normaliser. Its normaliser count is cut to --norm-count so the
statistics follow the new contact and foot_z distributions within the first few
hundred thousand steps instead of averaging them with 6 M steps of the old ones.
--init none trains from scratch with the same settings.

Output, runs/<run>/: config.json, ckpt/ppo_<n>_steps.{zip} + vecnormalize .pkl
(every --save-every steps), progress.csv + tensorboard (rewards, episode length,
termination reasons), eval.csv (walking checks), monitor/, final.zip,
final_vecnorm.pkl, status.json. Re-running the same command resumes from the
newest checkpoint; SIGTERM/SIGINT saves one first.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import signal
import sys
import time
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "source")
sys.path.insert(0, SRC)
os.environ.setdefault("QUIET_LIMITS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
from stable_baselines3 import PPO                                     # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor                  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

DEPLOY_DEFAULT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "zeus_8dof_deploy"))
BASELINE = os.path.join("zeus_control_interface", "policy", "z1_softland_tol05", "source")
LIB = os.path.join(SRC, "gait_library.npz")
CKPT_RE = re.compile(r"ppo_(\d+)_steps\.zip$")

# Recovered from z1_softland_tol05/source/final.zip ("data") and final_vecnorm.pkl.
BASELINE_PPO = dict(learning_rate=3e-4, n_steps=2048, batch_size=4096, n_epochs=5, gamma=0.99,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
                    max_grad_norm=0.5, target_kl=0.03)
BASELINE_NET = dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                    activation_fn=torch.nn.ELU, log_std_init=-1.2)
BASELINE_VECNORM = dict(norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)


def make_env(rank, seed, vrange, run_dir):
    def f():
        sys.path.insert(0, SRC)
        import hw_params                      # inert unless ZEUS_HW_PARAMS names a file
        env = hw_params.env_class()(LIB, vrange=vrange, dr=True, seed=seed + rank)
        return Monitor(env, os.path.join(run_dir, "monitor", f"{rank}"), info_keywords=("end",))
    return f


class StopOnSignal(BaseCallback):
    def __init__(self):
        super().__init__()
        self.stop = False
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, self._h)

    def _h(self, signum, frame):
        if not self.stop:
            print(f"\n[train] signal {signum}: checkpointing after this step", flush=True)
        self.stop = True

    def _on_step(self):
        return not self.stop


class EpisodeLog(BaseCallback):
    """Termination reasons and walking time per rollout, into progress.csv / tensorboard."""

    def __init__(self):
        super().__init__()
        self.ends = deque(maxlen=400)
        self.lens = deque(maxlen=400)

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.ends.append(info.get("end", "time"))
                self.lens.append(ep["l"])
        return True

    def _on_rollout_end(self):
        if self.ends:
            c = Counter(self.ends)
            n = len(self.ends)
            for k in ("time", "tilt", "height", "unstable", "other"):
                self.logger.record(f"episode/end_{k}", c.get(k, 0) / n)
            self.logger.record("episode/walk_s_mean", float(np.mean(self.lens)) * 0.02)


class WalkEval(BaseCallback):
    """Every `every` steps: the deterministic policy, training DR on, fixed seeds, 10 s at
    three speeds - the same check the baseline's train.log prints. eval.csv."""

    def __init__(self, every, run_dir, vecnorm, seeds=(11, 12, 13, 14)):
        super().__init__()
        self.every, self.path, self.vn, self.seeds = every, os.path.join(run_dir, "eval.csv"), vecnorm, seeds
        self.next = None
        self.env = None

    def _on_step(self):
        if self.next is None:
            self.next = (self.num_timesteps // self.every + 1) * self.every
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        import zeus_env_hw as hw
        if self.env is None:
            self.env = hw.ZeusHWEnv(LIB, dr=True, seed=0)
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["steps", "v", "seed", "alive_s", "vx", "tilt95_deg", "end"])
            line = []
            for v in (0.25, 0.35, 0.45):
                alive = []
                for s in self.seeds:
                    self.env.set_vcmd(v)
                    obs, _ = self.env.reset(seed=s)
                    tilts, x0, end = [], self.env.d.qpos[0], "full"
                    for t in range(500):
                        a, _ = self.model.predict(self.vn.normalize_obs(obs[None]), deterministic=True)
                        obs, _, term, trunc, info = self.env.step(a[0])
                        tilts.append(info["tilt_deg"])
                        if term:
                            end = info.get("end", "fell")
                            break
                    t_alive = (t + 1) * 0.02
                    vx = (self.env.d.qpos[0] - x0) / t_alive
                    w.writerow([self.num_timesteps, v, s, round(t_alive, 2), round(vx, 3),
                                round(float(np.percentile(tilts, 95)), 2), end])
                    alive.append(t_alive)
                self.logger.record(f"eval/alive_s_v{v:.2f}", float(np.mean(alive)))
                line.append(f"v{v:.2f}: {np.mean(alive):4.1f}s")
        print(f"[eval {self.num_timesteps / 1e6:.2f}M] " + " | ".join(line), flush=True)
        return True


def latest_ckpt(run_dir):
    best = None
    for p in glob.glob(os.path.join(run_dir, "ckpt", "ppo_*_steps.zip")):
        m = CKPT_RE.search(p)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    if best is None:
        return None
    pkl = os.path.join(run_dir, "ckpt", f"ppo_vecnormalize_{best[0]}_steps.pkl")
    if not os.path.exists(pkl):
        sys.exit(f"[train] {best[1]} has no matching normaliser; refusing to resume")
    return best[1], pkl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="z2_hwobs_ft")
    ap.add_argument("--steps", type=int, default=3_000_000, help="steps in THIS run (excl. the init)")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--deploy", default=os.environ.get("ZEUS_DEPLOY", DEPLOY_DEFAULT))
    ap.add_argument("--init", default="baseline", help="'baseline', 'none' or a directory with final.zip + final_vecnorm.pkl")
    ap.add_argument("--norm-count", type=float, default=2e5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=250_000)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--vmin", type=float, default=0.2)
    ap.add_argument("--vmax", type=float, default=0.5)
    a = ap.parse_args()

    os.environ.setdefault("ZEUS_MESHDIR", os.path.join(a.deploy, "zeus_description", "meshes"))
    torch.set_num_threads(2)
    run_dir = os.path.join(HERE, "runs", a.run)
    os.makedirs(os.path.join(run_dir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "monitor"), exist_ok=True)
    init_dir = os.path.join(a.deploy, BASELINE) if a.init == "baseline" else a.init

    venv = SubprocVecEnv([make_env(i, a.seed * 1000, (a.vmin, a.vmax), run_dir) for i in range(a.envs)])
    resume = latest_ckpt(run_dir)
    if resume:
        venv = VecNormalize.load(resume[1], venv)
        venv.training = True
        model = PPO.load(resume[0], env=venv, device="cpu")
        print(f"[train] resumed {resume[0]} at {model.num_timesteps:,} steps", flush=True)
        reset = False
    elif a.init != "none":
        venv = VecNormalize.load(os.path.join(init_dir, "final_vecnorm.pkl"), venv)
        venv.training = True
        venv.obs_rms.count = min(venv.obs_rms.count, a.norm_count)
        model = PPO.load(os.path.join(init_dir, "final.zip"), env=venv, device="cpu",
                         custom_objects=dict(n_steps=BASELINE_PPO["n_steps"],
                                             batch_size=BASELINE_PPO["batch_size"],
                                             learning_rate=BASELINE_PPO["learning_rate"]))
        print(f"[train] warm start from {init_dir} ({model.num_timesteps:,} steps there)", flush=True)
        reset = True
    else:
        venv = VecNormalize(venv, **BASELINE_VECNORM)
        model = PPO("MlpPolicy", venv, device="cpu", seed=a.seed, policy_kwargs=BASELINE_NET,
                    verbose=0, **BASELINE_PPO)
        reset = True

    cfg = dict(vars(a), init_dir=init_dir, ppo=BASELINE_PPO,
               hw_params=os.environ.get("ZEUS_HW_PARAMS") or None,
               net="MLP 159-256-256-128-8 ELU, log_std_init -1.2", vecnorm=BASELINE_VECNORM,
               env="source/zeus_env_hw.py ZeusHWEnv (z1_softland_tol05 zeus_env.py + items 1-3)",
               torch=torch.__version__)
    if not resume:
        json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=1)

    from stable_baselines3.common.logger import configure
    model.set_logger(configure(run_dir, ["stdout", "csv", "tensorboard"]))
    target = a.steps if reset else a.steps - model.num_timesteps
    if not reset and target <= 0:
        print(f"[train] already at {model.num_timesteps:,} >= {a.steps:,}", flush=True)
        return
    stopper = StopOnSignal()
    cbs = [CheckpointCallback(max(a.save_every // a.envs, 1), os.path.join(run_dir, "ckpt"),
                              name_prefix="ppo", save_vecnormalize=True),
           EpisodeLog(), WalkEval(a.eval_every, run_dir, venv), stopper]
    t0 = time.time()
    s0 = 0 if reset else model.num_timesteps
    model.learn(total_timesteps=target, callback=cbs, reset_num_timesteps=reset, log_interval=1)
    n = model.num_timesteps
    model.save(os.path.join(run_dir, "ckpt", f"ppo_{n}_steps.zip"))
    venv.save(os.path.join(run_dir, "ckpt", f"ppo_vecnormalize_{n}_steps.pkl"))
    if not stopper.stop:
        model.save(os.path.join(run_dir, "final.zip"))
        venv.save(os.path.join(run_dir, "final_vecnorm.pkl"))
    dt = time.time() - t0
    json.dump(dict(steps=int(n), complete=not stopper.stop, hours=dt / 3600,
                   steps_per_s=(n - s0) / max(dt, 1e-9)),
              open(os.path.join(run_dir, "status.json"), "w"))
    print(f"[train] {'done' if not stopper.stop else 'interrupted'} at {n:,} steps, {dt / 3600:.2f} h",
          flush=True)
    venv.close()


if __name__ == "__main__":
    main()
