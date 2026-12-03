"""
PPO on WalkEnv: parallel, headless, resumable. What `run.py --train` calls.

The simulator runs on CPU worker processes (one per core); the network update uses
the GPU when there is one. SIGTERM / Ctrl-C saves a checkpoint; running the same
command again resumes from the newest one.

Output: robots/<name>/runs/<run>/  ckpt/ (every --save-every steps), progress.csv,
TensorBoard events, config.json, final.zip + final_vecnorm.pkl, status.json
"""
import json
import os
import signal
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")


def _make(robot_dir, seed):
    def f():
        from stable_baselines3.common.monitor import Monitor

        from walker.env import WalkEnv
        return Monitor(WalkEnv(robot_dir, randomize=True, seed=seed), info_keywords=("end",))
    return f


def train(robot_dir, run="walk", steps=30_000_000, envs="auto", device="auto",
          save_every=1_000_000, seed=0):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    from walker.common import latest_checkpoint, run_dir

    rdir = run_dir(robot_dir, run)
    os.makedirs(os.path.join(rdir, "ckpt"), exist_ok=True)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    n_envs = min(cpus or 1, 64) if envs == "auto" else int(envs)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    n_steps = max(16384 // n_envs, 64)
    torch.set_num_threads(2)

    venv = SubprocVecEnv([_make(robot_dir, seed * 1000 + i) for i in range(n_envs)])
    ck = latest_checkpoint(rdir)
    if ck:
        venv = VecNormalize.load(ck[1], venv)
        venv.training = True
        model = PPO.load(ck[0], env=venv, device=device)
        print(f"[train] resuming from {ck[2]:,} steps", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, device=device, seed=seed, verbose=0,
                    n_steps=n_steps, batch_size=4096, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    target_kl=0.03, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                                       activation_fn=torch.nn.ELU, log_std_init=-1.0))
        json.dump(dict(robot=robot_dir, run=run, steps=steps, envs=n_envs, n_steps=n_steps,
                       device=device, torch=torch.__version__, seed=seed),
                  open(os.path.join(rdir, "config.json"), "w"), indent=1)
    print(f"[train] {os.path.basename(robot_dir)}: {n_envs} envs, device {device}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if device == 'cuda' else ''}, "
          f"target {steps:,} steps -> {rdir}", flush=True)
    model.set_logger(configure(rdir, ["stdout", "csv", "tensorboard"]))

    todo = steps - model.num_timesteps
    if todo <= 0:
        print(f"[train] already at {model.num_timesteps:,} steps; raise --steps to continue")
        return rdir

    class Stop(BaseCallback):
        stop = False

        def __init__(self):
            super().__init__()
            for s in (signal.SIGTERM, signal.SIGINT):
                signal.signal(s, self._h)

        def _h(self, *_):
            print("\n[train] stopping: saving a checkpoint...", flush=True)
            Stop.stop = True

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.logger.record_mean("walk/episode_s", info["episode"]["l"] * 0.02)
                    self.logger.record_mean("walk/fell", float(info.get("end") == "fell"))
                    self.logger.record_mean("walk/speed", info["vx"])
            return not Stop.stop

    t0, s0 = time.time(), model.num_timesteps
    model.learn(total_timesteps=todo, reset_num_timesteps=False, log_interval=1,
                callback=[CheckpointCallback(max(save_every // n_envs, 1), os.path.join(rdir, "ckpt"),
                                             name_prefix="ppo", save_vecnormalize=True), Stop()])
    n = model.num_timesteps
    model.save(os.path.join(rdir, "ckpt", f"ppo_{n}_steps.zip"))
    venv.save(os.path.join(rdir, "ckpt", f"ppo_vecnormalize_{n}_steps.pkl"))
    if not Stop.stop:
        model.save(os.path.join(rdir, "final.zip"))
        venv.save(os.path.join(rdir, "final_vecnorm.pkl"))
    dt = time.time() - t0
    json.dump(dict(steps=int(n), complete=not Stop.stop, hours=round(dt / 3600, 3),
                   steps_per_s=round((n - s0) / max(dt, 1e-9))),
              open(os.path.join(rdir, "status.json"), "w"))
    print(f"[train] {'done' if not Stop.stop else 'stopped'} at {n:,} steps "
          f"({dt / 3600:.2f} h). Re-run the same command to {'continue' if Stop.stop else 'train further with a higher --steps'}.",
          flush=True)
    venv.close()
    sys.stdout.flush()
    return rdir
