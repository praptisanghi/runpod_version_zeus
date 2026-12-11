"""Train Zeus to walk in Isaac Lab 2.3 with rsl_rl PPO.

    python isaac/train.py --headless                       # 4096 robots, 1500 iterations
    python isaac/train.py --headless --resume              # continue the newest run
    python isaac/train.py --headless --num_envs 512 --max_iterations 10   # quick test

Output: isaac/logs/<robot>_walk/<date_time>/ (model_<it>.pt every 100 iterations, TensorBoard).
"""
import argparse
import glob
import os
import sys

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=None, help="parallel robots (default 4096)")
parser.add_argument("--max_iterations", type=int, default=None, help="PPO iterations (default 1500)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
parser.add_argument("--checkpoint", default=None, help="continue from this model_*.pt")
parser.add_argument("--run_name", default="", help="suffix for the log folder")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

# --- everything below needs the simulator running ---
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

sys.path.insert(0, HERE)
import zeus_lab  # noqa: E402,F401  (registers Zeus-Walk-v0)
from zeus_lab.agents import ZeusPPORunnerCfg  # noqa: E402
from zeus_lab.zeus_env_cfg import ZeusWalkEnvCfg  # noqa: E402


def newest_checkpoint(log_root):
    ck = [p for p in glob.glob(os.path.join(log_root, "*", "model_*.pt")) if "_smoke" not in p]
    if not ck:
        return None
    return max(ck, key=lambda p: (os.path.getmtime(p), int(p.rsplit("_", 1)[1].split(".")[0])))


def main():
    env_cfg = ZeusWalkEnvCfg()
    agent_cfg = ZeusPPORunnerCfg()
    if args.num_envs:
        env_cfg.scene.num_envs = args.num_envs
    if args.max_iterations:
        agent_cfg.max_iterations = args.max_iterations
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.sim.device = agent_cfg.device = args.device

    log_root = os.path.join(HERE, "logs", agent_cfg.experiment_name)
    resume_path = args.checkpoint or (newest_checkpoint(log_root) if args.resume else None)
    if args.resume and not resume_path:
        print("[train] --resume: no checkpoint yet, starting fresh")
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.join(log_root, stamp)
    os.makedirs(log_dir, exist_ok=True)
    print(f"[train] {env_cfg.scene.num_envs} robots, {agent_cfg.max_iterations} iterations -> {log_dir}")

    env = gym.make(zeus_lab.TASK_ID, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if resume_path:
        print(f"[train] resuming from {resume_path}")
        runner.load(resume_path)
        # curricula (friction ramp) count env steps: continue them where the checkpoint stopped
        env.unwrapped.common_step_counter = runner.current_learning_iteration * agent_cfg.num_steps_per_env
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    print(f"[train] done -> {log_dir}")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
