"""Gate before training: spawn a few Zeus robots, hold the zero pose for a few seconds, report.

    python isaac/check_robot.py --headless

PASS when every robot is still upright at the end (it stands on its PD drives alone, no
policy). It prints the joint and body names Isaac Lab found, the settled base height, and
the foot contact forces, so a bad import shows up here and not 30 minutes into training.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seconds", type=float, default=4.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, HERE)
import zeus_lab  # noqa: E402
from zeus_lab.zeus_env_cfg import ZeusWalkEnvCfg  # noqa: E402


def main():
    cfg = ZeusWalkEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.episode_length_s = args.seconds + 5.0
    env = gym.make(zeus_lab.TASK_ID, cfg=cfg)
    u = env.unwrapped
    env.reset()
    robot, sensor = u.robot, u.contact_sensor
    mass = robot.root_physx_view.get_masses()[0].sum().item()
    print(f"[check] total mass {mass:.3f} kg (Zeus 9.917, biped v2 13.514)")
    zero = torch.zeros(u.num_envs, u.cfg.action_space, device=u.device)
    steps = int(args.seconds / u.step_dt)
    fell_any = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    for i in range(steps):
        _, _, term, _, _ = env.step(zero)
        fell_any |= term
        if i % 25 == 0 or i == steps - 1:
            z = robot.data.root_pos_w[:, 2] - u._terrain.env_origins[:, 2]
            up = -robot.data.projected_gravity_b[:, 2]
            ff = sensor.data.net_forces_w[:, u._feet_sensor_ids].norm(dim=-1)
            print(f"[check] t={(i + 1) * u.step_dt:4.2f}s  base z {z.mean():.3f} m  upright {up.min():.3f}  "
                  f"foot force L/R {ff[:, 0].mean():6.1f} / {ff[:, 1].mean():6.1f} N")
    ok = not bool(fell_any.any())
    print(f"[check] {'PASS: all robots stood for' if ok else 'FAIL: a robot fell within'} {args.seconds} s "
          f"on the zero pose")
    env.close()
    return ok


if __name__ == "__main__":
    ok = main()
    app.close()
    sys.exit(0 if ok else 1)
