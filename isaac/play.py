"""Run a trained Zeus policy: measure walking, optionally record an MP4 (works headless).

    python isaac/play.py --headless --video                 # newest checkpoint, 0.3 m/s, MP4
    python isaac/play.py --headless --video --vx 0.5
    python isaac/play.py --checkpoint isaac/logs/<robot>_walk/<run>/model_1500.pt --headless

Prints, for the commanded speed: mean forward speed, how many robots fell, and a verdict.
Video: isaac/logs/<robot>_walk/<run>/videos/play_<it>_vx<v>-step-0.mp4

No video possible on the pod (rendering crashes)? Record the motion instead and make the video
on your PC (isaac/render_motion.py, MuJoCo):
    python isaac/play.py --headless --record motion.npz
"""
import argparse
import glob
import json
import os
import sys

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="model_*.pt (default: newest)")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--vx", type=float, default=0.3, help="commanded forward speed, m/s")
parser.add_argument("--seconds", type=float, default=15.0)
parser.add_argument("--video", action="store_true", help="record an MP4 of robot 0")
parser.add_argument("--record", default=None, help="save robot 0's motion (no rendering) to this .npz")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

sys.path.insert(0, HERE)
import zeus_lab  # noqa: E402
from zeus_lab.agents import ZeusPPORunnerCfg  # noqa: E402
from zeus_lab.zeus_env_cfg import ZeusWalkEnvCfg  # noqa: E402
from zeus_lab import robot_settings as zeus_lab_settings  # noqa: E402


def main():
    agent_cfg = ZeusPPORunnerCfg()
    ckpt = args.checkpoint
    if ckpt is None:
        ck = [p for p in glob.glob(os.path.join(HERE, "logs", agent_cfg.experiment_name, "*", "model_*.pt"))
              if "_smoke" not in p]
        if not ck:
            raise SystemExit("[play] no checkpoint found: train first (isaac/train.py)")
        ckpt = max(ck, key=os.path.getmtime)
    ckpt = os.path.abspath(ckpt)
    it = os.path.basename(ckpt).split("_")[-1].split(".")[0]
    print(f"[play] {ckpt}")

    cfg = ZeusWalkEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = agent_cfg.device = args.device
    cfg.cmd_vx = (args.vx, args.vx)
    cfg.push_vel = 0.0          # no pushes in the verdict (friction, gains, offsets, delay stay on)
    cfg.friction_ramp_iters = 0  # full measured friction in the verdict (the ramp counter starts at 0 here)
    cfg.cmd_vy = (0.0, 0.0)
    cfg.cmd_wz = (0.0, 0.0)
    cfg.standing_prob = 0.0
    cfg.cat_enable = False                 # CaT ends episodes at random in training only
    cfg.episode_length_s = args.seconds + 1.0

    env = gym.make(zeus_lab.TASK_ID, cfg=cfg, render_mode="rgb_array" if args.video else None)
    steps = int(args.seconds / env.unwrapped.step_dt)
    if args.video:
        vdir = os.path.join(os.path.dirname(ckpt), "videos")
        env = gym.wrappers.RecordVideo(env, video_folder=vdir, step_trigger=lambda s: s == 0,
                                       video_length=steps, name_prefix=f"play_{it}_vx{args.vx}",
                                       disable_logger=True)
    env = RslRlVecEnvWrapper(env)
    u = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=u.device)

    obs = env.get_observations()
    if isinstance(obs, tuple):          # older rsl_rl wrapper returns (obs, extras)
        obs = obs[0]
    rec = {"t": [], "pos": [], "quat": [], "q": []}
    fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    vx_sum = torch.zeros(u.num_envs, device=u.device)
    alive_steps = torch.zeros(u.num_envs, device=u.device)
    # gait report (after the first second): flight, swing height, feet width, knee bend
    g = {"n": 0, "flight": 0.0, "swing": 0.0, "width": 0.0, "width_min": 9.0, "knee": 0.0,
         "airL": 0.0, "airR": 0.0, "vy": 0.0}
    knee_ids = [u._joint_ids[i] for i in u._knee_ids]
    for step_i in range(steps):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        alive = ~fell
        vx_sum += u.robot.data.root_lin_vel_b[:, 0] * alive
        alive_steps += alive
        fell |= dones.bool() & u.reset_terminated
        if step_i * u.step_dt > 1.0:
            d = u.robot.data
            ok = ~fell
            if ok.any():
                contact = u.contact_sensor.data.current_contact_time[:, u._feet_sensor_ids] > 0.0
                fz = d.body_pos_w[:, u._feet_body_ids, 2]
                qw, qx, qy, qz = d.root_quat_w.unbind(-1)
                yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                dxy = d.body_pos_w[:, u._feet_body_ids[0], :2] - d.body_pos_w[:, u._feet_body_ids[1], :2]
                width = -torch.sin(yaw) * dxy[:, 0] + torch.cos(yaw) * dxy[:, 1]
                g["n"] += 1
                g["flight"] += (contact.sum(dim=1) == 0)[ok].float().mean().item()
                g["airL"] += (~contact[:, 0])[ok].float().mean().item()      # symmetry: time each foot swings
                g["airR"] += (~contact[:, 1])[ok].float().mean().item()
                g["vy"] += d.root_lin_vel_b[:, 1][ok].mean().item()          # sideways drift
                g["swing"] += (fz.max(dim=1)[0] - fz.min(dim=1)[0])[ok].mean().item()
                g["width"] += width[ok].mean().item()
                g["width_min"] = min(g["width_min"], width[ok].min().item())
                if knee_ids:
                    g["knee"] += d.joint_pos[:, knee_ids][ok].abs().mean().item()
        if args.record:
            d = u.robot.data
            rec["t"].append(len(rec["t"]) * u.step_dt)
            rec["pos"].append((d.root_pos_w[0] - u._terrain.env_origins[0]).cpu().numpy())
            rec["quat"].append(d.root_quat_w[0].cpu().numpy())          # w, x, y, z
            rec["q"].append(d.joint_pos[0].cpu().numpy())
    vx = (vx_sum.sum() / alive_steps.sum().clamp(min=1)).item()
    n_fell = int(fell.sum())
    walking = n_fell <= 0.1 * u.num_envs and vx >= 0.6 * args.vx
    res = {"checkpoint": ckpt, "vx_cmd": args.vx, "vx_mean": round(vx, 3), "robots": u.num_envs,
           "fell": n_fell, "seconds": args.seconds, "walking": walking}
    print(f"[play] v_cmd {args.vx:.2f} m/s: mean forward speed {vx:+.3f} m/s, "
          f"{n_fell}/{u.num_envs} fell in {args.seconds:.0f} s -> {'WALKING' if walking else 'not walking yet'}")
    n = max(g["n"], 1)
    gait = {"both_feet_in_air_pct": round(100 * g["flight"] / n, 1), "foot_height_diff_cm": round(100 * g["swing"] / n, 1),
            "feet_width_cm": round(100 * g["width"] / n, 1), "feet_width_min_cm": round(100 * g["width_min"], 1),
            "knee_bend_rad": round(g["knee"] / n, 2)}
    res["gait"] = gait
    print(f"[play] gait: both feet in the air {gait['both_feet_in_air_pct']} % (good < 5), "
          f"foot height difference {gait['foot_height_diff_cm']} cm (good 4-10), "
          f"feet apart {gait['feet_width_cm']} cm (min {gait['feet_width_min_cm']}; good >= 15), "
          f"knee bend {gait['knee_bend_rad']} rad", flush=True)
    sym = {"left_foot_air_pct": round(100 * g["airL"] / n, 1), "right_foot_air_pct": round(100 * g["airR"] / n, 1),
           "sideways_mps": round(g["vy"] / n, 3)}
    res["symmetry"] = sym
    print(f"[play] symmetry: left foot in the air {sym['left_foot_air_pct']} %, right {sym['right_foot_air_pct']} % "
          f"(good: within 5 of each other), sideways drift {sym['sideways_mps']:+.3f} m/s (good: within 0.05)", flush=True)
    with open(os.path.join(os.path.dirname(ckpt), f"play_{it}_vx{args.vx}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if args.video:
        print(f"[play] video -> {vdir}")
    if args.record:
        import numpy as np
        np.savez(args.record, joint_names=np.array(u.robot.joint_names), dt=u.step_dt,
                 base_yaw=float(getattr(zeus_lab_settings, "BASE_YAW", 0.0)), vx_cmd=args.vx,
                 base_origin=np.array(getattr(zeus_lab_settings, "BASE_ORIGIN", (0.0, 0.0, 0.0)), dtype=float),
                 **{k: np.array(v) for k, v in rec.items()})
        print(f"[play] motion of robot 0 ({len(rec['t'])} steps) -> {os.path.abspath(args.record)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
