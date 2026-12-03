"""
Watching and measuring a policy: --gui, --video, --evaluate.

gui       interactive MuJoCo window. Plays the run's newest policy and reloads it
          whenever training writes a newer checkpoint, so you can watch it learn.
          No policy yet: the robot holds its standing pose under the servos.
          Needs a display (your PC, or a desktop/VNC session).
video     the same, headless, into an MP4 (MUJOCO_GL=egl on a GPU box, osmesa on CPU)
evaluate  N episodes, no randomisation, deterministic policy, at fixed speeds;
          eval/<run>/eval.json and a summary on screen
"""
import json
import math
import os
import time

import numpy as np


def _env(robot_dir, v, randomize=False, seed=0):
    from walker.env import WalkEnv
    return WalkEnv(robot_dir, randomize=randomize, seed=seed, v_cmd=v)


def _hold(env):
    return np.zeros(env.action_space.shape)


def evaluate(robot_dir, rdir, episodes=5, speeds=None, steps=None):
    from walker.common import load_policy
    predict, label = load_policy(robot_dir, rdir, steps)
    if predict is None:
        raise SystemExit(f"[evaluate] no trained policy in {rdir}: run --train first")
    env = _env(robot_dir, 0.0)
    speeds = speeds or [0.0, round(0.5 * env.v_max, 2), env.v_max]
    out = dict(policy=label, run=rdir, steps=steps, episode_s=env.ep_steps * env.dt, results=[])
    print(f"[evaluate] {os.path.basename(robot_dir)}, policy {label}")
    for v in speeds:
        rows = []
        for ep in range(episodes):
            env = _env(robot_dir, v, randomize=ep > 0, seed=ep)   # episode 0 nominal, rest randomised
            obs, _ = env.reset(seed=ep)
            x0, tilts, done = env.d.qpos[0], [], False
            while not done:
                obs, _, term, trunc, info = env.step(predict(obs))
                tilts.append(info["tilt_deg"])
                done = term or trunc
            t = env.t * env.dt
            rows.append(dict(seed=ep, alive_s=round(t, 2), fell=bool(term),
                             distance_m=round(float(env.d.qpos[0] - x0), 3),
                             speed_m_s=round(float(env.d.qpos[0] - x0) / max(t, 1e-9), 3),
                             tilt95_deg=round(float(np.percentile(tilts, 95)), 2)))
        s = dict(v_cmd=v, episodes=rows,
                 survived=sum(not r["fell"] for r in rows),
                 mean_alive_s=round(float(np.mean([r["alive_s"] for r in rows])), 2),
                 mean_speed_m_s=round(float(np.mean([r["speed_m_s"] for r in rows])), 3))
        out["results"].append(s)
        print(f"  v_cmd {v:.2f} m/s: {s['survived']}/{episodes} did not fall, alive {s['mean_alive_s']:.1f} s "
              f"of {out['episode_s']:.0f}, speed {s['mean_speed_m_s']:+.2f} m/s")
    edir = os.path.join(robot_dir, "eval", os.path.basename(rdir) + (f"_{steps}" if steps else ""))
    os.makedirs(edir, exist_ok=True)
    json.dump(out, open(os.path.join(edir, "eval.json"), "w"), indent=1)
    print(f"[evaluate] -> {os.path.join(edir, 'eval.json')}")
    return out


def video(robot_dir, rdir, seconds=10.0, v=None, path=None, steps=None):
    import imageio.v2 as imageio

    from walker.common import load_policy
    predict, label = load_policy(robot_dir, rdir, steps)
    env = _env(robot_dir, v)
    if v is None:
        env.v_fixed = env.v_max
    obs, _ = env.reset(seed=0)
    path = path or os.path.join(robot_dir, "videos",
                                f"{os.path.basename(rdir)}_{(label or 'untrained').replace(',', '').replace(' ', '_')}.mp4")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fps = int(round(1 / env.dt))
    with imageio.get_writer(path, fps=fps, macro_block_size=1) as w:
        for _ in range(int(seconds / env.dt)):
            obs, _, term, trunc, _ = env.step(predict(obs) if predict else _hold(env))
            w.append_data(env.render())
            if term:
                for _ in range(fps):                      # one more second of the fall
                    w.append_data(env.render())
                obs, _ = env.reset()
    print(f"[video] {label or 'no policy yet (standing servos)'} -> {path}")
    return path


def gui(robot_dir, rdir, duration=None, v=None):
    import mujoco.viewer

    from walker.common import best_policy, load_policy
    env = _env(robot_dir, v)
    if v is None:
        env.v_fixed = env.v_max * 0.7
    obs, _ = env.reset(seed=0)
    predict, label = load_policy(robot_dir, rdir)
    stamp = best_policy(rdir)
    print(f"[gui] {os.path.basename(robot_dir)}: {label or 'no policy yet - holding the standing pose'}. "
          "Close the window to quit; it reloads the policy when training saves a newer one.")
    t_end = time.time() + duration if duration else None
    last_check = time.time()
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.base
        viewer.cam.distance = 3.0 * max(env.h0, 0.3)
        while viewer.is_running() and (t_end is None or time.time() < t_end):
            t0 = time.time()
            obs, _, term, trunc, _ = env.step(predict(obs) if predict else _hold(env))
            if term or trunc:
                obs, _ = env.reset()
            viewer.sync()
            if time.time() - last_check > 10:              # a newer checkpoint? reload it
                last_check = time.time()
                now = best_policy(rdir)
                if now and now != stamp:
                    stamp = now
                    predict, label = load_policy(robot_dir, rdir)
                    print(f"[gui] now playing {label}")
            time.sleep(max(0.0, env.dt - (time.time() - t0)))
