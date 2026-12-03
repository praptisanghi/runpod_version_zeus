#!/usr/bin/env python3
"""
One command for any biped/humanoid URDF. See QUICKSTART.md.

    python run.py --robot my_robot.urdf              # import (automatic before anything else)
    python run.py --robot my_robot.urdf --gui        # watch it (needs a display)
    python run.py --robot my_robot.urdf --train      # train, headless, all CPU cores (+ GPU)
    python run.py --robot my_robot.urdf --evaluate   # measure the trained policy
    python run.py --robot my_robot.urdf --video      # MP4 of the policy (no display needed)
    python run.py --robot my_robot.urdf --export     # zip everything into results/

--robot takes the URDF, or the name of a robot already imported (robots/<name>/).
Flags combine and run in that order: --train --evaluate --video --export.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _edited(d):
    """robot.json changed by hand since robot.xml was built from it."""
    j, x = os.path.join(d, "robot.json"), os.path.join(d, "robot.xml")
    return not os.path.exists(x) or os.path.getmtime(j) > os.path.getmtime(x) + 1.0


def robot_from_arg(arg, reimport):
    """-> (robot dir, config). Imports a new URDF; rebuilds when the URDF or robot.json
    changed (keeping robot.json edits); --reimport starts again from the URDF alone."""
    from walker.robot import ROBOTS_DIR, import_urdf
    if os.path.isfile(arg):
        name = None
        sha = hashlib.sha256(open(arg, "rb").read()).hexdigest()
        for cand in os.listdir(ROBOTS_DIR) if os.path.isdir(ROBOTS_DIR) else []:
            p = os.path.join(ROBOTS_DIR, cand, "robot.json")
            if os.path.exists(p) and json.load(open(p)).get("source_urdf") == os.path.abspath(arg):
                name = cand
                c = json.load(open(p))
                if c.get("source_sha256") == sha and not reimport and not _edited(os.path.dirname(p)):
                    return os.path.dirname(p), c
        c = import_urdf(arg, name=name, keep_config=not reimport)
        return os.path.join(ROBOTS_DIR, c["name"]), c
    d = os.path.join(ROBOTS_DIR, arg)
    if os.path.exists(os.path.join(d, "robot.json")):
        c = json.load(open(os.path.join(d, "robot.json")))
        if reimport or _edited(d):
            if not os.path.isfile(c.get("source_urdf", "")):
                if reimport:
                    raise SystemExit(f"--reimport: the source URDF {c.get('source_urdf')} is not on this machine")
                return d, c                         # e.g. a downloaded result: use as built
            print("[robot] robot.json changed: rebuilding the model with your edits")
            c = import_urdf(c["source_urdf"], name=arg, keep_config=not reimport)
        return d, c
    raise SystemExit(f"--robot {arg}: no such URDF file and no imported robot of that name")


def summary(c):
    j = c["joints"]
    print(f"[robot] {c['name']}: {c['mass_kg']} kg, stands {c['stand_height_m']} m, "
          f"{len(j)} joints ({sum(x.get('controlled', True) for x in j)} driven by the policy), "
          f"feet {c['feet']['left']} / {c['feet']['right']}")
    if c["locked_joints"]:
        print(f"[robot] locked (passive) joints: {', '.join(c['locked_joints'])}")
    print(f"[robot] config: robots/{c['name']}/robot.json  (edit it, then re-run: your edits are kept)")


def selftest():
    """Import the example robot, step the env, a few training steps - a working install."""
    import numpy as np

    from walker.env import WalkEnv
    from walker.robot import import_urdf, robot_dir
    c = import_urdf(os.path.join(HERE, "examples", "simple_biped.urdf"), name="_selftest", keep_config=False)
    d = robot_dir("_selftest")
    env = WalkEnv(d, randomize=True, seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(50):
        obs, r, term, trunc, _ = env.step(np.zeros(env.action_space.shape))
        assert np.isfinite(obs).all() and np.isfinite(r)
        if term:
            break
    print(f"[selftest] import + {c['name']} env ok: {env.obs_dim} obs, {env.action_space.shape[0]} actions, "
          f"stood {env.t * env.dt:.1f} s on its servos")
    import shutil
    shutil.rmtree(d, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", help="URDF file, or the name of an imported robot")
    ap.add_argument("--gui", action="store_true", help="interactive viewer (needs a display)")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--video", action="store_true", help="MP4 of the current policy, headless")
    ap.add_argument("--export", action="store_true", help="zip robot, runs, eval, videos into results/")
    ap.add_argument("--run", default="walk", help="training run name (default walk)")
    ap.add_argument("--steps", type=int, default=30_000_000, help="total training steps")
    ap.add_argument("--envs", default="auto", help="parallel simulators (default: all CPUs)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--save-every", type=int, default=1_000_000)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--checkpoint", type=int, default=None,
                    help="--evaluate/--video this checkpoint (steps) instead of the newest")
    ap.add_argument("--speed", type=float, default=None, help="commanded speed for --gui/--video")
    ap.add_argument("--seconds", type=float, default=10.0, help="--video length")
    ap.add_argument("--duration", type=float, default=None, help="close --gui after N s")
    ap.add_argument("--reimport", action="store_true", help="rebuild robot.json from the URDF (drops edits)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.robot:
        ap.error("--robot is required")
    rdir, cfg = robot_from_arg(a.robot, a.reimport)
    summary(cfg)
    from walker.common import run_dir
    run = run_dir(rdir, a.run)
    if a.train:
        from walker.train import train
        train(rdir, run=a.run, steps=a.steps, envs=a.envs, device=a.device, save_every=a.save_every)
    if a.evaluate:
        from walker.play import evaluate
        evaluate(rdir, run, episodes=a.episodes, steps=a.checkpoint)
    if a.video:
        from walker.play import video
        video(rdir, run, seconds=a.seconds, v=a.speed, steps=a.checkpoint)
    if a.gui:
        from walker.play import gui
        gui(rdir, run, duration=a.duration, v=a.speed)
    if a.export:
        from walker.export import export
        export(rdir)
    if not any((a.train, a.evaluate, a.video, a.gui, a.export)):
        print("[robot] imported. Next: --gui to look at it, --train to teach it to walk.")


if __name__ == "__main__":
    main()
