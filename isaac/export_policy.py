"""Turn a trained Isaac Lab checkpoint into the folder that runs on the robot (Raspberry Pi).

    python isaac/export_policy.py                      # newest checkpoint of the active robot
    python isaac/export_policy.py --checkpoint isaac/logs/<robot>_walk/<run>/model_1499.pt

Writes isaac/export/<robot>_<iteration>/ and the same folder as a .zip next to it:
    run_policy.py   the program for the robot (numpy only, no torch, no Isaac)
    policy.npz      network weights (+ observation normaliser), and golden input/output pairs
    manifest.json   joint order, standing pose, limits, PD gains, observation layout, timing
    README.md       how to run it on the robot
Needs only torch (no simulator): run it with the Isaac venv's python, or bash isaac/run.sh export.
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def load_settings():
    spec = importlib.util.spec_from_file_location("robot_settings", os.path.join(HERE, "zeus_lab", "robot_settings.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cfg_value(name, default):
    """Read `name = <literal>` from zeus_env_cfg.py without importing Isaac Lab.
    A robot's REWARDS override (e.g. cmd_vx) wins, as in zeus_env_cfg._w."""
    rw = getattr(load_settings(), "REWARDS", {})
    if name in rw:
        return rw[name]
    txt = open(os.path.join(HERE, "zeus_lab", "zeus_env_cfg.py"), encoding="utf-8").read()
    m = re.search(rf"^\s*{name}\s*=\s*([^#\n]+)", txt, re.M)
    if not m:
        return default
    try:
        return eval(m.group(1).strip().rstrip(","), {})        # numbers and tuples only
    except Exception:
        return default


def per_joint(groups, names, key, default=None):
    out = []
    for n in names:
        v = default
        for g in groups.values():
            if any(re.fullmatch(p, n) for p in g["joints"]):
                v = g.get(key, default)
        if v is None:
            raise SystemExit(f"[export] joint {n} has no {key!r} in ACTUATORS")
        out.append(float(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--activation", default="elu", choices=["elu", "relu", "tanh"])
    a = ap.parse_args()

    R = load_settings()
    robot = os.path.splitext(os.path.basename(R.URDF))[0]
    ckpt = a.checkpoint
    if ckpt is None:
        ck = [p for p in glob.glob(os.path.join(HERE, "logs", f"{robot}_walk", "*", "model_*.pt")) if "_smoke" not in p]
        if not ck:
            raise SystemExit(f"[export] no checkpoint in isaac/logs/{robot}_walk/: train first")
        ckpt = max(ck, key=os.path.getmtime)
    it = re.sub(r"\D", "", os.path.basename(ckpt)) or "0"
    print(f"[export] {ckpt}")

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    ms = sd["model_state_dict"]
    idx = sorted({int(k.split(".")[1]) for k in ms if re.match(r"actor\.\d+\.weight$", k)})
    if not idx:
        raise SystemExit(f"[export] no actor.N.weight in the checkpoint; keys: {list(ms)[:10]}")
    W = [ms[f"actor.{i}.weight"].float().numpy() for i in idx]
    B = [ms[f"actor.{i}.bias"].float().numpy() for i in idx]
    n_obs, n_act = W[0].shape[1], W[-1].shape[0]

    # observation normaliser: rsl_rl >= 3 keeps it in the model, older versions next to it
    mean = std = None
    eps = 1e-2
    for pre, src in (("actor_obs_normalizer.", ms), ("", sd.get("obs_norm_state_dict") or {})):
        if f"{pre}_mean" in src:
            mean = src[f"{pre}_mean"].float().numpy().reshape(-1)
            std = src[f"{pre}_std"].float().numpy().reshape(-1)
            eps = 1e-2                              # rsl_rl EmpiricalNormalization default
    if mean is None:
        mean, std, eps = np.zeros(n_obs, np.float32), np.ones(n_obs, np.float32), 0.0
    print(f"[export] actor {n_obs} -> {[w.shape[0] for w in W]}, normaliser {'yes' if eps else 'no'}")

    names = list(R.JOINT_NAMES)
    if n_act != len(names):
        raise SystemExit(f"[export] network has {n_act} outputs, robot_settings has {len(names)} joints: "
                         "the checkpoint belongs to another robot")
    lin = bool(getattr(R, "OBS_BASE_LIN_VEL", True))
    expect = (14 if lin else 11) + 3 * len(names)
    if n_obs != expect:
        raise SystemExit(f"[export] network takes {n_obs} inputs, settings give {expect}: other robot/settings")

    # joint limits as the simulator clamps targets: 95 % of the range around its middle
    lo, hi = [], []
    for n in names:
        lim = next((v for p, v in getattr(R, "JOINT_LIMITS", {}).items() if re.fullmatch(p, n)), (-3.14, 3.14))
        mid, half = 0.5 * (lim[0] + lim[1]), 0.5 * (lim[1] - lim[0]) * 0.95
        lo.append(mid - half)
        hi.append(mid + half)

    # golden pairs: torch reference output for random observations
    act = {"elu": torch.nn.functional.elu, "relu": torch.relu, "tanh": torch.tanh}[a.activation]
    g_obs = np.random.default_rng(0).normal(size=(16, n_obs)).astype(np.float32)
    with torch.no_grad():
        x = (torch.from_numpy(g_obs) - torch.from_numpy(mean)) / (torch.from_numpy(std) + eps)
        for i, (w, b) in enumerate(zip(W, B)):
            x = x @ torch.from_numpy(w).T + torch.from_numpy(b)
            if i < len(W) - 1:
                x = act(x)
    g_act = x.numpy()

    out = os.path.join(HERE, "export", f"{robot}_{it}")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    arrays = {f"W{i}": w for i, w in enumerate(W)} | {f"b{i}": b for i, b in enumerate(B)}
    np.savez(os.path.join(out, "policy.npz"), obs_mean=mean, obs_std=std, obs_eps=np.float32(eps),
             golden_obs=g_obs, golden_act=g_act, **arrays)

    dt = float(cfg_value("dt", 1 / 200)) * int(cfg_value("decimation", 4))
    manifest = {
        "robot": robot, "checkpoint": os.path.relpath(ckpt, REPO), "iteration": int(it),
        "layers": len(W), "activation": a.activation,
        "control_dt": dt, "gait_period_s": float(cfg_value("gait_period_s", 0.8)),
        "joint_names": names,
        "joint_labels": list(getattr(R, "JOINT_LABELS", names)),
        "nominal_pose": [float(R.NOMINAL_POSE.get(n, 0.0)) for n in names],
        "target_min": lo, "target_max": hi,
        "action_scale": float(R.ACTION_SCALE), "action_clip": 1.0,
        "kp": per_joint(R.ACTUATORS, names, "kp"), "kd": per_joint(R.ACTUATORS, names, "kd"),
        "torque_limit": per_joint(R.ACTUATORS, names, "effort"),
        "velocity_limit": per_joint(R.ACTUATORS, names, "velocity", 20.0),
        "obs_base_lin_vel": lin, "joint_vel_scale": 0.05,
        "obs_layout": (["base_lin_vel(3)"] if lin else []) + [
            "base_ang_vel(3) rad/s, body frame", "projected_gravity(3), body frame",
            "command(3) vx m/s, vy m/s, wz rad/s", "joint_pos - nominal_pose (N) rad",
            "0.05 * joint_vel (N) rad/s", "last_action (N)", "sin(2*pi*phase)", "cos(2*pi*phase)"],
        "body_frame": "x forward, y left, z up (the URDF base_link turned by BASE_YAW about z)",
        "base_yaw_vs_urdf": float(getattr(R, "BASE_YAW", 0.0)),
        "base_origin_in_urdf_base": list(getattr(R, "BASE_ORIGIN", (0.0, 0.0, 0.0))),
        "command_ranges": {"vx": list(cfg_value("cmd_vx", (0.0, 0.5))), "wz": list(cfg_value("cmd_wz", (-0.3, 0.3)))},
        "fall_tilt_cos": float(cfg_value("min_upright", 0.6)),
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    deploy = os.path.join(REPO, "deploy")
    for fn in ("run_policy.py", "README.md"):
        shutil.copyfile(os.path.join(deploy, fn), os.path.join(out, fn))

    zp = out + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(out)):
            z.write(os.path.join(out, fn), os.path.join(os.path.basename(out), fn))
    print(f"[export] folder: {out}")
    print(f"[export] zip:    {zp}")
    print("[export] PASS")


if __name__ == "__main__":
    sys.exit(main())
