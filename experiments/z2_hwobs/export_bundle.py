#!/usr/bin/env python3
"""
export_bundle.py - freeze a train_hw.py run into the bundle zeus_8dof_deploy loads.

    python export_bundle.py --run z2_hwobs_ft3M --name z2_hwobs --out <deploy>/zeus_control_interface/policy/z2_hwobs

Same files and keys as zeus_8dof_deploy zeus_control_interface/scripts/export_policy.py
(policy.npz, golden.npz, manifest.json; policy_runtime.Policy reads them unchanged),
with three differences that script cannot make for this run:
  * the golden rollouts come from ZeusHWEnv, so golden.npz holds the observation
    THIS policy was trained on (contact from the switch rule, foot_z from the
    lower foot), not the baseline's;
  * the manifest's text says 159/53/8 and carries the exact contact and foot_z
    definitions the Pi adapter must reproduce (POLICY_CHANGES.md handover item);
  * it refuses to export unless the deployed stride (gait at --speed) is
    bit-identical to the baseline bundle's, so the firmware's gait_ref.c is
    still the stride this policy trained on and no flash is needed.

source/ gets the training code, config, logs and the final weights, as in the
baseline bundle (sim_check/estimator_loop.py builds its simulator from it).
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "source")
sys.path.insert(0, SRC)
os.environ.setdefault("QUIET_LIMITS", "1")

import numpy as np  # noqa: E402

DEFINITIONS = {
    "contact": ("contact[i] = switch[i] OR foot_z[i] < 0.008 m, i = (left, right). switch = the "
                "foot's centre switch, closed (1) when pressed. In training the switch closes "
                "while the sole-centre point (middle of the bottom of the 210 x 104 mm sole) is "
                "less than g above the floor, g ~ U(0.5, 3) mm per foot per episode. The lower "
                "foot always reads 1. obs_adapter: CONTACT_HEIGHT_M = 0.008."),
    "foot_z": ("foot_z = (z_R, z_L) - min(z_R, z_L), sole centre to sole centre, metres, "
               "right first. The lower foot reads exactly 0; there is no floor offset. "
               "obs_adapter: FLOOR_OFFSET_M = 0."),
    "pelvis_z": "unchanged: base_link height above the lower sole centre.",
    "imu_mount": ("trained with the IMU turned by U(-2, 2) deg roll and pitch per episode, held "
                  "for the episode, applied to quat, gyro and the velocity frame together."),
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True, help="bundle name, e.g. z2_hwobs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None, help="ckpt step count instead of final.zip")
    ap.add_argument("--speed", type=float, default=0.30)
    ap.add_argument("--baseline", required=True, help="baseline bundle dir (z1_softland_tol05)")
    ap.add_argument("--golden-steps", type=int, default=300)
    a = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import zeus_env as ze
    import zeus_env_hw as hw
    import zeus_model as zm

    run = os.path.join(HERE, "runs", a.run)
    if a.checkpoint:
        zp = os.path.join(run, "ckpt", f"ppo_{a.checkpoint}_steps.zip")
        pp = os.path.join(run, "ckpt", f"ppo_vecnormalize_{a.checkpoint}_steps.pkl")
    else:
        zp, pp = os.path.join(run, "final.zip"), os.path.join(run, "final_vecnorm.pkl")
    cfg = json.load(open(os.path.join(run, "config.json")))
    lib_path = os.path.join(SRC, "gait_library.npz")
    env = hw.ZeusHWEnv(lib_path, dr=False, seed=7)
    model = PPO.load(zp, device="cpu")
    vn = VecNormalize.load(pp, DummyVecEnv([lambda: env]))
    vn.training = False

    L = np.load(lib_path, allow_pickle=True)
    row = int(np.argmin(np.abs(L["velocities"] - a.speed)))
    if abs(L["velocities"][row] - a.speed) > 1e-9:
        raise SystemExit(f"{a.speed} is not a library row: {L['velocities']}")
    q, dq, tau = L["q_joints"][row], L["dq_joints"][row], L["tau_joints"][row]
    names = [str(n) for n in L["joint_order"]]
    assert names == list(zm.JOINT_NAMES)
    S, half = zm.mirror_matrix(), q.shape[0] // 2
    for arr in (q, dq, tau):
        assert np.abs(np.roll(arr, -half, axis=0) @ S.T - arr).max() < 1e-9
    old = np.load(os.path.join(a.baseline, "policy.npz"))
    for k, v in (("gait_q", q), ("gait_dq", dq), ("gait_tau", tau)):
        if not np.array_equal(old[k], v):
            raise SystemExit(f"{k} differs from the baseline bundle: the firmware's gait_ref.c "
                             "would no longer be this policy's stride")

    sd = model.policy.state_dict()
    layers = [("mlp_extractor.policy_net.0", 0), ("mlp_extractor.policy_net.2", 1),
              ("mlp_extractor.policy_net.4", 2), ("action_net", 3)]
    w = {}
    for prefix, i in layers:
        w[f"w{i}"] = sd[prefix + ".weight"].numpy().astype(np.float32)
        w[f"b{i}"] = sd[prefix + ".bias"].numpy().astype(np.float32)
    os.makedirs(a.out, exist_ok=True)
    site = env.m.site_pos[env.m.site("imu").id].copy()
    np.savez_compressed(
        os.path.join(a.out, "policy.npz"), n_layers=len(layers), **w,
        obs_mean=vn.obs_rms.mean, obs_var=vn.obs_rms.var, obs_eps=vn.epsilon,
        clip_obs=vn.clip_obs, joint_names=np.array(names),
        spring_order=np.array(zm.SPRING_ORDER), act_scale=ze.ACT_SCALE, act_fc=ze.ACT_FC,
        policy_hz=1.0 / ze.DT, hist=ze.HIST, frame_size=ze.OBS1, imu_in_base=site,
        tilt_stop=ze.TILT_TERM, z_stop=0.40, gait_speed=a.speed,
        gait_period=float(L["T"][row]), gait_q=q, gait_dq=dq, gait_tau=tau)
    for k in ("act_scale", "act_fc", "policy_hz", "hist", "frame_size", "imu_in_base",
              "tilt_stop", "z_stop", "joint_names", "spring_order"):
        assert np.array_equal(np.load(os.path.join(a.out, "policy.npz"))[k], old[k]), k

    O, A = [], []
    for phase in (0.0, 0.5):
        env.set_vcmd(a.speed)
        obs, _ = env.reset(seed=3, options={"phase": phase})
        for _ in range(a.golden_steps // 2):
            act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
            O.append(obs.copy()); A.append(act[0].copy())
            obs, _, term, trunc, _ = env.step(act[0])
            if term or trunc:
                break
    np.savez_compressed(os.path.join(a.out, "golden.npz"), obs=np.array(O), action=np.array(A))

    src_out = os.path.join(a.out, "source")
    os.makedirs(src_out, exist_ok=True)
    for f in ("zeus_env.py", "zeus_env_hw.py", "zeus_model.py", "zeus.xml", "gait_library.npz"):
        shutil.copy2(os.path.join(SRC, f), src_out)
    shutil.copy2(zp, os.path.join(src_out, "final.zip"))
    shutil.copy2(pp, os.path.join(src_out, "final_vecnorm.pkl"))
    for f in ("config.json", "train.log", "eval.csv", "progress.csv", "status.json"):
        if os.path.exists(os.path.join(run, f)):
            shutil.copy2(os.path.join(run, f), src_out)
    shutil.copy2(os.path.join(HERE, "train_hw.py"), src_out)

    manifest = {
        "run": a.run, "variant": zm.VARIANT, "policy_file": os.path.basename(zp),
        "num_timesteps": int(model.num_timesteps),
        "warm_start": "z1_softland_tol05 (6,012,928 steps), weights and normaliser",
        "deployed_speed_m_s": a.speed, "gait_period_s": float(L["T"][row]),
        "network": "MLP 159-256-256-128-8, ELU, deterministic mean",
        "observation": "53 values x 3 frames at 50 Hz, oldest first",
        "observation_definitions": DEFINITIONS,
        "obs_adapter": {"FLOOR_OFFSET_M": 0.0, "CONTACT_HEIGHT_M": 0.008},
        "sha256": {"final.zip": sha(zp), "final_vecnorm.pkl": sha(pp),
                   "gait_library.npz": sha(lib_path), "zeus.xml": sha(zm.XML),
                   "zeus_env.py": sha(os.path.join(SRC, "zeus_env.py")),
                   "zeus_env_hw.py": sha(os.path.join(SRC, "zeus_env_hw.py"))},
        "protocol": "v9 policy block (8 joints, index = bus*4 + (node-1)), unchanged",
        "exported": datetime.date.today().isoformat(),
        "training_config": cfg,
    }
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"exported {a.run} ({os.path.basename(zp)}, {model.num_timesteps} steps) at {a.speed} m/s, "
          f"{len(O)} golden pairs -> {a.out}")


if __name__ == "__main__":
    main()
