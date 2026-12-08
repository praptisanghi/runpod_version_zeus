"""Task configuration (Isaac Lab 2.3 DirectRLEnv). Robot-specific values come from robot_settings.py."""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from . import robot_settings as R
from .asset import JOINT_NAMES, ROBOT_CFG


# per-robot overrides of the reward settings below (robot_settings.REWARDS = {"rew_...": w, ...})
_RW = dict(getattr(R, "REWARDS", {}))
_KNOWN = set()


def _w(name, default):
    _KNOWN.add(name)
    return _RW.get(name, default)


def _per_joint(key, default):
    """ACTUATORS value per policy joint (regex match, last group wins, as in asset.py)."""
    import re
    out = []
    for n in JOINT_NAMES:
        v = default
        for g in R.ACTUATORS.values():
            if any(re.fullmatch(p, n) for p in g["joints"]):
                v = g.get(key, default)
        out.append(float(v))
    return out


@configclass
class ZeusWalkEnvCfg(DirectRLEnvCfg):
    # ---- timing: physics 200 Hz, policy 50 Hz (MuJoCo reference: policy 50 Hz) ----
    episode_length_s = 20.0
    decimation = 4
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=4,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    )

    # ---- spaces: obs = [lin vel 3], ang vel 3, gravity 3, command 3, q N, dq N, last action N, phase 2 ----
    # (lin vel only if OBS_BASE_LIN_VEL: a real robot cannot measure it)
    joint_names = JOINT_NAMES
    obs_base_lin_vel = bool(getattr(R, "OBS_BASE_LIN_VEL", True))
    obs_noise = bool(getattr(R, "OBS_NOISE", False))
    action_space = len(JOINT_NAMES)
    observation_space = (14 if obs_base_lin_vel else 11) + 3 * len(JOINT_NAMES)
    state_space = 0
    action_scale = R.ACTION_SCALE   # rad: target = nominal pose + action_scale * action

    # ---- scene ----
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.0, replicate_physics=True)
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
        debug_vis=False,
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, track_air_time=True)
    springs = getattr(R, "SPRINGS", None)     # passive springs: stiffness/damping redrawn per episode
    foot_bodies = list(R.FEET)
    base_body_name = R.BASE_BODY
    viewer: ViewerCfg = ViewerCfg(eye=(2.0, 2.0, 1.0), lookat=(0.0, 0.0, 0.4),
                                  origin_type="asset_root", asset_name="robot", env_index=0)

    # ---- commands (body frame), resampled every resample_s ----
    cmd_vx = _w("cmd_vx", (0.0, 0.5))           # m/s forward (robot settings may narrow it)
    cmd_vy = (0.0, 0.0)
    cmd_wz = (-0.3, 0.3)          # rad/s yaw
    standing_prob = 0.1           # share of commands that are "stand still"
    resample_s = 10.0
    gait_period_s = 0.8           # clock given to the policy (sin, cos)

    # ---- termination ----
    fall_height = R.FALL_HEIGHT   # base below this (m) = fallen
    min_upright = 0.6             # cos(tilt) below this = fallen (reference env: 0.6)

    # ---- reward weights (x step_dt, as in Isaac Lab's manager-based tasks) ----
    rew_track_lin_vel = _w("rew_track_lin_vel", 1.5)
    rew_track_ang_vel = _w("rew_track_ang_vel", 0.75)
    rew_lin_vel_z = _w("rew_lin_vel_z", -0.5)
    rew_ang_vel_xy = _w("rew_ang_vel_xy", -0.05)
    rew_orientation = _w("rew_orientation", -1.0)
    rew_torque = _w("rew_torque", -1.0e-5)
    rew_joint_acc = _w("rew_joint_acc", -1.25e-7)
    rew_action_rate = _w("rew_action_rate", -0.01)
    rew_feet_air_time = _w("rew_feet_air_time", 1.0)
    feet_air_time_threshold = _w("feet_air_time_threshold", 0.4)
    rew_feet_slide = _w("rew_feet_slide", -0.25)
    rew_hip_roll_dev = _w("rew_hip_roll_dev", -0.2)
    rew_joint_limits = _w("rew_joint_limits", -1.0)
    rew_termination = _w("rew_termination", -200.0)
    track_std = _w("track_std", 0.5)               # tracking reward = exp(-err^2 / std^2)

    # ---- gait shaping (off by default; robot_settings.REWARDS switches them on) ----
    rew_feet_clearance = _w("rew_feet_clearance", 0.0)      # swing foot up to feet_clearance_target above the stance foot
    feet_clearance_target = _w("feet_clearance_target", 0.08)  # m
    rew_gait_phase = _w("rew_gait_phase", 0.0)          # feet follow the gait clock: left stance 1st half, right 2nd half
    rew_knee_straight = _w("rew_knee_straight", 0.0)       # penalty: knee straighter than knee_bent_min (sign: KNEE_FLEX_SIGN)
    knee_bent_min = _w("knee_bent_min", 0.15)          # rad of bend the knee should keep
    knee_flex_sign = _w("knee_flex_sign", -1.0)
    rew_flight = _w("rew_flight", 0.0)                # penalty: both feet in the air (hopping/running)
    rew_swing_high = _w("rew_swing_high", 0.0)        # penalty per m of swing foot above swing_height_max
    swing_height_max = _w("swing_height_max", 0.12)   # m above the stance foot
    rew_feet_width = _w("rew_feet_width", 0.0)        # penalty per m of feet closer than feet_width_min
    feet_width_min = _w("feet_width_min", 0.18)       # m, sideways, in the body's heading frame
    # penalty per unit of RAW action beyond +-1 (each joint's excess capped at 10). The robot clips
    # actions to +-1, so a policy that outputs 30 means nothing there: keep it inside the range.
    rew_action_saturation = _w("rew_action_saturation", 0.0)
    # actuation delay: each episode the new targets reach the drives 0..action_delay_max physics
    # substeps (5 ms each) late, as on a robot (Pi -> USB -> board -> CAN). 0 = off.
    action_delay_max = _w("action_delay_max", 0)

    # ---- sim-to-real randomisation (all off by default; robot_settings.REWARDS switches them on) ----
    # gearbox (Coulomb) friction per joint, N*m at the joint, policy order; scaled per episode by
    # a draw from friction_scale. Applied as -F*tanh(dq/friction_v0) every physics step.
    joint_friction = _w("joint_friction", None)
    friction_scale = _w("friction_scale", (0.5, 1.2))
    friction_v0 = _w("friction_v0", 0.05)          # rad/s
    # curriculum: friction x min(1, iteration / friction_ramp_iters); learn to walk first, then
    # meet the real gearbox. 0 = full friction from the start (play.py sets 0).
    friction_ramp_iters = _w("friction_ramp_iters", 0)
    # motor PD gains x a per-episode draw (each joint its own)
    kp_scale = _w("kp_scale", (1.0, 1.0))
    kd_scale = _w("kd_scale", (1.0, 1.0))
    motor_kp = _per_joint("kp", 0.0)
    motor_kd = _per_joint("kd", 0.0)
    # calibration errors the policy cannot see, fixed per episode: joint zero (rad, each joint)
    # and IMU mounting (projected gravity x/y bias, ~sin of the tilt error)
    joint_offset = _w("joint_offset", 0.0)
    gravity_bias = _w("gravity_bias", 0.0)
    # pushes: every push_interval_s, a random horizontal velocity change up to push_vel m/s
    push_vel = _w("push_vel", 0.0)
    push_interval_s = _w("push_interval_s", 5.0)

    # ---- CaT: Constraints as Terminations (Chane-Sane et al. 2024, arXiv 2403.18765) ----
    # Each step, every constraint violation c >= 0 gives a termination probability
    #   delta = p_max * min(1, c / cat_scale)  (fixed scale: the paper's running max c_max let the
    #   limit fade once violations grew large - a policy with actions in the 100s got delta ~ 0.002)
    # and the episode ends with the largest delta (counts as a termination: no future reward).
    # Unlike a penalty, it cannot be traded against reward, so the policy learns to stay inside the
    # limits. p_max ramps up from 0 over cat_ramp_steps env steps (24 per PPO iteration).
    cat_enable = _w("cat_enable", False)
    cat_p_max = _w("cat_p_max", {"torque": 0.25, "joint_vel": 0.25, "joint_pos": 0.1, "action": 0.05})
    # violation that gives the full p_max: torque/speed as a share over the limit, joint angle in rad,
    # action beyond +-1 in action units
    cat_scale = _w("cat_scale", {"torque": 0.25, "joint_vel": 0.25, "joint_pos": 0.05, "action": 0.5})
    cat_torque_frac = _w("cat_torque_frac", 1.0)     # PD torque asked <= frac * effort (effort = 80 % of peak)
    cat_ramp_steps = _w("cat_ramp_steps", 24 * 300)
    cat_tau_max = _per_joint("effort", 100.0)          # policy joint order
    cat_vel_max = _per_joint("velocity", 20.0)         # rad/s



_bad = set(_RW) - _KNOWN
if _bad:
    raise AttributeError(f"[robot] REWARDS: unknown settings {sorted(_bad)} (see zeus_env_cfg.py)")
