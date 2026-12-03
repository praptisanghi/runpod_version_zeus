"""Configuration of the Zeus walking task (Isaac Lab 2.3 DirectRLEnv)."""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .asset import JOINT_NAMES, ZEUS_CFG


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

    # ---- spaces: obs = lin vel 3, ang vel 3, gravity 3, command 3, q 8, dq 8, last action 8, phase 2 ----
    joint_names = JOINT_NAMES
    action_space = 8
    observation_space = 38
    state_space = 0
    action_scale = 0.5            # rad: target = zero pose + 0.5 * action (joint range is +-0.785)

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
    robot: ArticulationCfg = ZEUS_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, track_air_time=True)
    foot_body_regex = ".*_foot"
    base_body_name = "base_link"
    viewer: ViewerCfg = ViewerCfg(eye=(2.0, 2.0, 1.0), lookat=(0.0, 0.0, 0.4),
                                  origin_type="asset_root", asset_name="robot", env_index=0)

    # ---- commands (body frame), resampled every resample_s ----
    cmd_vx = (0.0, 0.5)           # m/s forward
    cmd_vy = (0.0, 0.0)
    cmd_wz = (-0.3, 0.3)          # rad/s yaw
    standing_prob = 0.1           # share of commands that are "stand still"
    resample_s = 10.0
    gait_period_s = 0.8           # clock given to the policy (sin, cos)

    # ---- termination ----
    fall_height = 0.45            # base_link below this (m) = fallen (reference env: 0.45)
    min_upright = 0.6             # cos(tilt) below this = fallen (reference env: 0.6)

    # ---- reward weights (x step_dt, as in Isaac Lab's manager-based tasks) ----
    rew_track_lin_vel = 1.5
    rew_track_ang_vel = 0.75
    rew_lin_vel_z = -0.5
    rew_ang_vel_xy = -0.05
    rew_orientation = -1.0
    rew_torque = -1.0e-5
    rew_joint_acc = -1.25e-7
    rew_action_rate = -0.01
    rew_feet_air_time = 1.0
    feet_air_time_threshold = 0.4
    rew_feet_slide = -0.25
    rew_hip_roll_dev = -0.2
    rew_joint_limits = -1.0
    rew_termination = -200.0
    track_std = 0.5               # tracking reward = exp(-err^2 / std^2)
