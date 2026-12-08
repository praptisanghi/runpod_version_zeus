"""Biped walking task (Zeus by default): velocity-command tracking on flat ground (Isaac Lab 2.3).

Action (N): joint position targets = zero pose + action_scale * action, tracked by the
            implicit PD drives (Kp/Kd from the MuJoCo reference).
Observation (14 + 3N): base linear and angular velocity (body frame), projected gravity,
            command (vx, vy, wz), joint positions and velocities, last action, gait clock.
            Without OBS_BASE_LIN_VEL (robots to deploy): 11 + 3N, no linear velocity.
Reward: velocity tracking, foot air time (one foot in the air at a time), and the usual
            smoothness / posture penalties of Isaac Lab's flat-ground biped tasks.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import sample_uniform

from .zeus_env_cfg import ZeusWalkEnvCfg


class ZeusWalkEnv(DirectRLEnv):
    cfg: ZeusWalkEnvCfg

    def __init__(self, cfg: ZeusWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device

        self._joint_ids, joint_names = self.robot.find_joints(self.cfg.joint_names, preserve_order=True)
        nj = len(self._joint_ids)
        assert nj == self.cfg.action_space, f"expected {self.cfg.action_space} joints, found {joint_names}"
        low = [nm.lower() for nm in joint_names]
        self._roll_ids = [i for i, nm in enumerate(low) if "hip_roll" in nm or "ankle_roll" in nm]
        self._knee_ids = [i for i, nm in enumerate(low) if "knee" in nm]
        # bend direction per knee (a list when the legs are mirrored, e.g. [-1, +1])
        ks = self.cfg.knee_flex_sign
        ks = list(ks) if isinstance(ks, (list, tuple)) else [ks] * len(self._knee_ids)
        assert len(ks) == len(self._knee_ids), f"knee_flex_sign {ks} vs knees {[joint_names[i] for i in self._knee_ids]}"
        self._knee_sign = torch.tensor(ks, dtype=torch.float, device=dev)

        self._actions = torch.zeros(n, nj, device=dev)
        self._prev_actions = torch.zeros(n, nj, device=dev)
        self._targets = torch.zeros(n, nj, device=dev)
        self._commands = torch.zeros(n, 3, device=dev)
        self._default_q = self.robot.data.default_joint_pos[:, self._joint_ids].clone()
        lim = self.robot.data.soft_joint_pos_limits[:, self._joint_ids]
        self._q_lo, self._q_hi = lim[..., 0].clone(), lim[..., 1].clone()
        self._resample_steps = max(1, int(round(self.cfg.resample_s / self.step_dt)))
        self._spring_ids = None
        if self.cfg.springs:
            self._spring_ids, spring_names = self.robot.find_joints(list(self.cfg.springs["joints"]))
            print(f"[zeus] springs: {spring_names}")
        # observation noise (uniform +-): ang vel, gravity, joint pos, joint vel (scaled as observed)
        nz = [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + [0.01] * nj + [0.075] * nj + [0.0] * (nj + 2)
        if self.cfg.obs_base_lin_vel:
            nz = [0.1] * 3 + nz
        self._obs_noise = torch.tensor(nz, device=dev) if self.cfg.obs_noise else None

        # sim-to-real randomisation (zeus_env_cfg.py); every draw is per episode
        c = self.cfg
        self._fric = None
        if c.joint_friction:
            assert len(c.joint_friction) == nj, f"joint_friction needs {nj} values"
            self._fric_base = torch.tensor(c.joint_friction, dtype=torch.float, device=dev)
            self._fric = self._fric_base.repeat(n, 1)
        self._pd_rand = tuple(c.kp_scale) != (1.0, 1.0) or tuple(c.kd_scale) != (1.0, 1.0)
        self._kp0 = torch.tensor(c.motor_kp, dtype=torch.float, device=dev)
        self._kd0 = torch.tensor(c.motor_kd, dtype=torch.float, device=dev)
        self._q_off = torch.zeros(n, nj, device=dev)
        self._g_bias = torch.zeros(n, 3, device=dev)
        self._q_obs0 = (3 if c.obs_base_lin_vel else 0) + 9          # joint_pos block in the obs
        self._g_obs0 = (3 if c.obs_base_lin_vel else 0) + 3          # gravity block
        self._push_steps = max(1, int(round(c.push_interval_s / self.step_dt)))
        print(f"[zeus] sim-to-real: friction {c.joint_friction} x{tuple(c.friction_scale)}, "
              f"kp x{tuple(c.kp_scale)}, kd x{tuple(c.kd_scale)}, joint offset +-{c.joint_offset} rad, "
              f"gravity bias +-{c.gravity_bias}, push {c.push_vel} m/s / {c.push_interval_s} s, "
              f"delay 0-{c.action_delay_max} substeps, friction ramp {c.friction_ramp_iters} it")

        # feet: same body order in the contact sensor and in the articulation
        self._feet_sensor_ids, feet = self.contact_sensor.find_bodies(self.cfg.foot_bodies, preserve_order=True)
        assert len(feet) == 2, f"expected 2 feet {self.cfg.foot_bodies}, found {feet}"
        self._feet_body_ids, _ = self.robot.find_bodies(feet, preserve_order=True)
        try:
            self._base_sensor_ids, _ = self.contact_sensor.find_bodies(self.cfg.base_body_name)
        except ValueError:
            self._base_sensor_ids = None
            print(f"[zeus] no contact sensor on {self.cfg.base_body_name!r}: base-contact termination off")

        print(f"[zeus] joints (policy order): {joint_names}")
        print(f"[zeus] bodies: {self.robot.body_names}")
        print(f"[zeus] feet: {feet}  sensor bodies: {self.contact_sensor.body_names}")

        self._reward_names = [
            "track_lin_vel", "track_ang_vel", "lin_vel_z", "ang_vel_xy", "orientation", "torque",
            "joint_acc", "action_rate", "feet_air_time", "feet_slide", "hip_roll_dev",
            "joint_limits", "termination", "feet_clearance", "gait_phase", "knee_straight",
            "flight", "swing_high", "feet_width", "action_saturation"]
        self._episode_sums = {k: torch.zeros(n, device=dev) for k in self._reward_names}

        # CaT: constraints as terminations (see zeus_env_cfg.py)
        self._raw_actions = torch.zeros(n, nj, device=dev)
        # actuation delay (see zeus_env_cfg.action_delay_max)
        self._delay_max = int(self.cfg.action_delay_max)
        self._delay = torch.zeros(n, dtype=torch.long, device=dev)
        self._old_targets = torch.zeros(n, nj, device=dev)
        self._substep = 0
        self._cat_on = bool(self.cfg.cat_enable)
        self._cat_p = {k: float(v) for k, v in dict(self.cfg.cat_p_max).items()}
        bad = set(self._cat_p) - {"torque", "joint_vel", "joint_pos", "action"}
        assert not bad, f"cat_p_max: unknown constraints {bad}"
        self._cat_tau = torch.tensor(self.cfg.cat_tau_max, dtype=torch.float, device=dev)
        self._cat_vel = torch.tensor(self.cfg.cat_vel_max, dtype=torch.float, device=dev)
        self._cat_scale = {k: float(dict(self.cfg.cat_scale)[k]) for k in self._cat_p}
        self._cat_viol = {k: torch.zeros(n, device=dev) for k in self._cat_p}
        self._cat_died = torch.zeros(n, dtype=torch.bool, device=dev)
        self._cat_steps = 0                       # env steps so far (for the p_max ramp)
        if self._cat_on:
            print(f"[zeus] CaT on: p_max {self._cat_p}, torque <= {self.cfg.cat_torque_frac} x "
                  f"{self._cat_tau.tolist()}, joint speed <= {self._cat_vel.tolist()}")

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self.contact_sensor
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    # ---------------------------------------------------------------- actions
    def _pre_physics_step(self, actions: torch.Tensor):
        due = (self.episode_length_buf % self._resample_steps == 0).nonzero(as_tuple=False).squeeze(-1)
        if due.numel() > 0:
            self._resample_commands(due)
        if self.cfg.push_vel > 0.0:
            push = ((self.episode_length_buf % self._push_steps == 0) & (self.episode_length_buf > 0)
                    ).nonzero(as_tuple=False).squeeze(-1)
            if push.numel() > 0:
                v = self.robot.data.root_vel_w[push].clone()
                v[:, :2] += sample_uniform(-self.cfg.push_vel, self.cfg.push_vel, (push.numel(), 2), device=self.device)
                self.robot.write_root_velocity_to_sim(v, push)
        self._raw_actions = actions.detach().clone()
        self._old_targets = self._targets.clone()
        self._substep = 0
        self._actions = torch.clamp(actions, -1.0, 1.0)
        t = self._default_q + self.cfg.action_scale * self._actions
        self._targets = torch.max(torch.min(t, self._q_hi), self._q_lo)

    def _apply_action(self):
        t = self._targets
        if self.cfg.joint_offset:   # encoder zero error: the drive holds the MEASURED angle at the target
            t = t - self._q_off
        if self._delay_max > 0:     # this env's new targets are not at the drives yet
            old = self._old_targets - self._q_off if self.cfg.joint_offset else self._old_targets
            t = torch.where((self._substep < self._delay).unsqueeze(1), old, t)
            self._substep += 1
        self.robot.set_joint_position_target(t, joint_ids=self._joint_ids)
        if self._fric is not None:  # gearbox friction against the motion (feed-forward effort)
            dq = self.robot.data.joint_vel[:, self._joint_ids]
            self.robot.set_joint_effort_target(-self._fric * torch.tanh(dq / self.cfg.friction_v0),
                                               joint_ids=self._joint_ids)

    # ------------------------------------------------------------ observation
    def _phase(self) -> torch.Tensor:
        return (self.episode_length_buf.float() * self.step_dt / self.cfg.gait_period_s) % 1.0

    def _get_observations(self) -> dict:
        d = self.robot.data
        ph = 2.0 * math.pi * self._phase()
        obs = torch.cat(([d.root_lin_vel_b] if self.cfg.obs_base_lin_vel else []) + [
            d.root_ang_vel_b,
            d.projected_gravity_b,
            self._commands,
            d.joint_pos[:, self._joint_ids] - self._default_q,
            0.05 * d.joint_vel[:, self._joint_ids],
            self._actions,
            torch.sin(ph).unsqueeze(-1),
            torch.cos(ph).unsqueeze(-1),
        ], dim=-1)
        if self.cfg.joint_offset or self.cfg.gravity_bias:   # calibration errors, fixed per episode
            obs = obs.clone()
            nj = self._q_off.shape[1]
            obs[:, self._q_obs0:self._q_obs0 + nj] += self._q_off
            obs[:, self._g_obs0:self._g_obs0 + 3] += self._g_bias
        if self._obs_noise is not None:
            obs = obs + (2.0 * torch.rand_like(obs) - 1.0) * self._obs_noise
        self._prev_actions = self._actions.clone()
        return {"policy": obs}

    # ----------------------------------------------------------------- reward
    def _get_rewards(self) -> torch.Tensor:
        c, d, s = self.cfg, self.robot.data, self.contact_sensor.data
        dt = self.step_dt
        q = d.joint_pos[:, self._joint_ids]

        lin_err = torch.sum(torch.square(self._commands[:, :2] - d.root_lin_vel_b[:, :2]), dim=1)
        yaw_err = torch.square(self._commands[:, 2] - d.root_ang_vel_b[:, 2])

        # biped air time (Isaac Lab mdp.feet_air_time_positive_biped): reward single support
        air = s.current_air_time[:, self._feet_sensor_ids]
        touch = s.current_contact_time[:, self._feet_sensor_ids]
        in_contact = touch > 0.0
        mode_time = torch.where(in_contact, touch, air)
        single = torch.sum(in_contact.int(), dim=1) == 1
        air_rew = torch.min(torch.where(single.unsqueeze(-1), mode_time, torch.zeros_like(mode_time)), dim=1)[0]
        air_rew = torch.clamp(air_rew, max=c.feet_air_time_threshold)
        air_rew *= torch.norm(self._commands[:, :2], dim=1) > 0.1

        # feet sliding while in contact
        f_hist = s.net_forces_w_history[:, :, self._feet_sensor_ids].norm(dim=-1).max(dim=1)[0]
        foot_vel = d.body_lin_vel_w[:, self._feet_body_ids, :2].norm(dim=-1)
        slide = torch.sum(foot_vel * (f_hist > 1.0), dim=1)

        out_of_limits = -(q - self._q_lo).clamp(max=0.0) + (q - self._q_hi).clamp(min=0.0)

        moving = (torch.norm(self._commands[:, :2], dim=1) > 0.1).float()
        # swing foot height above the lower (stance) foot, capped at the target
        fz = d.body_pos_w[:, self._feet_body_ids, 2]
        lift = (fz - fz.min(dim=1, keepdim=True)[0]).clamp(max=c.feet_clearance_target)
        clearance = torch.sum(lift * (~in_contact), dim=1) / c.feet_clearance_target * moving
        # gait clock: left foot on the ground in the first half of the period, right in the second
        first = (self._phase() < 0.5).unsqueeze(-1)
        want = torch.cat([first, ~first], dim=1)
        want = torch.where(moving.bool().unsqueeze(-1), want, torch.ones_like(want))
        phase_match = torch.mean((in_contact == want).float(), dim=1)
        # knees kept bent: penalty for less than knee_bent_min of bend
        bend = self._knee_sign * q[:, self._knee_ids]
        knee_straight = torch.sum((c.knee_bent_min - bend).clamp(min=0.0), dim=1)
        # no flight phase, no needlessly high steps
        flight = (torch.sum(in_contact.int(), dim=1) == 0).float()
        swing_high = torch.sum((fz - fz.min(dim=1, keepdim=True)[0] - c.swing_height_max).clamp(min=0.0), dim=1)
        # feet apart sideways (heading frame): left foot minus right foot along the body's y axis
        qw, qx, qy, qz = d.root_quat_w.unbind(-1)
        yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        dxy = d.body_pos_w[:, self._feet_body_ids[0], :2] - d.body_pos_w[:, self._feet_body_ids[1], :2]
        width = -torch.sin(yaw) * dxy[:, 0] + torch.cos(yaw) * dxy[:, 1]
        feet_width = (c.feet_width_min - width).clamp(min=0.0)

        terms = {
            "track_lin_vel": c.rew_track_lin_vel * torch.exp(-lin_err / c.track_std ** 2),
            "track_ang_vel": c.rew_track_ang_vel * torch.exp(-yaw_err / c.track_std ** 2),
            "lin_vel_z": c.rew_lin_vel_z * torch.square(d.root_lin_vel_b[:, 2]),
            "ang_vel_xy": c.rew_ang_vel_xy * torch.sum(torch.square(d.root_ang_vel_b[:, :2]), dim=1),
            "orientation": c.rew_orientation * torch.sum(torch.square(d.projected_gravity_b[:, :2]), dim=1),
            "torque": c.rew_torque * torch.sum(torch.square(d.applied_torque[:, self._joint_ids]), dim=1),
            "joint_acc": c.rew_joint_acc * torch.sum(torch.square(d.joint_acc[:, self._joint_ids]), dim=1),
            "action_rate": c.rew_action_rate * torch.sum(torch.square(self._actions - self._prev_actions), dim=1),
            "feet_air_time": c.rew_feet_air_time * air_rew,
            "feet_slide": c.rew_feet_slide * slide,
            "hip_roll_dev": c.rew_hip_roll_dev * torch.sum(torch.abs(q[:, self._roll_ids] - self._default_q[:, self._roll_ids]), dim=1),
            "joint_limits": c.rew_joint_limits * torch.sum(out_of_limits, dim=1),
            "termination": c.rew_termination * self.reset_terminated.float(),
            "feet_clearance": c.rew_feet_clearance * clearance,
            "gait_phase": c.rew_gait_phase * phase_match,
            "knee_straight": c.rew_knee_straight * knee_straight,
            "flight": c.rew_flight * flight * moving,
            "swing_high": c.rew_swing_high * swing_high,
            "feet_width": c.rew_feet_width * feet_width,
            "action_saturation": c.rew_action_saturation
            * torch.sum((self._raw_actions.abs() - 1.0).clamp(min=0.0, max=10.0), dim=1),
        }
        reward = torch.zeros(self.num_envs, device=self.device)
        for k, v in terms.items():
            v = v * dt
            reward += v
            self._episode_sums[k] += v
        return reward

    # ------------------------------------------------------------------ dones
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.robot.data
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        height = d.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]
        upright = -d.projected_gravity_b[:, 2]
        died = (height < self.cfg.fall_height) | (upright < self.cfg.min_upright)
        if self._base_sensor_ids is not None:
            f = self.contact_sensor.data.net_forces_w_history[:, :, self._base_sensor_ids].norm(dim=-1)
            died |= torch.any(f.max(dim=1)[0] > 1.0, dim=1)
        self._cat_died = self._cat_terminations(died)
        return died | self._cat_died, time_out

    def _cat_constraints(self) -> dict[str, torch.Tensor]:
        """Violation per env and policy joint (0 = inside the limit)."""
        d = self.robot.data
        q = d.joint_pos[:, self._joint_ids]
        dq = d.joint_vel[:, self._joint_ids]
        tau = d.computed_torque[:, self._joint_ids]          # PD torque asked, before the effort clip
        return {
            "torque": (tau.abs() - self.cfg.cat_torque_frac * self._cat_tau).clamp(min=0.0) / self._cat_tau,
            "joint_vel": (dq.abs() - self._cat_vel).clamp(min=0.0) / self._cat_vel,
            "joint_pos": (self._q_lo - q).clamp(min=0.0) + (q - self._q_hi).clamp(min=0.0),
            "action": (self._raw_actions.abs() - 1.0).clamp(min=0.0),
        }

    def _cat_terminations(self, died: torch.Tensor) -> torch.Tensor:
        """CaT: end the episode with probability delta = max over constraints and joints."""
        if not self._cat_on:
            return torch.zeros_like(died)
        self._cat_steps += 1
        ramp = min(1.0, self._cat_steps / max(1, int(self.cfg.cat_ramp_steps)))
        delta = torch.zeros(self.num_envs, device=self.device)
        for k, c in self._cat_constraints().items():
            if k not in self._cat_p:
                continue
            dk = self._cat_p[k] * ramp * (c / self._cat_scale[k]).clamp(max=1.0)
            delta = torch.maximum(delta, dk.max(dim=1)[0])
            self._cat_viol[k] += (c.max(dim=1)[0] > 0.0).float()
        return (torch.rand_like(delta) < delta) & ~died

    # ------------------------------------------------------------------ reset
    def _resample_commands(self, env_ids: torch.Tensor):
        n, c = len(env_ids), self.cfg
        cmd = torch.stack([
            sample_uniform(c.cmd_vx[0], c.cmd_vx[1], (n,), device=self.device),
            sample_uniform(c.cmd_vy[0], c.cmd_vy[1], (n,), device=self.device),
            sample_uniform(c.cmd_wz[0], c.cmd_wz[1], (n,), device=self.device),
        ], dim=-1)
        stand = torch.rand(n, device=self.device) < c.standing_prob
        cmd[stand] = 0.0
        self._commands[env_ids] = cmd

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # episode statistics -> rsl_rl log ("Episode_Reward/...")
        log = {}
        for k, v in self._episode_sums.items():
            log[f"Episode_Reward/{k}"] = torch.mean(v[env_ids]) / self.max_episode_length_s
            v[env_ids] = 0.0
        log["Episode_Termination/fell"] = torch.count_nonzero(self.reset_terminated[env_ids] & ~self._cat_died[env_ids]).item()
        log["Episode_Termination/constraint"] = torch.count_nonzero(self._cat_died[env_ids]).item()
        steps = self.episode_length_buf[env_ids].float().clamp(min=1.0)
        for k, v in self._cat_viol.items():       # share of steps with the limit broken (any joint)
            log[f"Episode_Constraint/{k}"] = torch.mean(v[env_ids] / steps).item()
            v[env_ids] = 0.0
        log["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self.extras["log"] = log

        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._targets[env_ids] = self._default_q.expand(self.num_envs, -1)[env_ids]
        if self._delay_max > 0:
            self._delay[env_ids] = torch.randint(0, self._delay_max + 1, (len(env_ids),), device=self.device)
        self._resample_commands(env_ids)

        q = self.robot.data.default_joint_pos[env_ids].clone()
        q[:, self._joint_ids] += sample_uniform(-0.05, 0.05, (len(env_ids), len(self._joint_ids)), device=self.device)
        dq = self.robot.data.default_joint_vel[env_ids].clone()
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self._terrain.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(q, dq, None, env_ids)

        m, nj, c = len(env_ids), len(self._joint_ids), self.cfg
        if self._fric is not None:
            ramp = 1.0
            if c.friction_ramp_iters > 0:   # common_step_counter counts policy steps; 24 per iteration
                ramp = min(1.0, self.common_step_counter / (24.0 * c.friction_ramp_iters))
            self._fric[env_ids] = ramp * self._fric_base * sample_uniform(
                c.friction_scale[0], c.friction_scale[1], (m, nj), device=self.device)
        if self._pd_rand:
            kp = self._kp0 * sample_uniform(c.kp_scale[0], c.kp_scale[1], (m, nj), device=self.device)
            kd = self._kd0 * sample_uniform(c.kd_scale[0], c.kd_scale[1], (m, nj), device=self.device)
            self.robot.write_joint_stiffness_to_sim(kp, joint_ids=self._joint_ids, env_ids=env_ids)
            self.robot.write_joint_damping_to_sim(kd, joint_ids=self._joint_ids, env_ids=env_ids)
        if c.joint_offset:
            self._q_off[env_ids] = sample_uniform(-c.joint_offset, c.joint_offset, (m, nj), device=self.device)
        if c.gravity_bias:
            self._g_bias[env_ids, :2] = sample_uniform(-c.gravity_bias, c.gravity_bias, (m, 2), device=self.device)

        if self._spring_ids is not None:   # a new spring for every spring, every episode
            sp, shape = self.cfg.springs, (len(env_ids), len(self._spring_ids))
            k = sample_uniform(sp["stiffness"][0], sp["stiffness"][1], shape, device=self.device)
            c = sample_uniform(sp["damping"][0], sp["damping"][1], shape, device=self.device)
            self.robot.write_joint_stiffness_to_sim(k, joint_ids=self._spring_ids, env_ids=env_ids)
            self.robot.write_joint_damping_to_sim(c, joint_ids=self._spring_ids, env_ids=env_ids)
