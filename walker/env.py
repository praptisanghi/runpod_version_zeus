"""
WalkEnv: a walking task for any robot imported by walker.robot, from robot.json alone.

Action   one target per controlled joint, in [-1, 1]:
         target = nominal + action * action_scale (clipped to the joint range), sent to
         MuJoCo position servos (kp, kd, effort from robot.json) at control_hz.
Obs      projected gravity 3 | base angular velocity 3 | base linear velocity 3 (base
         frame) | joint pos - nominal N | joint vel * 0.1 N | previous action N |
         commanded forward speed 1 | gait clock sin, cos 2 | foot contacts 2
Reward   follow the commanded speed, stay upright at standing height, step with
         the gait clock (one foot down while the other swings), small penalties on
         torque, jerky actions, sideways drift, spinning and joint limits.
Ends     torso tilt > 45 deg, base below 55 % of standing height, or anything but a
         foot touching the floor; or after episode_s.

Each episode draws a speed in [0, v_max] (one in five: 0, stand still), floor
friction, a +-10 % base mass and a small start-pose perturbation.
"""
import json
import math
import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

W = dict(vel=1.0, upright=0.5, height=0.3, gait=0.3, alive=0.2, lat=0.5, yaw=0.2,
         torque=0.02, rate=0.05, limit=0.5, fall=5.0)


class WalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, robot_dir, randomize=True, seed=None, v_cmd=None):
        self.cfg = json.load(open(os.path.join(robot_dir, "robot.json")))
        self.m = mujoco.MjModel.from_xml_path(os.path.join(robot_dir, self.cfg["mjcf"]))
        self.d = mujoco.MjData(self.m)
        m, c, t = self.m, self.cfg, self.cfg["task"]
        self.randomize, self.v_fixed = randomize, v_cmd
        self.rng = np.random.default_rng(seed)
        self.decim = max(1, int(round(1.0 / (t["control_hz"] * m.opt.timestep))))
        self.dt = self.decim * m.opt.timestep
        self.ep_steps = int(t["episode_s"] / self.dt)
        self.period, self.v_max, self.scale = t["gait_period_s"], t["v_max"], t["action_scale_rad"]
        self.h0 = c["stand_height_m"]

        joints = c["joints"]
        self.ctrl = [j for j in joints if j.get("controlled", True)]
        self.hold = [j for j in joints if not j.get("controlled", True)]
        aid = lambda n: m.actuator(n).id
        qadr = lambda n: m.jnt_qposadr[m.joint(n).id]
        vadr = lambda n: m.jnt_dofadr[m.joint(n).id]
        self.a_ctrl = np.array([aid(j["name"]) for j in self.ctrl])
        self.a_hold = np.array([aid(j["name"]) for j in self.hold], dtype=int)
        self.q_ctrl = np.array([qadr(j["name"]) for j in self.ctrl])
        self.v_ctrl = np.array([vadr(j["name"]) for j in self.ctrl])
        nom = c["nominal_pose"]
        self.q0 = np.array([nom.get(j["name"], 0.0) for j in self.ctrl])
        self.q0_hold = np.array([nom.get(j["name"], 0.0) for j in self.hold])
        self.lo = np.array([j["lower"] for j in self.ctrl])
        self.hi = np.array([j["upper"] for j in self.ctrl])
        self.effort = np.array([j["effort"] for j in self.ctrl])
        self.all_q0 = {j["name"]: nom.get(j["name"], 0.0) for j in joints}

        self.base = m.body(c["root_body"]).id
        self.floor = m.geom("floor").id
        foot_ids = [{m.body(b).id for b in c["foot_bodies"][s]} for s in ("left", "right")]
        self.foot_of_geom = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            for k, ids in enumerate(foot_ids):
                if m.geom_bodyid[g] in ids:
                    self.foot_of_geom[g] = k
        self.nom_mass = m.body_mass[self.base]
        self.nom_fric = m.geom_friction[:, 0].copy()

        n = len(self.ctrl)
        self.obs_dim = 9 + 3 * n + 1 + 2 + 2
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (n,), np.float32)
        self._renderer = None

    # ---------------------------------------------------------------------------------
    def _contacts(self):
        feet, bad = [False, False], False
        d = self.d
        for i in range(d.ncon):
            g1, g2 = d.contact.geom1[i], d.contact.geom2[i]
            if self.floor not in (g1, g2):
                continue
            other = g2 if g1 == self.floor else g1
            k = self.foot_of_geom[other]
            if k >= 0:
                feet[k] = True
            else:
                bad = True
        return feet, bad

    def _obs(self):
        d = self.d
        R = d.xmat[self.base].reshape(3, 3)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        w = d.qvel[3:6]                             # free joint: angular velocity, base frame
        v = R.T @ d.qvel[0:3]                       # linear velocity, world -> base frame
        q = d.qpos[self.q_ctrl] - self.q0
        dq = d.qvel[self.v_ctrl] * 0.1
        ph = 2 * math.pi * self.phase
        return np.concatenate([grav, w, v, q, dq, self.a_prev, [self.v_cmd],
                               [math.sin(ph), math.cos(ph)], np.array(self.feet, float)]).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r, m, d = self.rng, self.m, self.d
        mujoco.mj_resetData(m, d)
        if self.v_fixed is not None:
            self.v_cmd = float(self.v_fixed)
        else:
            self.v_cmd = 0.0 if r.random() < 0.2 else float(r.uniform(0.0, self.v_max))
        for n, q in self.all_q0.items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
        d.qpos[0:3] = [0.0, 0.0, self.h0 + 0.005]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        if self.randomize:
            d.qpos[self.q_ctrl] += r.uniform(-0.03, 0.03, len(self.q_ctrl))
            m.geom_friction[:, 0] = self.nom_fric * r.uniform(0.6, 1.2)
            m.body_mass[self.base] = self.nom_mass * r.uniform(0.9, 1.1)
        d.ctrl[self.a_ctrl] = self.q0
        if len(self.a_hold):
            d.ctrl[self.a_hold] = self.q0_hold
        mujoco.mj_forward(m, d)
        self.phase = float(r.uniform()) if self.randomize else 0.0
        self.a_prev = np.zeros(len(self.ctrl))
        self.t = 0
        self.feet, _ = self._contacts()
        return self._obs(), {}

    def step(self, action):
        m, d = self.m, self.d
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d.ctrl[self.a_ctrl] = np.clip(self.q0 + a * self.scale, self.lo, self.hi)
        for _ in range(self.decim):
            mujoco.mj_step(m, d)
        self.t += 1
        self.phase = (self.phase + self.dt / self.period) % 1.0
        self.feet, bad_contact = self._contacts()

        R = d.xmat[self.base].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        vx = math.cos(yaw) * d.qvel[0] + math.sin(yaw) * d.qvel[1]
        vy = -math.sin(yaw) * d.qvel[0] + math.cos(yaw) * d.qvel[1]
        up = R[2, 2]                                # cos(tilt)
        h = d.qpos[2]
        tau = d.actuator_force[self.a_ctrl] / self.effort
        # gait clock: left foot should be down in the first half of the stride, right in
        # the second; both down near the switch (double support) and when standing still
        s = math.sin(2 * math.pi * self.phase)
        want = (True, True) if (self.v_cmd < 0.05 or abs(s) < 0.15) else (s > 0, s < 0)
        qn = (d.qpos[self.q_ctrl] - self.lo) / np.maximum(self.hi - self.lo, 1e-6)
        rew = (W["vel"] * math.exp(-((vx - self.v_cmd) ** 2) / 0.05)
               + W["upright"] * math.exp(-(1.0 - up) / 0.02)
               + W["height"] * math.exp(-((h - 0.95 * self.h0) / (0.05 * self.h0)) ** 2)
               + W["gait"] * 0.5 * sum(float(f == w) for f, w in zip(self.feet, want))
               + W["alive"]
               - W["lat"] * vy * vy - W["yaw"] * d.qvel[5] ** 2
               - W["torque"] * float(np.mean(tau * tau))
               - W["rate"] * float(np.mean((a - self.a_prev) ** 2))
               - W["limit"] * float(np.mean((qn < 0.02) | (qn > 0.98))))
        fell = bool(up < math.cos(math.radians(45)) or h < 0.55 * self.h0 or bad_contact
                    or not np.isfinite(d.qpos).all())
        if fell:
            rew -= W["fall"]
        self.a_prev = a
        trunc = self.t >= self.ep_steps
        info = dict(vx=vx, tilt_deg=math.degrees(math.acos(max(-1.0, min(1.0, up)))), height=h,
                    v_cmd=self.v_cmd, fell=fell)
        if fell:
            info["end"] = "fell"
        elif trunc:
            info["end"] = "time"
        return self._obs(), float(rew), fell, trunc, info

    def render(self, width=640, height=480):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height, width)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._cam.trackbodyid = self.base
            self._cam.distance = 3.0 * max(self.h0, 0.3)
            self._cam.elevation = -15
            self._cam.azimuth = 120
        self._renderer.update_scene(self.d, self._cam)
        return self._renderer.render()
