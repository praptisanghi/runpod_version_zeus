"""
zeus_env_hw.py - z1_softland_tol05's training env with the observation the ROBOT
can actually produce (Zeus_policy_retraining.pdf, 2026-12-03, items 1-3).

zeus_env.py is the baseline's own file, byte for byte. This subclass overrides
ONLY the observation: physics, actions, PD, reward, termination and domain
randomisation are inherited unchanged, and draw from the same random stream in
the same order (the three new draws come from a separate generator), so a
rollout with the same actions gives the same rewards bit for bit
(tests/test_hw_obs.py checks it).

Frame layout, sizes and order are unchanged: 53 values x 3 frames = 159.

    pelvis_z 1 | quat 4 | gyro 3 | vel_hdg 3 | joint_pos 8 | joint_vel 8 |
    spring_angle 4 | ref_angle 8 | contact (L, R) 2 | foot_z (R, L) 2 | phase 1 |
    prev_action 8 | vcmd 1

What changed, and the exact definitions shipped with the policy:

1. contact[i] = switch_i OR (foot_z[i] < CONTACT_HEIGHT_M)
       switch_i  the centre switch: closed while the sole-centre site (the
                 middle of the bottom face of the 210 x 104 mm sole box) is
                 less than gap_i above the floor. gap_i ~ U(0.5, 3) mm, per
                 foot, drawn once per episode (the opening angle is not
                 measured; 0.5-3 mm is about 0.3-1.6 deg of tilt along the foot).
       foot_z[i] the foot's height above the lower foot (2.), so the lower foot
                 always reads 1 - the same 8 mm rule obs_adapter applies.
   Training's old flag was "any part of the sole box touches the floor". The
   REWARD still uses that physical contact (r_c, p_clear): the reward is about
   where the feet are, not about what a switch reports.

2. foot_z[i] = z_i - min(z_R, z_L), z = sole-centre site height. The lower foot
   reads exactly 0; no floor offset. pelvis_z was already measured from the
   lower sole centre and is unchanged.

3. IMU mount error. Roll and pitch ~ U(-2, 2) deg, drawn once per episode and
   held. The chip frame is the IMU site turned by M = Ry(pitch) Rx(roll); the
   firmware believes it is not turned, so everything it reports carries M:
       quat  = q_imu (x) q_M                 orientation of the turned chip
       gyro  = M^T w                        rates in the chip's axes
       vel   = R M R^T v, heading from quat  the leg-kinematics velocity, put
                                             into the world by the believed
                                             orientation
   One rotation, applied to all three, before training's sensor noise.

With dr=False (evaluation, golden rollouts): no mount error, gap 1.75 mm.
"""
import math
import os

import numpy as np

import zeus_env as ze
from zeus_env import NJ, NS  # noqa: F401  (re-exported for callers)

CONTACT_HEIGHT_M = 0.008                 # obs_adapter.CONTACT_HEIGHT_M, same rule
SWITCH_GAP_RANGE_M = (0.0005, 0.003)     # centre switch opens this far off the floor
SWITCH_GAP_NOMINAL_M = 0.00175           # dr=False
IMU_MOUNT_DEG = 2.0                      # +- roll and pitch


# ---- meshes: zeus.xml carries the training machine's absolute meshdir. ZEUS_MESHDIR
# points it at this checkout's zeus_description/meshes without editing the XML (whose
# sha256 is in the manifest). Collision shapes are the same hulls either way.
_orig_load_model = ze._load_model


def _load_model(xml):
    meshdir = os.environ.get("ZEUS_MESHDIR")
    if not meshdir:
        return _orig_load_model(xml)
    spec = ze.mujoco.MjSpec.from_file(xml)
    spec.meshdir = meshdir
    for mesh in spec.meshes:                       # the XML's mesh paths are absolute too
        mesh.file = os.path.join(meshdir, os.path.basename(mesh.file))
    hulls = ze._hull_table(spec, xml)
    for mesh in spec.meshes:
        mesh.file = ""
        mesh.uservert = hulls[mesh.name].ravel()
    return spec.compile()


ze._load_model = _load_model


def mount_rotation(roll, pitch):
    """M = Ry(pitch) Rx(roll): the chip's frame in the frame the firmware believes it is in."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return ry @ rx


def quat_of(R):
    w = math.sqrt(max(1.0 + R[0, 0] + R[1, 1] + R[2, 2], 1e-12)) / 2.0
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
                     (R[1, 0] - R[0, 1]) / (4 * w)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class ZeusHWEnv(ze.ZeusWalkEnv):

    def __init__(self, library, vrange=(0.20, 0.50), dr=True, seed=None, **kw):
        super().__init__(library, vrange=vrange, dr=dr, seed=seed, **kw)
        self.imu_site = self.m.site("imu").id
        self.hw_rng = np.random.default_rng(None if seed is None else [int(seed), 0x5EED])
        self._set_hw(0.0, 0.0, SWITCH_GAP_NOMINAL_M, SWITCH_GAP_NOMINAL_M)

    def _set_hw(self, roll, pitch, gap_l, gap_r):
        self.mount = (float(roll), float(pitch))
        self.M = mount_rotation(roll, pitch)
        self.qM = quat_of(self.M)
        self.gap = (float(gap_l), float(gap_r))

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.hw_rng = np.random.default_rng([int(seed), 0x5EED])
        opts = options or {}
        if self.dr:
            r = self.hw_rng
            roll, pitch = np.radians(IMU_MOUNT_DEG) * r.uniform(-1.0, 1.0, 2)
            gl, gr = r.uniform(*SWITCH_GAP_RANGE_M, 2)
        else:
            roll = pitch = 0.0
            gl = gr = SWITCH_GAP_NOMINAL_M
        if "mount_rad" in opts:                       # tests and diagnostics
            roll, pitch = opts["mount_rad"]
        if "switch_gap_m" in opts:
            gl, gr = opts["switch_gap_m"]
        self._set_hw(roll, pitch, gl, gr)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, rew, term, trunc, info = super().step(action)
        if term:                                      # why it ended, for the training log
            qw, qx, qy, qz = self.d.qpos[3:7]
            tilt = ze._quat_tilt(qw, qx, qy, qz)
            info["end"] = ("unstable" if not np.isfinite(self.d.qpos).all()
                           or np.abs(self.d.qvel).max() > 100 else
                           "height" if self.d.qpos[2] < 0.40 else
                           "tilt" if tilt > ze.TILT_TERM else "other")
        elif trunc:
            info["end"] = "time"
        return obs, rew, term, trunc, info

    # The baseline's _obs1 with items 1-3; everything else line for line, including
    # the one batched noise draw, so the random stream is unchanged.
    def _obs1(self, q, dq, rs):
        d = self.d
        sd = d.sensordata
        M = self.M
        R = d.site_xmat[self.imu_site].reshape(3, 3)
        quat = quat_mul(sd[self.s_quat:self.s_quat + 4], self.qM)          # 3. chip frame
        gyro = M.T @ sd[self.s_gyro:self.s_gyro + 3]
        yaw = math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]),
                         1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
        cy, sy = math.cos(yaw), math.sin(yaw)
        vw = R @ (M @ (R.T @ d.qvel[0:3]))
        v_fwd = cy * vw[0] + sy * vw[1]
        v_lat = -sy * vw[0] + cy * vw[1]
        fz_r = d.site_xpos[self.site_r][2]
        fz_l = d.site_xpos[self.site_l][2]
        fmin = min(fz_r, fz_l)
        pz = d.qpos[2] - fmin
        spring = d.qpos[self.sqa]
        if self.dr:
            z = self.rng.normal(0, self._obs_sd)
            pz += z[0]
            gyro += z[1:4]
            v_fwd += z[4]; v_lat += z[5]
            q += z[6:6 + NJ]; dq += z[6 + NJ:6 + 2 * NJ]
            spring = spring + z[6 + 2 * NJ:6 + 2 * NJ + NS]
            quat = quat + z[6 + 2 * NJ + NS:]; quat /= math.sqrt(quat.dot(quat))
        rel_r, rel_l = fz_r - fmin, fz_l - fmin                              # 2.
        sw_l, sw_r = fz_l < self.gap[0], fz_r < self.gap[1]                  # 1.
        o = self._o1
        o[0] = pz
        o[1:5] = quat
        o[5:8] = gyro
        o[8] = v_lat; o[9] = v_fwd; o[10] = vw[2]
        k = 11
        o[k:k + NJ] = q; k += NJ
        o[k:k + NJ] = dq; k += NJ
        o[k:k + NS] = spring; k += NS
        o[k:k + NJ] = rs[:NJ]; k += NJ
        o[k] = float(sw_l or rel_l < CONTACT_HEIGHT_M)
        o[k + 1] = float(sw_r or rel_r < CONTACT_HEIGHT_M)
        o[k + 2] = rel_r; o[k + 3] = rel_l
        o[k + 4] = self.phase % 1.0
        k += 5
        o[k:k + NJ] = self.a_prev; k += NJ
        o[k] = self.vcmd
        return o
