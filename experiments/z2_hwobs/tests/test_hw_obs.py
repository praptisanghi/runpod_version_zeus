"""
Observation tests for zeus_env_hw.ZeusHWEnv. Each test says what a failure would
mean on the robot.

    cd experiments/z2_hwobs && ZEUS_MESHDIR=<deploy>/zeus_description/meshes \
        python -m pytest tests -q

ZEUS_DEPLOY (default ../../../zeus_8dof_deploy from here) is needed only by the
adapter test, which compares training's frame with the deployed obs_adapter's.
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "source")
DEPLOY = os.environ.get("ZEUS_DEPLOY", os.path.join(HERE, "..", "..", "..", "..", "zeus_8dof_deploy"))
os.environ.setdefault("ZEUS_MESHDIR", os.path.join(DEPLOY, "zeus_description", "meshes"))
os.environ.setdefault("QUIET_LIMITS", "1")
sys.path.insert(0, SRC)
os.chdir(SRC)

import zeus_env as ze           # noqa: E402
import zeus_env_hw as hw        # noqa: E402

LIB = "gait_library.npz"
NJ = ze.NJ
I_PZ, I_QUAT, I_GYRO, I_VEL = 0, slice(1, 5), slice(5, 8), slice(8, 11)
I_CONTACT = 11 + 3 * NJ + ze.NS          # 39: contact L, R
I_FOOT = I_CONTACT + 2                   # 41: foot_z R, L
UNCHANGED = np.r_[0, 11:I_CONTACT, I_FOOT + 2:ze.OBS1]   # fields items 1-3 must not touch


def last_frame(obs):
    return obs[-ze.OBS1:]


def rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_the_network_interface_is_unchanged():
    # A different size or order and the deployed node feeds the wrong numbers to
    # the wrong inputs, with no error.
    e = hw.ZeusHWEnv(LIB, dr=True, seed=1)
    obs, _ = e.reset(seed=1)
    assert ze.OBS1 == 53 and ze.HIST == 3 and obs.shape == (159,)
    assert e.observation_space.shape == (159,) and e.action_space.shape == (NJ,) == (8,)
    assert (I_CONTACT, I_FOOT) == (39, 41)


def test_same_physics_reward_and_randomisation_as_the_baseline():
    # The reward and dynamics are the baseline's. If they differed, "retrained on
    # the robot's sensors" would also be "retrained on a different task".
    base, new = ze.ZeusWalkEnv(LIB, dr=True, seed=5), hw.ZeusHWEnv(LIB, dr=True, seed=5)
    ob, _ = base.reset(seed=5, options={"phase": 0.3})
    on, _ = new.reset(seed=5, options={"phase": 0.3})
    acts = np.random.default_rng(0).uniform(-0.3, 0.3, (150, NJ))
    for a in acts:
        assert np.array_equal(last_frame(ob)[UNCHANGED], last_frame(on)[UNCHANGED])
        ob, rb, tb, trb, _ = base.step(a)
        on, rn, tn, trn, _ = new.step(a)
        assert rb == rn and tb == tn and trb == trn
        assert np.array_equal(base.d.qpos, new.d.qpos)
        if tb or trb:
            break


def test_without_mount_error_only_contact_and_foot_z_change():
    base, new = ze.ZeusWalkEnv(LIB, dr=False, seed=2), hw.ZeusHWEnv(LIB, dr=False, seed=2)
    ob, _ = base.reset(seed=2, options={"phase": 0.6})
    on, _ = new.reset(seed=2, options={"phase": 0.6})
    for _ in range(40):
        fb, fn = last_frame(ob), last_frame(on)
        same = np.r_[0:I_CONTACT, I_FOOT + 2:ze.OBS1]
        np.testing.assert_allclose(fn[same], fb[same], atol=1e-6)
        foot = fb[I_FOOT:I_FOOT + 2]
        np.testing.assert_allclose(fn[I_FOOT:I_FOOT + 2], foot - foot.min(), atol=1e-7)
        ob, *_ = base.step(np.zeros(NJ))
        on, *_ = new.step(np.zeros(NJ))


def test_lower_foot_reads_zero_and_contact_is_the_switch_or_8_mm():
    # The robot can only say how high a foot is above the other one. A lower foot
    # reading anything but 0 is a floor the robot does not have.
    e = hw.ZeusHWEnv(LIB, dr=True, seed=9)
    seen_open = seen_closed_by_rule = 0
    for ep in range(3):
        obs, _ = e.reset(seed=9 + ep)
        gl, gr = e.gap
        assert 0.0005 <= gl <= 0.003 and 0.0005 <= gr <= 0.003
        for t in range(120):
            f = last_frame(obs)
            fr, fl = f[I_FOOT], f[I_FOOT + 1]
            assert min(fr, fl) == 0.0 and max(fr, fl) >= 0.0
            zl, zr = e.d.site_xpos[e.site_l][2], e.d.site_xpos[e.site_r][2]
            want_l = float(zl < gl or fl < hw.CONTACT_HEIGHT_M)
            want_r = float(zr < gr or fr < hw.CONTACT_HEIGHT_M)
            assert (f[I_CONTACT], f[I_CONTACT + 1]) == (want_l, want_r)
            lower = I_CONTACT + (0 if fl == 0.0 else 1)
            assert f[lower] == 1.0                       # the lower foot is always down
            seen_open += int(f[I_CONTACT] == 0 or f[I_CONTACT + 1] == 0)
            seen_closed_by_rule += int((zl >= gl and fl < hw.CONTACT_HEIGHT_M)
                                       or (zr >= gr and fr < hw.CONTACT_HEIGHT_M))
            obs, _, term, trunc, _ = e.step(np.zeros(NJ))
            if term or trunc:
                break
    assert seen_open > 0 and seen_closed_by_rule > 0    # both branches exercised


def test_switch_opens_when_the_sole_centre_lifts():
    # Rocked onto a heel, toe or edge the centre lifts and the switch opens even
    # though part of the sole still touches: training's old flag said "down".
    e = hw.ZeusHWEnv(LIB, dr=True, seed=4)
    edge = touching = 0
    for ep in range(4):
        e.reset(seed=40 + ep)
        for _ in range(100):
            any_l, any_r, _ = e._contacts()
            zl, zr = e.d.site_xpos[e.site_l][2], e.d.site_xpos[e.site_r][2]
            for t, z, gap in ((any_l, zl, e.gap[0]), (any_r, zr, e.gap[1])):
                touching += int(t)
                edge += int(t and z >= gap)          # sole touches, centre switch open
            _, _, term, trunc, _ = e.step(np.zeros(NJ))
            if term or trunc:
                break
    assert touching > 0 and edge > 0


def test_mount_error_is_bounded_and_fixed_for_the_episode():
    e = hw.ZeusHWEnv(LIB, dr=True, seed=0)
    draws = []
    for s in range(200):
        e.reset(seed=s)
        draws.append(e.mount)
    d = np.degrees(np.array(draws))
    assert np.abs(d).max() <= 2.0 and d.std(axis=0).min() > 0.9      # uniform +-2: std 1.15
    e.reset(seed=3)
    m0 = e.mount
    for _ in range(30):
        e.step(np.zeros(NJ))
        assert e.mount == m0
    e.reset(seed=4)
    assert e.mount != m0


def test_quat_gyro_and_velocity_turn_together():
    # One turned chip, not three independent errors: the world angular velocity
    # and the body velocity the frame implies must come out the same as the truth's.
    roll, pitch = math.radians(2.0), math.radians(-1.5)
    e = hw.ZeusHWEnv(LIB, dr=False, seed=6)
    obs, _ = e.reset(seed=6, options={"phase": 0.4, "mount_rad": (roll, pitch)})
    for _ in range(25):
        obs, *_ = e.step(np.zeros(NJ))
    f = last_frame(obs)
    sd = e.d.sensordata
    R = e.d.site_xmat[e.imu_site].reshape(3, 3)
    Rp = rotmat(f[I_QUAT])
    np.testing.assert_allclose(Rp, R @ hw.mount_rotation(roll, pitch), atol=1e-6)
    np.testing.assert_allclose(Rp @ f[I_GYRO], R @ sd[e.s_gyro:e.s_gyro + 3], atol=1e-6)
    q = f[I_QUAT]
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    lat, fwd, up = f[I_VEL]
    v_world = np.array([math.cos(yaw) * fwd - math.sin(yaw) * lat,
                        math.sin(yaw) * fwd + math.cos(yaw) * lat, up])
    np.testing.assert_allclose(Rp.T @ v_world, R.T @ e.d.qvel[0:3], atol=1e-6)
    tilt = lambda M: math.degrees(math.acos(max(-1.0, min(1.0, M[2, 2]))))
    assert abs(tilt(Rp) - tilt(R)) <= 2.6                  # at most the mount's own tilt


def test_training_frame_matches_the_deployed_adapter():
    # The policy will be fed by obs_adapter on the robot. Fed the same state, it
    # must build the same contact and foot_z training did - with FLOOR_OFFSET_M 0.
    pytest.importorskip("zeus_control_interface", reason="needs zeus_8dof_deploy")
    from zeus_control_interface import obs_adapter
    from zeus_control_interface.policy_runtime import Policy
    obs_adapter.FLOOR_OFFSET_M = 0.0
    pol = Policy(os.path.join(DEPLOY, "zeus_control_interface", "policy", "z1_softland_tol05"))
    e = hw.ZeusHWEnv(LIB, dr=False, seed=8)
    obs, _ = e.reset(seed=8, options={"phase": 0.2, "switch_gap_m": (0.002, 0.0015)})
    ad = obs_adapter.ObsAdapter(pol)
    for _ in range(60):
        d, sd = e.d, e.d.sensordata
        zl, zr = d.site_xpos[e.site_l][2], d.site_xpos[e.site_r][2]
        q, dq = e._joint_out()
        st = SimpleNamespace(
            pelvis_z=d.site_xpos[e.imu_site][2], quat=sd[e.s_quat:e.s_quat + 4].copy(),
            gyro=sd[e.s_gyro:e.s_gyro + 3].copy(), vel_hdg=[0.0, 0.0, 0.0],
            foot_z=[zr, zl], joint_pos=q, joint_vel=dq, spring_angle=d.qpos[e.sqa].copy(),
            ref_angle=e._ref(e.phase, "q_joints"), phase=e.phase % 1.0,
            contact=[float(zl < e.gap[0]), float(zr < e.gap[1])])
        got = ad.frame(st)
        f = last_frame(obs)
        np.testing.assert_array_equal(got[I_CONTACT:I_CONTACT + 2], f[I_CONTACT:I_CONTACT + 2])
        np.testing.assert_allclose(got[I_FOOT:I_FOOT + 2], f[I_FOOT:I_FOOT + 2], atol=1e-6)
        obs, _, term, trunc, _ = e.step(np.zeros(NJ))
        if term or trunc:
            break


if os.path.isdir(os.path.join(DEPLOY, "zeus_control_interface")):
    sys.path[:0] = [os.path.join(DEPLOY, "zeus_control_interface"), os.path.join(DEPLOY, "zeus_link")]
