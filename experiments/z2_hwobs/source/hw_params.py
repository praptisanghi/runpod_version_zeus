"""
hw_params.py - the plant parameters that wait on bench measurements
(Zeus_policy_retraining.pdf section 2). INERT until a measured file is given.

    ZEUS_HW_PARAMS=hw_params.json python train_hw.py ...

Every field in hw_params.template.json is null, and null means "keep the model's
value": with no file, or the template as shipped, nothing changes (the tests
check it). Fill a field only with a MEASURED number and say where it came from
in "source". What each one replaces:

  friction_nm[class]      joint frictionloss, output side. Model: 0.05 Nm on every
                          joint. Robot: hip pitch needs > 12 Nm to start moving
                          (first walk, 2026-11-23); 15.5 Nm estimated from it.
  friction_dr             [lo, hi] multiplier, drawn per episode per joint, so the
                          policy sees the measured value's spread, not one number.
  efficiency[class]       forward transmission efficiency, 0..1: the drive's torque
                          is scaled by it before the joint. Estimated from the walks:
                          ~0.3 left hip/knee, 0.5-0.6 right. Per joint if the bench
                          shows sides differ: use "left_hip_pitch" style keys.
  spring_k_nm_per_rad     SEA spring stiffness (plant). Model: 3437.75 (60 Nm/deg),
                          never measured; the hanging-weight test sets it. The
                          controller's pre-deflection (zeus_model.K_SPRING) follows
                          only if spring_k_predeflect is true - set it to match what
                          the FIRMWARE uses, not what the plant has.
  torque_limit_nm[class]  drive peak torque the PD output is clipped to (and the
                          MuJoCo actuator range). Model: 188 hip/knee pitch; drives
                          allow 178 today; gearbox rating 61. Must be <= what the
                          drives are configured to give, so the policy never learns
                          to rely on torque the robot will not produce.

Classes: hip_pitch, hip_roll, knee_pitch, ankle_pitch (or a full joint name).
"""
import json
import os

import numpy as np

import zeus_model as zm

CLASSES = ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch")


def load(path=None):
    path = path or os.environ.get("ZEUS_HW_PARAMS")
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def _per_joint(table, default):
    """{class or joint name: value or None} -> array in HW joint order (None keeps default)."""
    out = np.array(default, dtype=float).copy()
    for i, n in enumerate(zm.JOINT_NAMES):
        v = (table or {}).get(n, (table or {}).get(n.split("_", 1)[1]))
        if v is not None:
            out[i] = float(v)
    return out


class HWParams:
    """Applies a measured-parameter file to one env's model. apply() once after the
    model is built; episode(rng) at every reset for the randomised parts."""

    def __init__(self, env, params):
        self.env, self.p = env, params or {}
        m = env.m
        self.dof = env.va
        self.nom_friction = m.dof_frictionloss[self.dof].copy()
        self.friction = _per_joint(self.p.get("friction_nm"), self.nom_friction)
        self.eff = _per_joint(self.p.get("efficiency"), np.ones(len(zm.JOINT_NAMES)))

        def has(x):
            return x is not None and (not isinstance(x, dict) or any(v is not None for v in x.values()))
        self.active = any(has(self.p.get(k)) for k in
                          ("friction_nm", "friction_dr", "efficiency", "spring_k_nm_per_rad",
                           "torque_limit_nm"))

    def apply(self):
        if not self.active:
            return
        m, env = self.env.m, self.env
        k = self.p.get("spring_k_nm_per_rad")
        if k is not None:
            for n in zm.SPRING_JOINTS.values():
                m.jnt_stiffness[m.joint(n).id] = float(k)
            if self.p.get("spring_k_predeflect"):
                zm.K_SPRING = float(k)               # process-wide: every env here shares it
        lim = self.p.get("torque_limit_nm")
        if lim is not None and any(v is not None for v in lim.values()):
            peak = _per_joint(lim, zm.TAU_PEAK)
            if (peak > zm.TAU_PEAK + 1e-9).any():
                raise ValueError("torque_limit_nm above the model's drive peak: lower only")
            zm.TAU_PEAK[:] = peak                    # zeus_env.step clips to this
            for i, n in enumerate(zm.JOINT_NAMES):
                a = m.actuator(n).id
                m.actuator_ctrlrange[a] = (-peak[i], peak[i])
                m.jnt_actfrcrange[m.joint(n).id] = (-peak[i], peak[i])
        if (self.eff != 1.0).any():
            for i, n in enumerate(zm.JOINT_NAMES):  # motor gear scales the applied torque
                m.actuator_gear[m.actuator(n).id, 0] = self.eff[i]
        m.dof_frictionloss[self.dof] = self.friction

    def episode(self, rng):
        if not self.active:
            return
        dr = self.p.get("friction_dr")
        if dr is not None and self.env.dr:
            self.env.m.dof_frictionloss[self.dof] = self.friction * rng.uniform(dr[0], dr[1], len(self.dof))


def env_class():
    """ZeusHWEnv, or - when ZEUS_HW_PARAMS names a file - ZeusHWEnv with it applied."""
    import zeus_env_hw as hw
    params = load()
    if params is None:
        return hw.ZeusHWEnv

    class ZeusHWParamsEnv(hw.ZeusHWEnv):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.hwp = HWParams(self, params)
            self.hwp.apply()

        def reset(self, seed=None, options=None):
            if seed is not None:
                self.hw_rng = np.random.default_rng([int(seed), 0x5EED])
            self.hwp.episode(np.random.default_rng(self.hw_rng.integers(1 << 62)))
            return super().reset(seed=seed, options=options)

    return ZeusHWParamsEnv
