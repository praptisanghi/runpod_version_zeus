"""hw_params.py: inert until measured, and then it lands where it says."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "source")
DEPLOY = os.environ.get("ZEUS_DEPLOY", os.path.join(HERE, "..", "..", "..", "..", "zeus_8dof_deploy"))
os.environ.setdefault("ZEUS_MESHDIR", os.path.join(DEPLOY, "zeus_description", "meshes"))
os.environ.setdefault("QUIET_LIMITS", "1")
sys.path.insert(0, SRC)

import hw_params            # noqa: E402
import zeus_env_hw as hw    # noqa: E402
import zeus_model as zm     # noqa: E402

LIB = os.path.join(SRC, "gait_library.npz")


def test_the_template_changes_nothing(monkeypatch):
    # Shipping the template must train exactly what was trained without it.
    monkeypatch.setenv("ZEUS_HW_PARAMS", os.path.join(SRC, "hw_params.template.json"))
    ref = hw.ZeusHWEnv(LIB, dr=True, seed=1)
    e = hw_params.env_class()(LIB, dr=True, seed=1)
    assert not e.hwp.active
    for f in ("dof_frictionloss", "jnt_stiffness", "actuator_ctrlrange", "actuator_gear", "jnt_actfrcrange"):
        assert np.array_equal(getattr(e.m, f), getattr(ref.m, f)), f


def test_no_file_is_the_plain_env(monkeypatch):
    monkeypatch.delenv("ZEUS_HW_PARAMS", raising=False)
    assert hw_params.env_class() is hw.ZeusHWEnv


def test_measured_values_land_in_the_model(tmp_path, monkeypatch):
    p = json.load(open(os.path.join(SRC, "hw_params.template.json")))
    p["friction_nm"]["hip_pitch"] = 12.0
    p["friction_dr"] = [0.8, 1.2]
    p["spring_k_nm_per_rad"] = 3000.0
    f = tmp_path / "hw.json"
    f.write_text(json.dumps(p))
    monkeypatch.setenv("ZEUS_HW_PARAMS", str(f))
    e = hw_params.env_class()(LIB, dr=True, seed=2)
    i = zm.JOINT_NAMES.index("left_hip_pitch")
    assert e.m.dof_frictionloss[e.va[i]] == pytest.approx(12.0)
    assert e.m.jnt_stiffness[e.m.joint("left_hip_pitch_spring").id] == 3000.0
    vals = set()
    for s in range(5):
        e.reset(seed=s)
        fr = e.m.dof_frictionloss[e.va[i]]
        assert 9.6 - 1e-9 <= fr <= 14.4 + 1e-9
        vals.add(round(float(fr), 6))
    assert len(vals) > 1


def test_a_torque_limit_above_the_drive_peak_is_refused(tmp_path, monkeypatch):
    p = json.load(open(os.path.join(SRC, "hw_params.template.json")))
    p["torque_limit_nm"]["knee_pitch"] = 500.0
    f = tmp_path / "hw.json"
    f.write_text(json.dumps(p))
    monkeypatch.setenv("ZEUS_HW_PARAMS", str(f))
    with pytest.raises(ValueError):
        hw_params.env_class()(LIB, dr=True, seed=3)
