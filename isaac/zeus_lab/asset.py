"""Builds the Isaac Lab robot from robot_settings.py. Robot-independent: edit robot_settings.py.

The URDF is copied to isaac/generated/robot_isaac.urdf with:
  * every mesh path made absolute (package://pkg/... is found by walking up from the URDF's
    folder to a folder named pkg), so the importer needs no ROS package path;
  * LOCKED_JOINTS turned into fixed joints.
Fixed joints are then merged on import (this also folds a massless root link into its child).
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg

from . import robot_settings as R

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GEN_DIR = os.path.join(REPO, "isaac", "generated")
GEN_URDF = os.path.join(GEN_DIR, "robot_isaac.urdf")

JOINT_NAMES = list(R.JOINT_NAMES)


def _src_urdf() -> str:
    p = R.URDF if os.path.isabs(R.URDF) else os.path.join(REPO, R.URDF)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"[robot] URDF not found: {p} (set URDF in isaac/zeus_lab/robot_settings.py)")
    return p


def _resolve_mesh(fn: str, urdf_dir: str) -> str:
    fn = fn.replace("file://", "")
    cands = []
    m = re.match(r"package://([^/]+)/(.*)", fn)
    if m:
        pkg, rest = m.groups()
        d = urdf_dir
        for _ in range(6):
            cands += [os.path.join(d, pkg, rest), os.path.join(d, rest)]
            if os.path.basename(d) == pkg:
                cands.append(os.path.join(d, rest))
            d = os.path.dirname(d)
    else:
        cands.append(fn if os.path.isabs(fn) else os.path.join(urdf_dir, fn))
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"[robot] mesh not found: {fn} (looked in {cands[:3]} ...)")


def make_urdf() -> tuple[str, list[str]]:
    src = _src_urdf()
    tree = ET.parse(src)
    root = tree.getroot()
    for mesh in root.iter("mesh"):
        mesh.set("filename", _resolve_mesh(mesh.get("filename", ""), os.path.dirname(src)))
    names = {j.get("name"): j for j in root.findall("joint")}
    for n in list(R.LOCKED_JOINTS):
        if n not in names:
            raise ValueError(f"[robot] LOCKED_JOINTS: no joint {n!r} in {src}")
        j = names[n]
        j.set("type", "fixed")
        for tag in ("axis", "limit", "dynamics", "safety_controller", "mimic"):
            for e in j.findall(tag):
                j.remove(e)
    for n in JOINT_NAMES:
        if n not in names or names[n].get("type") not in ("revolute", "continuous", "prismatic"):
            raise ValueError(f"[robot] JOINT_NAMES: {n!r} is not a movable joint in {src}")
    for n in R.NOMINAL_POSE:
        if n not in names:
            raise ValueError(f"[robot] NOMINAL_POSE: no joint {n!r} in {src}")
    os.makedirs(GEN_DIR, exist_ok=True)
    tmp = GEN_URDF + ".tmp"
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, GEN_URDF)
    movable = [j.get("name") for j in root.findall("joint") if j.get("type") in ("revolute", "continuous", "prismatic")]
    return GEN_URDF, movable


def _actuators() -> dict:
    out = {}
    for name, a in R.ACTUATORS.items():
        out[name] = ImplicitActuatorCfg(
            joint_names_expr=list(a["joints"]), stiffness=float(a["kp"]), damping=float(a["kd"]),
            effort_limit_sim=float(a["effort"]), velocity_limit_sim=float(a.get("velocity", 20.0)),
            armature=float(a.get("armature", 0.01)), friction=float(a.get("friction", 0.05)))
    return out


_URDF, _MOVABLE = make_urdf()

ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=_URDF,
        fix_base=False,
        merge_fixed_joints=True,
        force_usd_conversion=True,
        activate_contact_sensors=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False, linear_damping=0.0,
            angular_damping=0.0, max_linear_velocity=1000.0, max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0),
        # CAD meshes of neighbouring links often overlap (Zeus: the ankles, ~2 cm): no self-collision
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8,
            solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, R.STAND_HEIGHT + 0.03),          # spawn 3 cm up, it settles
        # one exact key per joint (Isaac Lab rejects a joint matched by two keys)
        joint_pos={re.escape(n): float(R.NOMINAL_POSE.get(n, 0.0)) for n in _MOVABLE},
        joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.95,
    actuators=_actuators(),
)
