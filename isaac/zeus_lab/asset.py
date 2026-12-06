"""Builds the Isaac Lab robot from robot_settings.py. Robot-independent: edit robot_settings.py.

The URDF is copied to isaac/generated/robot_isaac.urdf with:
  * every mesh path made absolute (package://pkg/... is found by walking up from the URDF's
    folder to a folder named pkg), so the importer needs no ROS package path;
  * LOCKED_JOINTS turned into fixed joints;
  * JOINT_LIMITS written as revolute limits (optional);
  * the base frame turned by BASE_YAW about z and moved to BASE_ORIGIN (optional), so that +X is
    the robot's forward and the root sits in the pelvis (falls are detected from its height).
Fixed joints are then merged on import (this also folds a massless root link into its child).
"""
from __future__ import annotations

import math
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
JOINT_LIMITS = dict(getattr(R, "JOINT_LIMITS", {}))
BASE_YAW = float(getattr(R, "BASE_YAW", 0.0))
BASE_ORIGIN = tuple(float(v) for v in getattr(R, "BASE_ORIGIN", (0.0, 0.0, 0.0)))   # in the URDF's base frame
SPRINGS = getattr(R, "SPRINGS", None)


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


def _rpy_to_m(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _m_to_rpy(m):
    p = math.asin(max(-1.0, min(1.0, -m[2][0])))
    if abs(m[2][0]) < 0.999999:
        return math.atan2(m[2][1], m[2][2]), p, math.atan2(m[1][0], m[0][0])
    return 0.0, p, math.atan2(-m[0][1], m[1][1])


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _turn_origin(el, rz, off=(0.0, 0.0, 0.0)):
    """Express an <origin> given in the old base frame in the new one (moved to off, turned by rz)."""
    o = el.find("origin")
    if o is None:
        o = ET.SubElement(el, "origin")
    x, y, z = (float(v) - c for v, c in zip(o.get("xyz", "0 0 0").split(), off))
    r = _rpy_to_m(*(float(v) for v in o.get("rpy", "0 0 0").split()))
    rt = [list(row) for row in zip(*rz)]                     # new <- old
    o.set("xyz", " ".join(f"{sum(rt[i][k] * v for k, v in enumerate((x, y, z))):.9g}" for i in range(3)))
    if el.tag == "inertial":
        # keep the inertial frame's rpy, turn the inertia tensor instead
        i = el.find("inertia")
        if i is not None and not any(float(v) for v in o.get("rpy", "0 0 0").split()):
            k = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
            a = {n: float(i.get(n, "0")) for n in k}
            t = [[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]]
            t = _mul(_mul(rt, t), rz)
            for n, (r_, c_) in zip(k, ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
                i.set(n, f"{t[r_][c_]:.9g}")
            return
    o.set("rpy", " ".join(f"{a:.9g}" for a in _m_to_rpy(_mul(rt, r))))


def _turn_base(root, base: str, yaw: float, off=(0.0, 0.0, 0.0)):
    """Turn the base link's frame by yaw about z; child links and joint angles stay as they are."""
    rz = _rpy_to_m(0.0, 0.0, yaw)
    link = next((l for l in root.findall("link") if l.get("name") == base), None)
    if link is None:
        raise ValueError(f"[robot] BASE_BODY {base!r} is not a link")
    for tag in ("visual", "collision", "inertial"):
        for el in link.findall(tag):
            _turn_origin(el, rz, off)
    for j in root.findall("joint"):
        if j.find("parent").get("link") == base:
            _turn_origin(j, rz, off)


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
    for pat, (lo, hi) in JOINT_LIMITS.items():
        hit = [n for n in names if re.fullmatch(pat, n)]
        if not hit:
            raise ValueError(f"[robot] JOINT_LIMITS: no joint matches {pat!r} in {src}")
        for n in hit:
            j = names[n]
            j.set("type", "revolute")
            lim = j.find("limit")
            if lim is None:
                lim = ET.SubElement(j, "limit", effort="1000", velocity="100")
            lim.set("lower", f"{lo:.6g}")
            lim.set("upper", f"{hi:.6g}")
    if BASE_YAW or any(BASE_ORIGIN):
        _turn_base(root, R.BASE_BODY, BASE_YAW, BASE_ORIGIN)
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
    if SPRINGS:
        # passive spring: target 0, stiffness k (the env redraws k and damping every episode)
        k = SPRINGS["stiffness"]
        c = SPRINGS["damping"]
        out["springs"] = ImplicitActuatorCfg(
            joint_names_expr=list(SPRINGS["joints"]), stiffness=0.5 * (k[0] + k[1]),
            damping=0.5 * (c[0] + c[1]), effort_limit_sim=10000.0, velocity_limit_sim=100.0,
            armature=0.0, friction=0.0)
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
