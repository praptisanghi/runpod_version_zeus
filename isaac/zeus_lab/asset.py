"""Zeus robot for Isaac Lab, spawned straight from the URDF in examples/zeus_description.

The URDF is copied once to isaac/generated/zeus_isaac.urdf with two changes:
  * package://zeus_description/... mesh paths become absolute paths (the importer does not
    need a ROS package path then);
  * the four series springs (hip/knee *_spring joints, +-1 deg of travel, 3438 Nm/rad) become
    fixed joints, as the generic MuJoCo trainer does (walker/robot.py locks them too).
    Set LOCK_SPRINGS = False to keep them as stiff spring joints instead.

Drive values come from the tuned MuJoCo model (model/zeus_fast.xml / env/zeus_pure_env.py),
not from the URDF, whose <limit effort="25"> is a placeholder on every joint.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
PKG_DIR = os.path.join(REPO, "examples", "zeus_description")
SRC_URDF = os.path.join(PKG_DIR, "urdf", "zeus.urdf")
GEN_DIR = os.path.join(REPO, "isaac", "generated")
GEN_URDF = os.path.join(GEN_DIR, "zeus_isaac.urdf")

LOCK_SPRINGS = True
SPRING_JOINTS = ["left_hip_pitch_spring", "left_knee_pitch_spring",
                 "right_hip_pitch_spring", "right_knee_pitch_spring"]

# policy order (same as env/zeus_pure_env.py)
JOINT_NAMES = [
    "left_hip_pitch", "left_hip_roll", "left_knee_pitch", "left_ankle_pitch",
    "right_hip_pitch", "right_hip_roll", "right_knee_pitch", "right_ankle_pitch",
]

# base_link height standing on the zero pose: 0.713 m from this URDF's collision meshes
# (walker/robot.py measures it); spawn 2-3 cm higher and let it settle
SPAWN_HEIGHT = 0.74


def make_urdf() -> str:
    """Write isaac/generated/zeus_isaac.urdf (absolute mesh paths, springs locked)."""
    tree = ET.parse(SRC_URDF)
    root = tree.getroot()
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename", "")
        if fn.startswith("package://zeus_description/"):
            fn = os.path.join(PKG_DIR, fn[len("package://zeus_description/"):])
        elif not os.path.isabs(fn):
            fn = os.path.normpath(os.path.join(os.path.dirname(SRC_URDF), fn))
        if not os.path.isfile(fn):
            raise FileNotFoundError(f"[zeus] mesh not found: {fn}")
        mesh.set("filename", fn)
    if LOCK_SPRINGS:
        for j in root.findall("joint"):
            if j.get("name") in SPRING_JOINTS:
                j.set("type", "fixed")
                for tag in ("axis", "limit", "dynamics", "safety_controller"):
                    for e in j.findall(tag):
                        j.remove(e)
    os.makedirs(GEN_DIR, exist_ok=True)
    tmp = GEN_URDF + ".tmp"
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, GEN_URDF)
    return GEN_URDF


def _spring_actuators() -> dict:
    if LOCK_SPRINGS:
        return {}
    return {"springs": ImplicitActuatorCfg(
        joint_names_expr=[".*_spring"], stiffness=3437.747, damping=2.0,
        effort_limit_sim=1000.0, velocity_limit_sim=20.0, armature=0.0002)}


ZEUS_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=make_urdf(),
        fix_base=False,
        merge_fixed_joints=True,          # also folds the massless base_link into the torso
        force_usd_conversion=True,
        activate_contact_sensors=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, retain_accelerations=False, linear_damping=0.0,
            angular_damping=0.0, max_linear_velocity=1000.0, max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0),
        # the two ankle meshes overlap by ~2 cm at rest (see README section 6): no self-collision
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8,
            solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, SPAWN_HEIGHT), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        # Kp/Kd from env/zeus_pure_env.py; Kd includes the MJCF joint damping (0.5 / 0.2);
        # effort limits and rotor armature from model/zeus_fast.xml
        "hip_knee_pitch": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch", ".*_knee_pitch"],
            stiffness=60.0, damping=2.5, effort_limit_sim=188.0, velocity_limit_sim=20.0,
            armature=1.1045, friction=0.05),
        "hip_roll": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll"],
            stiffness=60.0, damping=2.5, effort_limit_sim=43.68, velocity_limit_sim=20.0,
            armature=0.1508, friction=0.05),
        "ankle_pitch": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch"],
            stiffness=30.0, damping=1.2, effort_limit_sim=25.2, velocity_limit_sim=20.0,
            armature=0.05019, friction=0.05),
        **_spring_actuators(),
    },
)
