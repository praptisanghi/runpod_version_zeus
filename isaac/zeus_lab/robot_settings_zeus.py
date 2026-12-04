"""ROBOT SETTINGS for the Isaac Lab task -- the only file to change for another robot.

Regenerate it for a new URDF (see QUICKSTART.md, "Use your own robot"):
    python run.py --robot path/to/robot.urdf                    # MuJoCo import -> robots/<name>/robot.json
    python isaac/make_robot_settings.py robots/<name>/robot.json  # rewrites this file

These values are Zeus, hand-tuned: drives from model/zeus_fast.xml (the URDF's effort="25"
on every joint is a placeholder). Units: m, rad, N*m, N*m/rad.
"""

# URDF to load: relative to the repository root, or absolute. Meshes may be package://,
# relative or absolute paths.
URDF = "examples/zeus_description/urdf/zeus.urdf"

# joints the policy drives, in policy (action) order
JOINT_NAMES = [
    "left_hip_pitch", "left_hip_roll", "left_knee_pitch", "left_ankle_pitch",
    "right_hip_pitch", "right_hip_roll", "right_knee_pitch", "right_ankle_pitch",
]

# joints welded solid before import (passive springs etc.); Zeus: four series springs, +-1 deg
LOCKED_JOINTS = [
    "left_hip_pitch_spring", "left_knee_pitch_spring",
    "right_hip_pitch_spring", "right_knee_pitch_spring",
]

# standing pose (rad); joints not listed are 0. Actions are offsets from this pose.
NOMINAL_POSE = {}

# exact link names
BASE_BODY = "base_link"                 # root link (pelvis/torso)
FEET = ["left_foot", "right_foot"]      # [left, right]

STAND_HEIGHT = 0.664    # base height when standing on NOMINAL_POSE (Isaac check_robot.py: 0.664 m)
FALL_HEIGHT = 0.45      # base below this = fallen
ACTION_SCALE = 0.5      # rad of joint target per unit action

# PD drives. "joints": exact names or regexes. Every joint in JOINT_NAMES must be in one group;
# joints that are in a group but not in JOINT_NAMES are held at NOMINAL_POSE.
ACTUATORS = {
    "hip_knee_pitch": {"joints": [".*_hip_pitch", ".*_knee_pitch"],
                       "kp": 60.0, "kd": 2.5, "effort": 188.0, "armature": 1.1045},
    "hip_roll": {"joints": [".*_hip_roll"],
                 "kp": 60.0, "kd": 2.5, "effort": 43.68, "armature": 0.1508},
    "ankle_pitch": {"joints": [".*_ankle_pitch"],
                    "kp": 30.0, "kd": 1.2, "effort": 25.2, "armature": 0.05019},
}
