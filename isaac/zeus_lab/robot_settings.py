"""ROBOT SETTINGS: Lower_4Dec (8 motors + 4 series springs, 10.28 kg). Source: examples/lower_4dec/.

Make it the active robot:   python isaac/make_robot_settings.py --use lower_4dec

The URDF has placeholder limits (+-pi, 100 N*m on every joint) and no motor specs. Values marked
BALLPARK are estimates; replace them with the real numbers and retrain.
Units: m, rad, N*m, N*m/rad.

READ THIS before wiring the robot: the URDF's joint NAMES do not match the legs.
  Revolute_11_Hip_spring_right is the LEFT hip pitch motor, Revolute_2_Hip_Spring_left the RIGHT
  one, and so on (see JOINT_LABELS). Several joints turn the opposite way on the right leg.
  Directions were measured on the URDF by moving each joint (+0.3 rad) and watching the feet.
Frames: this URDF faces +Y and its base_link origin is at the floor. BASE_YAW turns the base so
  that +X is forward, BASE_ORIGIN moves the root up into the hip plate.
"""
import math

URDF = "examples/lower_4dec/Lower_4Dec.urdf"

# joints the policy drives, in policy (action) order: left leg, then right leg
JOINT_NAMES = [
    "Revolute_11_Hip_spring_right",        # left hip pitch
    "Revolute_14_hip_roll_brackett_left",  # left hip roll
    "Revolute_16_Knee_spring_right",       # left knee
    "Revolute_19_foot_left",               # left ankle pitch
    "Revolute_2_Hip_Spring_left",          # right hip pitch
    "Revolute_6_Hip_roll_bracket_right",   # right hip roll
    "Revolute_7_Knee_spring_left",         # right knee
    "Revolute_10_Foot_right",              # right ankle pitch
]

# what each joint is and which way + turns it (copied into manifest.json for the robot team)
JOINT_LABELS = [
    "LEFT hip pitch (+ = leg swings forward)",
    "LEFT hip roll (+ = foot moves to the robot's left = outwards; NEVER below 0: legs collide)",
    "LEFT knee (- = knee bends)",
    "LEFT ankle pitch (+ = toes down)",
    "RIGHT hip pitch (- = leg swings forward)",
    "RIGHT hip roll (+ = foot moves to the robot's left = inwards; NEVER above 0: legs collide)",
    "RIGHT knee (+ = knee bends)",
    "RIGHT ankle pitch (+ = toes up)",
]

# left-right mirror (symmetry training, zeus_lab/symmetry.py): mirrored joint i = sign[i] * joint perm[i].
# Every right-leg joint turns the opposite way to its left twin (JOINT_LABELS), so all signs are -1.
# Checked in MuJoCo: a mirrored pose puts every leg part at the mirror position (see LOWER_4DEC.md).
MIRROR = {"perm": [4, 5, 6, 7, 0, 1, 2, 3], "sign": [-1.0] * 8}

LOCKED_JOINTS = []      # the springs are simulated (SPRINGS below)

BASE_YAW = math.pi / 2              # URDF forward is +Y: turn it to +X
BASE_ORIGIN = (-0.01, 0.0, 0.69)    # root moved from the floor up to the hip plate (URDF base frame)

# joint position limits (rad), in each joint's own sign. BALLPARK (URDF: +-pi):
# hip pitch 46 deg back .. 92 deg forward, knee 0 .. 126 deg bent, ankle +-46 deg,
# hip roll OUTWARDS ONLY, 0 .. 23 deg. MEASURED: the lower legs are only 1 cm apart (ankles) and
# 2.5 cm (shins) in the zero pose, so any inward roll (> 0.02 rad) makes the legs hit each other.
# With rolls outwards only, 3000 random leg poses never came closer than 1.0 cm.
JOINT_LIMITS = {
    "Revolute_11_Hip_spring_right": (-0.80, 1.60),
    "Revolute_2_Hip_Spring_left": (-1.60, 0.80),
    "Revolute_16_Knee_spring_right": (-2.20, 0.05),
    "Revolute_7_Knee_spring_left": (-0.05, 2.20),
    "Revolute_19_foot_left": (-0.80, 0.80),
    "Revolute_10_Foot_right": (-0.80, 0.80),
    "Revolute_14_hip_roll_brackett_left": (0.0, 0.40),     # + = outwards
    "Revolute_6_Hip_roll_bracket_right": (-0.40, 0.0),     # - = outwards
}

# standing pose: knees bent 0.4 rad, feet flat, hips rolled 0.02 rad outwards (inside the roll limits)
NOMINAL_POSE = {
    "Revolute_11_Hip_spring_right": 0.20, "Revolute_16_Knee_spring_right": -0.40, "Revolute_19_foot_left": -0.20,
    "Revolute_2_Hip_Spring_left": -0.20, "Revolute_7_Knee_spring_left": 0.40, "Revolute_10_Foot_right": 0.20,
    "Revolute_14_hip_roll_brackett_left": 0.02, "Revolute_6_Hip_roll_bracket_right": -0.02,
}

BASE_BODY = "base_link"
FEET = ["foot_left", "Foot_right"]      # [left, right]

STAND_HEIGHT = 0.79     # root (BASE_ORIGIN) above the floor on NOMINAL_POSE (CAD: 0.788)
FALL_HEIGHT = 0.55
ACTION_SCALE = 0.5

OBS_BASE_LIN_VEL = False    # a real robot cannot measure its own speed
OBS_NOISE = True

# motor PD drives. BALLPARK: no motor specs in the URDF; these are 80 % of the biped v2 motors
# (hip/knee 140 N*m peak, roll 33, ankle 22). Ankle kp must exceed m*g*h/2 = 10.3*9.81*0.48/2 = 24 (COM 0.48 m up).
# kp/kd must equal the PD gains on the real motors.
ACTUATORS = {
    "hip_knee_pitch": {"joints": ["Revolute_11_Hip_spring_right", "Revolute_2_Hip_Spring_left",
                                  "Revolute_16_Knee_spring_right", "Revolute_7_Knee_spring_left"],
                       "kp": 80.0, "kd": 3.0, "effort": 112.0, "velocity": 6.367, "armature": 0.5},
    "hip_roll": {"joints": ["Revolute_14_hip_roll_brackett_left", "Revolute_6_Hip_roll_bracket_right"],
                 "kp": 60.0, "kd": 2.5, "effort": 26.4, "velocity": 12.90, "armature": 0.1},
    "ankle": {"joints": ["Revolute_19_foot_left", "Revolute_10_Foot_right"],
              "kp": 60.0, "kd": 2.0, "effort": 17.6, "velocity": 21.78, "armature": 0.03},
}

# passive series springs (hip pitch and knee). BALLPARK: biped v2's springs (60-70 N*m/deg).
SPRINGS = {
    "joints": ["Revolute_12_hip_pitch_bracket_left", "Revolute_3_hip_pitch_bracket_right",
               "Revolute_17_knee_brackett_left", "Revolute_8_knee_brackett_right"],
    "stiffness": (3437.7, 4010.7),
    "damping": (0.5, 5.0),
}

# gait shaping: the biped v2 round-3 set that walked properly (no hopping, feet apart, bent knees)
REWARDS = {
    "rew_feet_clearance": 1.0, "feet_clearance_target": 0.08,
    "rew_gait_phase": 0.5,
    "rew_knee_straight": -2.0, "knee_bent_min": 0.15,
    "knee_flex_sign": [-1.0, 1.0],          # left knee bends to -, right knee to +
    "rew_hip_roll_dev": -1.0,
    "rew_orientation": -2.0,
    "rew_flight": -1.5,
    "feet_air_time_threshold": 0.3,
    "rew_swing_high": -10.0, "swing_height_max": 0.12,
    "rew_feet_width": -10.0, "feet_width_min": 0.15,   # stance width here is 27 cm
    "rew_action_rate": -0.02,
    # CaT (constraints as terminations): the policy must keep the PD torque it asks for under the
    # motor limit (effort), joint speeds under "velocity", joints inside JOINT_LIMITS and actions in +-1
    "cat_enable": False,    # the CaT run hopped (0.12 m/s); limits stay enforced by the joint stops,
                            # the torque clamp (effort = 80 % of peak) and the target clamp
}
