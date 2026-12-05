"""ROBOT SETTINGS: biped v2 (10 motors + 4 series springs, 13.51 kg). Source: examples/biped_v2/.

Make it the active robot:   python isaac/make_robot_settings.py --use biped_v2
Back to Zeus:               python isaac/make_robot_settings.py --zeus

Every motor number is 80 % of the spec in examples/biped_v2/robot_params.yaml (the "80 % rule").
Values marked BALLPARK were guessed from the CAD and have not been measured on the robot.
Units: m, rad, N*m, N*m/rad.

Sign conventions (from the URDF; check them on the real robot with deploy/run_policy.py --sensors):
  * The URDF's base_link points backwards: its -X is the robot's forward. BASE_YAW turns it
    so that the policy's +X is forward, +Y is the robot's left side and +Z is up.
  * hip/knee/ankle pitch (+Y axis): + hip = leg swings forward, - knee = knee bends (shin goes
    back), + ankle = toes up.
  * hip/ankle roll: mirrored between legs (axis +X on the left leg, -X on the right leg), so the
    same sign means the same motion on both legs: + = foot moves towards the other leg.
"""
import math

URDF = "examples/biped_v2/biped_urdf.urdf"

# joints the policy drives, in policy (action) order
JOINT_NAMES = [
    "L_hip_pitch_joint", "L_hip_roll_joint", "L_knee_pitch_joint", "L_ankle_pitch_joint", "L_ankle_roll_joint",
    "R_hip_pitch_joint", "R_hip_roll_joint", "R_knee_pitch_joint", "R_ankle_pitch_joint", "R_ankle_roll_joint",
]

# nothing welded: the springs are simulated (SPRINGS below)
LOCKED_JOINTS = []

# turn the base frame about z (rad) so that +X is the robot's forward; this URDF faces -X
BASE_YAW = math.pi

# joint position limits (rad), exact names or regexes. BALLPARK: the URDF has none
# ("continuous"). Replace them with the measured hard stops when you have them.
JOINT_LIMITS = {
    ".*_hip_pitch_joint": (-0.80, 1.60),     # -46 .. +92 deg  (+ = leg forward)
    ".*_hip_roll_joint": (-0.40, 0.40),      # +-23 deg
    ".*_knee_pitch_joint": (-2.20, 0.05),    # -126 .. +3 deg  (- = knee bends)
    ".*_ankle_pitch_joint": (-0.80, 0.80),   # +-46 deg        (+ = toes up)
    ".*_ankle_roll_joint": (-0.40, 0.40),    # +-23 deg
}

# standing pose (rad), knees slightly bent, feet flat (hip + knee + ankle = 0). Joints not
# listed are 0. Actions are offsets from this pose.
NOMINAL_POSE = {
    "L_hip_pitch_joint": 0.20, "L_knee_pitch_joint": -0.40, "L_ankle_pitch_joint": 0.20,
    "R_hip_pitch_joint": 0.20, "R_knee_pitch_joint": -0.40, "R_ankle_pitch_joint": 0.20,
}

BASE_BODY = "base_link"
FEET = ["L_foot_1", "R_foot_1"]          # [left, right]

STAND_HEIGHT = 0.45     # base_link origin above the floor on NOMINAL_POSE (CAD: 0.452; check_robot.py measures it)
FALL_HEIGHT = 0.30      # base below this = fallen
ACTION_SCALE = 0.5      # rad of joint target per unit action

# a real robot has no sensor for its own speed: train without it (the policy sees IMU + joints)
OBS_BASE_LIN_VEL = False
OBS_NOISE = True        # sensor noise in training, so the policy copes with real IMU/encoders

# motor PD drives. effort / velocity = 80 % of peak torque / max speed.
# kp, kd, armature: BALLPARK. They must equal the PD gains used on the real motors.
# Ankles: kp must exceed m*g*h/2 = 13.5*9.81*0.45/2 = 30 N*m/rad or the robot tips over standing.
ACTUATORS = {
    "hip_knee_pitch": {"joints": [".*_hip_pitch_joint", ".*_knee_pitch_joint"],
                       "kp": 80.0, "kd": 3.0, "effort": 112.0, "velocity": 6.367, "armature": 0.5},
    "hip_roll": {"joints": [".*_hip_roll_joint"],
                 "kp": 60.0, "kd": 2.5, "effort": 26.4, "velocity": 12.90, "armature": 0.1},
    "ankle": {"joints": [".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
              "kp": 60.0, "kd": 2.0, "effort": 17.6, "velocity": 21.78, "armature": 0.03},
}

# passive series springs: a drive with target 0, stiffness k, no motor. k and the damping are
# drawn anew for every spring at every episode start (README: 60-70 N*m/deg). Damping is not
# measured yet: BALLPARK range.
SPRINGS = {
    "joints": [".*_hip_pitch_spring_joint", ".*_knee_pitch_spring_joint"],
    "stiffness": (3437.7, 4010.7),      # N*m/rad = 60-70 N*m/deg; nominal 3609.6
    "damping": (0.5, 5.0),              # N*m*s/rad
}

# gait shaping (first run walked stiff-legged with the knees locked at the +3 deg stop, feet
# lifted only 5 cm, legs pushed inwards). Names are ZeusWalkEnvCfg settings.
REWARDS = {
    "rew_feet_clearance": 1.0, "feet_clearance_target": 0.08,   # lift the swing foot ~8 cm
    "rew_gait_phase": 0.5,                                      # alternate feet with the 0.8 s clock
    "rew_knee_straight": -2.0, "knee_bent_min": 0.15,           # keep >= 0.15 rad of knee bend
    "knee_flex_sign": -1.0,                                     # this knee bends to negative angles
    "rew_hip_roll_dev": -1.0,                                   # hip + ankle roll near 0 (legs under hips)
    "rew_orientation": -2.0,                                    # less rocking of the body
    # round 3 (round 2 hopped 21 % of the time, lifted feet 22 cm, crossed the legs: feet 9 cm apart)
    "rew_flight": -1.5,                                         # never both feet in the air
    "feet_air_time_threshold": 0.3,                             # (was 0.4 = half the 0.8 s period:
                                                                #  no double support -> hopping)
    "rew_swing_high": -10.0, "swing_height_max": 0.12,          # no steps higher than 12 cm
    "rew_feet_width": -10.0, "feet_width_min": 0.18,            # feet >= 18 cm apart (stance: 25 cm)
    "rew_action_rate": -0.02,                                   # smoother motion
}
