"""ROBOT SETTINGS: Lower_4Dec (8 motors + 4 series springs, 10.28 kg). Source: examples/lower_4dec/.

Make it the active robot:   python isaac/make_robot_settings.py --use lower_4dec

The URDF has placeholder limits (+-pi, 100 N*m on every joint) and no motor specs. Since
2026-12-08 the limits, PD gains, drives and springs are the REAL robot's (the Zeus 8-DOF board and
motors, same CAD): see JOINT_LIMITS and ACTUATORS.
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

# joint position limits (rad), in each joint's own sign = THE REAL ROBOT'S (2026-12-08).
# The Zeus 8-DOF board (same CAD) refuses any target outside g_joint_limit (stm32 robot_config.c),
# in turns: hip pitch -0.1107..+0.1077, roll L -0.0457..+0.0334 / R mirrored, knee -0.1009..+0.1475,
# ankle -0.1094..+0.0424. Converted with zeus = S * ours, S = [-1,+1,-1,+1, +1,+1,+1,-1]
# (measured: zero poses identical). Then:
#   hip roll OUTWARDS ONLY (legs collide otherwise; see LOWER_4DEC.md) -> 0 .. 10.9 deg (board 12);
#   knee no further straight than 0.05 rad;
#   hip pitch backwards only 0.42 rad behind the standing pose: the board also refuses a
#   residual over 0.1 turn (0.628 rad) from its stored stance, SAFETY_MAX_RESIDUAL_TURNS.
# Targets are clamped to 95 % of each range (export_policy.py, zeus_env.py), so they stay
# inside the board's limits with ~1 deg to spare.
JOINT_LIMITS = {
    "Revolute_11_Hip_spring_right": (-0.42, 0.6955),       # L hip pitch, + = forward
    "Revolute_2_Hip_Spring_left": (-0.6955, 0.42),         # R hip pitch, - = forward
    "Revolute_16_Knee_spring_right": (-0.9268, 0.05),      # L knee, - = bent (53 deg max)
    "Revolute_7_Knee_spring_left": (-0.05, 0.9268),        # R knee, + = bent
    "Revolute_19_foot_left": (-0.6874, 0.2664),            # L ankle
    "Revolute_10_Foot_right": (-0.2664, 0.6874),           # R ankle
    "Revolute_14_hip_roll_brackett_left": (0.0, 0.19),     # + = outwards (board: 12.0 deg)
    "Revolute_6_Hip_roll_bracket_right": (-0.19, 0.0),     # - = outwards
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

# motor PD drives. Ankle kp must exceed m*g*h/2 = 10.3*9.81*0.48/2 = 24 (COM 0.48 m up): 30 does.
ACTUATORS = {
    # THE REAL DRIVES (Zeus 8-DOF, zeus_model.py; 2026-12-08). kp/kd are exactly what the board's
    # ODrives run (zeus_bringup/config/gains.yaml: pos_gain = kp/kd, vel_gain = kd*2*pi/N), so a
    # policy trained here needs no gain change on the robot. effort = 0.9 x peak (PEAK_DERATE),
    # velocity = the drive's limit, armature = rotor inertia x N^2 (output side).
    "hip_knee_pitch": {"joints": ["Revolute_11_Hip_spring_right", "Revolute_2_Hip_Spring_left",
                                  "Revolute_16_Knee_spring_right", "Revolute_7_Knee_spring_left"],
                       "kp": 150.0, "kd": 12.0, "effort": 169.2, "velocity": 6.283, "armature": 1.1045},  # 60 rpm at the joint (team, 2026-12-08)
    "hip_roll": {"joints": ["Revolute_14_hip_roll_brackett_left", "Revolute_6_Hip_roll_bracket_right"],
                 "kp": 60.0, "kd": 4.0, "effort": 39.3, "velocity": 11.57, "armature": 0.151},
    "ankle": {"joints": ["Revolute_19_foot_left", "Revolute_10_Foot_right"],
              "kp": 30.0, "kd": 1.2, "effort": 22.7, "velocity": 20.05, "armature": 0.050},
}

# passive series springs (hip pitch and knee), the real ones
SPRINGS = {
    "joints": ["Revolute_12_hip_pitch_bracket_left", "Revolute_3_hip_pitch_bracket_right",
               "Revolute_17_knee_brackett_left", "Revolute_8_knee_brackett_right"],
    "stiffness": (3100.0, 3800.0),   # real: 60 N*m/deg = 3437.7 N*m/rad (zeus_model.py), +-10 %
    "damping": (1.0, 3.0),           # real: 2.0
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
    # the robot clips actions to +-1; run 4 output a median |action| of 17 (78 % beyond 1)
    "rew_action_saturation": -0.2,   # -0.05: still 73 % beyond 1 (run 2026-12-08)
    # SIM-TO-REAL, from the Zeus 8-DOF robot's own bring-up notes (zeus_8dof_deploy docs/POLICY_CHANGES.md,
    # stm32_zeuss app.c / robot_config.c, 2026-11-21..28; same hardware):
    "action_delay_max": 4,     # 0-20 ms target -> drives (the SB3 policy trained 0-20 ms; tolerated 40)
    # gearbox friction, Coulomb fit of drive torque vs speed on the first ground walk: hip pitch 15.5 N*m,
    # knee ~11, hip roll 2-4; ankle not measured (bench: it sticks), 1.5 assumed. The model had 0.05
    # and the hips stalled 7-10 deg short of every peak on the robot.
    "joint_friction": [15.5, 3.0, 11.0, 1.5, 15.5, 3.0, 11.0, 1.5],
    "friction_scale": (0.5, 1.2),
    # run 2026-12-08 (full friction from step 0) only learned to shuffle (0.03 m/s, feet up 5-10 %):
    # start with none and reach the measured values at iteration 1000 (of ITERS=2000)
    "friction_ramp_iters": 1000,
    "kp_scale": (0.85, 1.15), "kd_scale": (0.8, 1.2),   # as the SB3 policy trained
    "joint_offset": 0.035,     # +-2 deg joint zero error (the recorded walks disagreed by up to 5)
    "gravity_bias": 0.05,      # +-3 deg IMU mount error (the board was loose, 3-9 deg, until 2026-11-28)
    "push_vel": 0.3, "push_interval_s": 5.0,
    "cmd_vx": (0.0, 0.4),      # the team walks at 0.2 m/s; 0.5 is beyond what the real hip range allows well
    # CaT (constraints as terminations): the policy must keep the PD torque it asks for under the
    # motor limit (effort), joint speeds under "velocity", joints inside JOINT_LIMITS and actions in +-1
    "cat_enable": False,    # the CaT run hopped (0.12 m/s); limits stay enforced by the joint stops,
                            # the torque clamp (effort = 80 % of peak) and the target clamp
}
