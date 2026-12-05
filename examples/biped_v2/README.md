# biped_urdf

URDF of the 10-actuator-joint series-elastic biped, exported from Fusion (ACDC4Robot) and annotated with motor and spring specs.

- `biped_urdf.urdf`: robot description, with meshes in `meshes/` (STL in mm, scaled 0.001 in the URDF)
- `robot_params.yaml`: the same motor and spring numbers in machine-readable form, for the training config
- `check_urdf.py`: sanity checker (`python3 check_urdf.py biped_urdf.urdf [--view | --drop]`)
- Total mass: **13.51 kg**, across 21 links

> ## ⚠️ 80% rule
> **For every spec in this file, use at most about 80% of the value given** (torque, velocity, and anything added later) in training, in controllers, and on the real robot. The remaining 20% is a safety buffer. The URDF `effort` values are the full peak values. Clamp the policy or actuator model to the "usable" column below.

## Kinematic chain (per leg; L and R are mirrored)

```
base_link
 └─ [fixed]      X_hip_pitch_mount          base_link        -> hip_pitch actuator
     └─ [motor]  X_hip_pitch_joint          actuator output  -> hip_pitch spring
         └─ [spring] X_hip_pitch_spring_joint  spring        -> hip_roll_yoke
             └─ [fixed] X_hip_roll_mount      yoke           -> hip_roll actuator
                 └─ [motor] X_hip_roll_joint  actuator       -> thigh
                     └─ [fixed] X_knee_pitch_mount  thigh    -> knee actuator
                         └─ [motor]  X_knee_pitch_joint         output -> knee spring
                             └─ [spring] X_knee_pitch_spring_joint spring -> shin
                                 └─ [motor] X_ankle_pitch_joint  shin -> ankle_pitch (act1)
                                     └─ [motor] X_ankle_roll_joint      -> foot (act2)
```

`X` = `L` or `R`. Pitch axes are +Y. Roll axes are +X on the left leg and −X on the right, so a positive roll command is mirrored between legs.

- **Fixed (`*_mount`)**: actuator housings bolted to the previous link. Merging them in the importer is fine.
- **Motor joints (10)**: hip pitch, hip roll, knee pitch, ankle pitch and ankle roll on each leg.
- **Spring joints (4)**: hip-pitch and knee-pitch series springs. They are passive and have no motor.

## Motor specs

| Joint (L/R) | Nominal torque | Peak torque | Max speed | **Usable nominal (80%)** | **Usable peak (80%)** | **Usable speed (80%)** |
|---|---|---|---|---|---|---|
| `*_hip_pitch_joint` | 50 N·m | 140 N·m | 76 rpm (7.96 rad/s) | 40 N·m | 112 N·m | 60.8 rpm (6.37 rad/s) |
| `*_knee_pitch_joint` | 50 N·m | 140 N·m | 76 rpm (7.96 rad/s) | 40 N·m | 112 N·m | 60.8 rpm (6.37 rad/s) |
| `*_hip_roll_joint` | 12 N·m | 33 N·m | 154 rpm (16.13 rad/s) | 9.6 N·m | 26.4 N·m | 123.2 rpm (12.90 rad/s) |
| `*_ankle_pitch_joint` | 8 N·m | 22 N·m | 260 rpm (27.23 rad/s) | 6.4 N·m | 17.6 N·m | 208 rpm (21.78 rad/s) |
| `*_ankle_roll_joint` | 8 N·m | 22 N·m | 260 rpm (27.23 rad/s) | 6.4 N·m | 17.6 N·m | 208 rpm (21.78 rad/s) |

In the URDF, `<limit effort>` is set to the **peak** torque and `<limit velocity>` to the **max speed** in rad/s (the full values, not 80%). The joints are `continuous` because no position limits have been defined yet. Add `lower`/`upper` hard-stop angles and change the type to `revolute` once they are known.

## Series springs

| Joint (L/R) | Nominal stiffness | Training randomisation range |
|---|---|---|
| `*_hip_pitch_spring_joint`, `*_knee_pitch_spring_joint` | **63 N·m/°** = 3609.6 N·m/rad | **60–70 N·m/°** = 3437.7–4010.7 N·m/rad |

- The measured stiffness varies between tests, from about 60 to 65–66 N·m/°. It generally **drops as the load increases**. 63 N·m/° is a rough central estimate, and the true value could be anywhere from just over 60 up to about 70 N·m/°.
- **Randomise the spring stiffness during training.** Sample it per episode, and ideally per spring, uniformly from 60–70 N·m/°. Do not train with a single fixed value. A load-dependent model (stiffness falling with torque) is a reasonable later refinement.
- Spring damping has not been measured yet. It is set to 0 for now and should also be randomised once known.
- URDF has no field for spring stiffness, so it is **not** in the URDF, only in comments and in `robot_params.yaml`. In the simulator, model each spring joint as a passive joint with a joint drive set to **target position 0**, **stiffness = k** (in N·m/rad) and **no actuator**:
  - **Isaac Sim / Isaac Lab:** after import, set the spring joints' drive stiffness to k and damping to c, with target 0. In Isaac Lab, use an `ImplicitActuatorCfg` with `stiffness=k` and `effort_limit=0`, or a passive-joint config, and randomise `k` with an event term.
  - **MuJoCo:** `<joint stiffness="k" springref="0" damping="c"/>`, with no `<motor>` on these joints.
  - **PyBullet:** `POSITION_CONTROL` toward 0 with `positionGain` tuned to k, or apply `τ = −k·q − c·q̇` yourself each step.

## Importing into Isaac Sim

1. Import with **File → Import**, then select `biped_urdf.urdf`. Keep the `meshes/` folder next to it, because mesh paths are relative.
2. Make the base **movable**, not fixed, because the robot is free-floating.
3. Merging fixed joints is optional.
4. Use **convex hull or convex decomposition** colliders.
5. Apply the motor effort limits at 80% (see above), and set up the four spring joints as described above.

## Not yet defined
- Joint position limits (hard stops)
- Spring damping
