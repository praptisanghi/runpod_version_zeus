# Walking policy for the robot (Raspberry Pi)

This folder holds everything that runs on the robot:

| File | What it is |
|---|---|
| `run_policy.py` | The program. It needs only Python 3 and numpy (no torch, no Isaac). |
| `policy.npz` | The trained network. |
| `manifest.json` | Joint order, standing pose, joint limits, PD gains and timing. |

## 0. Install (once, on the Pi)

```bash
sudo apt install -y python3-numpy
```

## 1. Check the network (no hardware)

```bash
python3 run_policy.py --selftest
```

You should see `PASS` and one policy step well under 20 ms.

## 2. Run the loop with a fake robot (no hardware)

```bash
python3 run_policy.py --fake --dry-run --seconds 5
```

It should print a line every 0.5 s, then `done: 250 steps, 0 late`.

## 3. Connect your motors and IMU

Edit the `Hardware` class at the top of `run_policy.py`. It is the only part that changes for your
robot. It needs four methods:

- `start()`: enable the motors in position-PD mode.
- `read()`: joint angles, joint speeds, gyro and gravity direction.
- `send()`: the target angle of each joint, with `kp` and `kd`.
- `relax()`: motors limp.

The joint order is in `manifest.json` → `joint_names`, and `joint_labels` says what each one is
and which way **+** turns it. `python3 run_policy.py --selftest` prints them as a list:
`q[0]`, `q[1]`, and so on. **Go by the labels, not the URDF names:** in some URDFs the names
don't match the legs.

Angles are radians. 0 is the URDF zero pose, with both legs straight down. Read the **motor**
encoders; the springs are not policy joints.

The policy sends targets at 50 Hz. Each motor runs its own PD loop, faster, with
`torque = kp*(target - q) - kd*dq`. Use `kp`/`kd` from `manifest.json`: the policy was trained
with exactly these gains. Clamp each torque to `torque_limit`, which is 80 % of peak.

## 4. Sign check (motors off)

```bash
python3 run_policy.py --sensors
```

It first prints each joint's label, for example `q[2] ...: LEFT knee (- = knee bends)`. Move each
joint by hand and check that its value changes the way its label says. Where it doesn't, flip that
joint in `JOINT_SIGN`. Set `JOINT_ZERO` so that every joint reads 0 with the legs straight down.

| Move | Must read |
|---|---|
| each joint, by hand | the sign its label gives |
| robot upright and still | grav ≈ (0, 0, −1) |
| tip the robot forward | grav x becomes **+** |
| turn the robot to the left (seen from above) | gyro z **+** |

If the IMU's axes are not x forward, y left and z up, set `IMU_TO_BODY`.

## 5. Standing pose (robot hung on a gantry or held)

```bash
python3 run_policy.py --stand
```

The robot moves into the standing pose in 3 s and holds it. Ctrl-C makes it go limp.

## 6. Policy on real sensors, motors only hold the stand

```bash
python3 run_policy.py --dry-run --vx 0.2
```

Watch the printed targets for 20 s while you hold the robot. They should change smoothly, with
no jumps to the limits.

## 7. Live

Keep the robot on a safety rope.

```bash
python3 run_policy.py --vx 0.2 --seconds 10
```

It stops by itself if it tilts more than about 53°. Ctrl-C makes the motors go limp. The
commands it was trained for are `vx` 0 to 0.5 m/s and `wz` ±0.3 rad/s. Start slow.

## Ballpark values

These values were not measured. Tell the trainer if they are wrong, and they will retrain.

- **Joint limits:** hip pitch 46° back to 92° forward, knee 0–126° bent, ankle pitch ±46°, roll ±23°
  (`target_min`/`target_max` in `manifest.json`, in each joint's own sign). On Lower_4Dec the hip
  roll goes **outwards only** (0–23°): its lower legs are 1 cm apart, so any inward roll makes them hit
  each other. Set the same limit in the motor drivers.
- **PD gains:** kp/kd as in `manifest.json`.
- **Spring damping:** 0.5–5 N·m·s/rad.
