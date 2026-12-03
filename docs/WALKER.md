# walker: how `run.py` works

The details behind [QUICKSTART.md](../QUICKSTART.md). The Zeus-specific trainer
(`train.py`, `env/zeus_pure_env.py`) is separate and unchanged; `run.py` is the
generic path for any biped URDF.

## Files

| | |
|---|---|
| `run.py` | the one command: import, `--gui`, `--train`, `--evaluate`, `--video`, `--export` |
| `walker/robot.py` | URDF → MuJoCo model + `robot.json` |
| `walker/env.py` | the walking task (Gymnasium env), built from `robot.json` alone |
| `walker/train.py` | PPO (Stable-Baselines3), parallel, resumable |
| `walker/play.py` | GUI viewer, MP4 video, evaluation |
| `walker/export.py` | reward graphs + one zip per robot |
| `examples/simple_biped.urdf` | a 10-joint test robot, no meshes |
| `setup.sh` | packages, rendering libraries, self-test |

Per robot, everything lives in `robots/<name>/`:

```
robot.json  robot.urdf  robot.xml  meshes/      the robot configuration
runs/<run>/ ckpt/ final.zip final_vecnorm.pkl  policy, checkpoints (every 1 M steps)
            config.json progress.csv events.*  training config and logs (TensorBoard)
eval/<run>/eval.json                            evaluation
videos/*.mp4   plots/<run>_training.png         videos, reward graphs (made by --export)
```

`$ROBOTS_DIR` and `$RESULTS_DIR` move `robots/` and `results/`.

## Import (`walker/robot.py`)

| Found | How |
|---|---|
| base (pelvis) | the link that is no joint's child; gets a free joint and the IMU site |
| driven joints | every `revolute` / `continuous` / `prismatic` joint, URDF limits and effort |
| locked joints | name contains `spring`, `passive` or `mimic`, or range < 10° — welded. URDF cannot say a joint is passive (Zeus's four series springs are an example) |
| feet | the collision bodies within 2 cm of the lowest point at the nominal pose, climbed to the nearest jointed body; left = +Y |
| legs | the joints from the base to each foot |
| standing height | base height that puts the lowest point on the floor |
| servos | MuJoCo position actuators: `kp = effort / 0.35 rad`, `kd = 0.05 kp`, torque limit = URDF effort (2 × mass if missing) |
| mesh files | `package://`, relative and absolute paths; copied into `robots/<name>/meshes/`. STL/OBJ as is; DAE and others converted by trimesh |

Collisions are robot-against-floor only (CAD meshes of neighbouring links often
overlap). Every value lands in `robot.json`; edit it and re-run, and `robot.xml` is
rebuilt with your edits (`--reimport` throws them away).

## The task (`walker/env.py`)

- **Action**: per driven joint, `target = nominal + action × 0.5 rad`, at 50 Hz to the servos (500 Hz physics).
- **Observation**: projected gravity, base angular and linear velocity, joint
  positions (from nominal) and velocities, previous action, commanded speed, a gait
  clock (sin, cos) and two foot contacts. Size `14 + 3 × joints`.
- **Reward**: track the commanded forward speed; stay upright and at standing
  height; follow the gait clock (left foot down for the first half of the stride,
  right for the second, both when standing); alive bonus; small penalties on torque,
  action changes, sideways speed, yaw rate and joint limits; −5 for a fall.
- **Episode**: 20 s; ends on tilt > 45°, base below 55 % of standing height, or any
  non-foot part touching the floor. Speed drawn in [0, `v_max`] (1 in 5: stand
  still); friction, base mass and start pose randomised.

## Training (`walker/train.py`)

PPO, MLP 256-256-128 (ELU), observation and reward normalisation, 16 384 samples per
update, batch 4096, 5 epochs, lr 3e-4, target KL 0.03. One simulator per CPU core
(`--envs`); the GPU, if present, runs only the network update. So **vCPUs set the
speed**: about 1 000 steps/s on 4 cores, 2 000 per core and simulator alone.
Checkpoints every `--save-every` steps; SIGTERM / Ctrl-C saves one; the same command
resumes. `tensorboard --logdir robots` shows the curves.

## Limits

- Bipeds only (two feet). Quadrupeds, wheels or arms-only robots need another task.
- Assumes +X forward, +Z up, standing at the zero pose unless `nominal_pose` says otherwise.
- Gains, efforts and the reward are generic defaults. They learn walking on the
  example robot (see below); other robots may need `kp`/`effort`/`v_max` tuning in
  `robot.json`, or more steps.
- Simulated walking only: no sim-to-real work (sensor models, latency, actuator
  friction) is done here. For Zeus on hardware use its own pipeline.
