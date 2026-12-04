# Zeus walking in Isaac Lab (RunPod)

Trains a biped (Zeus by default) to walk with thousands of robots in parallel on one GPU (Isaac Sim 5.1,
Isaac Lab 2.3.2, rsl_rl PPO). The robot comes straight from
`examples/zeus_description/urdf/zeus.urdf`: no GUI import, no USD editing, no restored backup.

> **Status:** written and checked off-GPU (Python syntax, URDF conversion: 8 driven joints, 22
> meshes, 9.917 kg), **not yet run in Isaac Sim**. The first pod session is the real test:
> run the gates in order (step 4) and stop at the first failure.
>
> This is **separate from `RunpodGuide.md`**, which uses Isaac Sim 6.1 / Isaac Lab 3.0-EA and
> trainer files from `NEXUS_RESULTS.zip`. Do not mix the two set-ups in one pod.

## 1. Deploy the pod

RunPod → **Pods → Deploy**:

| Setting | Value |
|---|---|
| GPU | **RTX 4090** (or L40S, RTX 6000 Ada, A6000). *Not* A100/H100: Isaac Sim needs RT cores |
| CUDA filter | **12.8 or newer** (driver ≥ 570, needed by torch cu128) |
| Template | **RunPod PyTorch**, an **Ubuntu 22.04** (or newer) image |
| Container disk | 50 GB |
| Volume | 100 GB at `/workspace` (keeps Isaac and your checkpoints across restarts) |
| Environment variable | **`NVIDIA_DRIVER_CAPABILITIES` = `all`** (Edit Template → Environment Variables) |
| HTTP ports | 8888 (Jupyter, for downloads); optional 6006 (TensorBoard) |

The environment variable matters: without it the container has no Vulkan driver and Isaac Sim
cannot start, even headless. `setup_isaac.sh` checks for it and stops with this message.

Open **Connect → Jupyter Lab → Terminal** (or the Web Terminal).

## 2. Get the code and install Isaac (once; ~30 min)

```bash
cd /workspace
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl   # already there: cd zeus-pure-rl && git pull
cd /workspace/zeus-pure-rl
bash isaac/setup_isaac.sh 2>&1 | tee /workspace/isaac_setup.log
```

It ends with `[isaac-setup] ok`. It installs into `/workspace/isaac-env` and
`/workspace/IsaacLab`, so after a pod restart you skip this step.

## 3. Every new terminal

```bash
cd /workspace/zeus-pure-rl && source isaac/env.sh
```

## 4. Gates before the long run (~10 min)

```bash
python isaac/check_robot.py --headless                                   # A: robot loads and stands
python isaac/train.py --headless --num_envs 256 --max_iterations 10      # B: training loop runs
```

- **A** prints the joints, bodies and feet it found, the mass (should be about 9.9 kg), base height
  over 4 s (should settle near 0.71 m) and foot forces (should be about 49 N each), then
  `PASS`. The first start of Isaac Sim takes 5–10 min (shader cache); later starts are faster.
- **B** prints 10 `Learning iteration` blocks with finite numbers and saves `model_*.pt`.

If either fails, keep the full output (`... 2>&1 | tee gate.log`) and see Troubleshooting below.

## 5. Train (~1–2 h on an RTX 4090, estimated)

```bash
nohup python isaac/train.py --headless > /workspace/isaac_train.log 2>&1 &
tail -f /workspace/isaac_train.log        # Ctrl-C stops watching, not training
```

4096 robots, 1500 PPO iterations (~150 M steps), a checkpoint every 100 iterations in
`isaac/logs/zeus_walk/<date_time>/`. Short progress view:

```bash
grep -E "Learning iteration|Mean reward|Mean episode length|track_lin_vel|Episode_Termination/fell" /workspace/isaac_train.log | tail -6
```

What learning looks like: `Mean episode length` climbs toward 1000 (20 s without falling),
then `Episode_Reward/track_lin_vel` rises toward ~1.4 (it tracks the commanded speed).

Pod stopped or out of memory? `--num_envs 2048`. Continue from the newest checkpoint:
`nohup python isaac/train.py --headless --resume > /workspace/isaac_train.log 2>&1 &`
(it adds another `--max_iterations`).

## 6. Is it walking? Video + verdict

```bash
python isaac/play.py --headless --video --vx 0.3
```

32 robots get 0.3 m/s for 15 s. It prints e.g.
`v_cmd 0.30 m/s: mean forward speed +0.27 m/s, 0/32 fell in 15 s -> WALKING`
(WALKING = at most 10 % fell and speed ≥ 60 % of the command) and records an MP4 of robot 0 to
`isaac/logs/zeus_walk/<run>/videos/`. Download it in Jupyter's file browser. Try `--vx 0.5` too.
A specific checkpoint: `--checkpoint isaac/logs/zeus_walk/<run>/model_800.pt`.

You can run this while training goes on (it is a second Isaac app on the same GPU; fine on 24 GB).

TensorBoard: `tensorboard --logdir isaac/logs --host 0.0.0.0 --port 6006`, then the pod's port-6006 link.

## 7. Download, then terminate

```bash
cd /workspace/zeus-pure-rl && python -m zipfile -c /workspace/zeus_isaac_results.zip isaac/logs
```

Jupyter → `/workspace/zeus_isaac_results.zip` → right-click → Download. Then RunPod → Pod →
**Terminate** (stopping keeps billing the volume).

## How the task is built

| | |
|---|---|
| `isaac/zeus_lab/robot_settings.py` | **The robot** (the only file to change for another robot; see QUICKSTART.md section 2): URDF path, policy joints, locked joints (Zeus: the 4 series springs, ±1°), feet, base, standing/fall height, drives. Zeus values from the tuned MuJoCo model: Kp 60/60/60/30, Kd 2.5/2.5/2.5/1.2, torque limits 188/43.7/188/25.2 Nm, rotor armature (the URDF's 25 Nm limits are placeholders). `make_robot_settings.py` writes it from a `robot.json`; `robot_settings_zeus.py` is the Zeus copy. |
| `isaac/zeus_lab/asset.py` | Builds the Isaac robot from those settings: writes `isaac/generated/robot_isaac.urdf` (absolute mesh paths, locked joints fixed), merges fixed joints, self-collision off (the Zeus ankles overlap at rest). |
| `isaac/zeus_lab/zeus_env.py` | The task. Action: 8 joint targets = zero pose + 0.5 rad × action, 50 Hz policy, 200 Hz physics. Observation (38): base velocities, gravity direction, command, joint pos/vel, last action, gait clock. Reward: track the commanded forward speed and yaw rate, one foot in the air at a time, no foot sliding, small penalties on tilt, torque, jerk and hip roll. Falls: base below 0.45 m, tilt over ~53°, or the torso touches the ground. Commands: 0–0.5 m/s forward, ±0.3 rad/s turning, 10 % stand still. |
| `isaac/zeus_lab/zeus_env_cfg.py` | Every number above, in one place. |
| `isaac/zeus_lab/agents.py` | PPO: Isaac Lab's H1 flat-ground settings, network 256-128-128, 1500 iterations. |
| `isaac/train.py`, `play.py`, `check_robot.py` | train / measure + video / pre-flight check |
| `isaac/setup_isaac.sh`, `env.sh` | install / activate |

Forward is +X of `base_link` (the hip pitch axes are ±Y), as in the MuJoCo trainers.

## Troubleshooting

| Symptom | Do |
|---|---|
| setup: `libGLX_nvidia.so.0 missing` | add `NVIDIA_DRIVER_CAPABILITIES=all` to the pod, restart, re-run setup |
| `Failed to create any GPU devices`, Vulkan errors | same as above; or the GPU has no RT cores (A100/H100): use an RTX 4090 / L40S |
| `GLIBC ... < 2.35` | pick an Ubuntu 22.04+ template |
| it asks to accept the EULA | `source isaac/env.sh` first (sets `OMNI_KIT_ACCEPT_EULA=YES`), or type `Yes` |
| `ContactSensor ... no prims` / `expected 2 feet` | the importer nested the links differently: in `zeus_env_cfg.py` set `contact_sensor.prim_path` to `"/World/envs/env_.*/Robot/.*/.*"`; the bodies `check_robot.py` printed show the real names |
| check A: `FAIL`, robot sinks or tips at once | send me the whole `check_robot.py` output (mass, heights, forces) |
| CUDA out of memory | `--num_envs 2048` (or 1024) |
| `Mean episode length` stays low after 300 iterations | send me the log; the reward weights are in `zeus_env_cfg.py` |
| robot walks backwards / sideways in the video | send me the video: forward direction or a joint sign is off |
