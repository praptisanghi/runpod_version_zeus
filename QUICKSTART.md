# Quick start: make Zeus walk on RunPod

Two ways to train. Both start from the Zeus URDF in this repo
(`examples/zeus_description/urdf/zeus.urdf`); nothing to import by hand.

| | **A. Isaac Lab** (`isaac/`) | **B. MuJoCo** (`run.py`) |
|---|---|---|
| Simulator | Isaac Sim 5.1 + Isaac Lab 2.3.2, on the GPU | MuJoCo, on the CPU |
| Robots trained at once | 4096 | one per CPU core |
| Pod to rent | **RTX GPU** (RTX 4090 / L40S / A6000) | **many vCPUs**, any GPU or none |
| Robot | Zeus | Zeus or any biped URDF |
| Time to a walking policy | ~1–2 h (estimate) | several hours (30 M steps) |
| Status | written, **not yet run in Isaac Sim**: run the checks in A4 | tested end to end (Zeus learns to stand by 0.3 M steps) |

Not this repo's other guide: `RunpodGuide.md` uses Isaac Sim 6.1 / Isaac Lab 3.0-EA and files
from `NEXUS_RESULTS.zip`. Do not mix it with A on one pod.

---

# A. Isaac Lab (GPU)

Full details and troubleshooting: [isaac/README.md](isaac/README.md).

## A1. Deploy the pod

[runpod.io/console/pods](https://www.runpod.io/console/pods) → **Deploy**:

| Setting | Value |
|---|---|
| GPU | **RTX 4090** (or L40S, RTX 6000 Ada, A6000). **Not** A100/H100: no RT cores |
| CUDA filter | **12.8 or newer** |
| Template | **RunPod PyTorch**, Ubuntu 22.04 or newer |
| Container disk / Volume | 50 GB / **100 GB at `/workspace`** |
| Environment variable | **`NVIDIA_DRIVER_CAPABILITIES` = `all`** (Edit Template → Environment Variables) |
| HTTP ports | 8888 (Jupyter), optional 6006 (TensorBoard) |

Without that environment variable Isaac Sim cannot start, even headless; the setup script
checks it and tells you. Then **Connect → Jupyter Lab → Terminal**.

## A2. Install (once, ~30 min)

```bash
cd /workspace
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
cd /workspace/zeus-pure-rl
bash isaac/setup_isaac.sh 2>&1 | tee /workspace/isaac_setup.log
```

Ends with `[isaac-setup] ok`. Everything goes on the `/workspace` volume, so after a pod
restart skip this step (already cloned? `cd /workspace/zeus-pure-rl && git pull`).

## A3. Every new terminal

```bash
cd /workspace/zeus-pure-rl && source isaac/env.sh
```

## A4. Two checks before the long run (~10 min)

```bash
python isaac/check_robot.py --headless                                # must end with PASS
python isaac/train.py --headless --num_envs 256 --max_iterations 10   # 10 iterations, no errors
```

The first prints mass (≈ 9.9 kg), base height (settles near 0.71 m) and foot forces
(≈ 49 N each). The first Isaac start takes 5–10 min (shader cache). If either fails, save the
output (`... 2>&1 | tee check.log`) and see [isaac/README.md → Troubleshooting](isaac/README.md#troubleshooting).

## A5. Train

```bash
nohup python isaac/train.py --headless > /workspace/isaac_train.log 2>&1 &
tail -f /workspace/isaac_train.log        # Ctrl-C stops watching, not training
```

4096 robots, 1500 iterations, a checkpoint every 100 in `isaac/logs/zeus_walk/<date_time>/`.
Short progress view:

```bash
grep -E "Learning iteration|Mean episode length|track_lin_vel" /workspace/isaac_train.log | tail -3
```

`Mean episode length` climbs toward 1000 (20 s without falling), then
`Episode_Reward/track_lin_vel` rises toward ~1.4 (it follows the commanded speed).

- **Pod restarted?** A3, then `nohup python isaac/train.py --headless --resume > /workspace/isaac_train.log 2>&1 &`
- **CUDA out of memory?** add `--num_envs 2048`.

## A6. Is it walking?

```bash
python isaac/play.py --headless --video --vx 0.3
```

Prints e.g. `v_cmd 0.30 m/s: mean forward speed +0.27 m/s, 0/32 fell in 15 s -> WALKING`
and saves an MP4 to `isaac/logs/zeus_walk/<run>/videos/` (download it in Jupyter). Works
while training is still running. Try `--vx 0.5`, or an earlier point with
`--checkpoint isaac/logs/zeus_walk/<run>/model_500.pt`.

## A7. Download, then terminate

```bash
cd /workspace/zeus-pure-rl && python -m zipfile -c /workspace/zeus_isaac_results.zip isaac/logs
```

Jupyter → `/workspace/zeus_isaac_results.zip` → right-click → **Download**. Then RunPod →
Pod → **Terminate** (a stopped pod still bills its volume).

---

# B. MuJoCo (CPU), `run.py`

`run.py` takes any **two-legged** URDF (upright at its zero pose, +X forward, +Z up):
import → look → train → evaluate → download. Details and limits: [docs/WALKER.md](docs/WALKER.md).

## B1. RunPod, copy-paste

1. [runpod.io/console/pods](https://www.runpod.io/console/pods) → **Deploy**. Template **RunPod PyTorch**.
   Pick a pod **with many vCPUs** (32+; the simulator runs on the CPU). **Volume** at `/workspace`, 20 GB.
2. **Connect → Jupyter Lab → Terminal**, then:

```bash
cd /workspace
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
cd zeus-pure-rl && ./setup.sh                                   # packages + self-test
python run.py --robot examples/zeus_description/urdf/zeus.urdf  # import Zeus
nohup python run.py --robot zeus --train > train.log 2>&1 &
tail -f train.log
```

The import prints `zeus: 9.917 kg, stands 0.7134 m, 8 joints (8 driven by the policy)`.

3. Pod restarted? `cd /workspace/zeus-pure-rl` and repeat the `nohup` line: it resumes.
4. Finish: `python run.py --robot zeus --evaluate --video --export`, download the zip (B5),
   **then terminate the pod**.

Your own robot instead of Zeus: upload the URDF + `meshes/` with Jupyter (e.g. to
`/workspace/my_robot/`) and use `--robot /workspace/my_robot/urdf/my_robot.urdf` once, then `--robot my_robot`.

## B2. Train options

- Default 30 M steps; change with `--steps 50000000`.
- **Stopped? Run the same command again. It resumes.**
- In the log watch `walk/episode_s` (seconds before falling, max 20) and `walk/speed`
  (should approach the commanded 0.2–0.4 m/s; near 0 means standing, not walking yet).

## B3. Watch it learn

| Where | Command |
|---|---|
| RunPod (no screen) | `python run.py --robot zeus --video` → `robots/zeus/videos/*.mp4` |
| Your PC (screen) | `python run.py --robot zeus --gui` (reloads each new checkpoint by itself) |
| A given point | `python run.py --robot zeus --video --checkpoint 5000000` |

Before training, `--gui` shows it standing on its motors.

## B4. Evaluate

```bash
python run.py --robot zeus --evaluate
```

Survival time and speed at three commanded speeds; saved to `robots/zeus/eval/`. Walking =
20 s survived and speed close to the command.

## B5. Download everything

```bash
python run.py --robot zeus --export     # -> results/zeus_<time>.zip
```

Final policy, all checkpoints, training config, logs, reward graphs, evaluation, videos and
the robot configuration. In Jupyter open `zeus-pure-rl/results/`, right-click the zip →
**Download**, **before** you terminate the pod. On your PC: unzip into `robots/` and
`python run.py --robot zeus --gui`.

## B6. Fixing an import

Open `robots/<name>/robot.json`, change it, and run `python run.py --robot <name>` again (your edits are kept).

| Problem | Set in robot.json |
|---|---|
| Wrong feet found | `"feet": {"left": "<link>", "right": "<link>"}` |
| Robot does not stand at the zero pose | `"nominal_pose": {"knee_joint": 0.3, ...}` (radians) |
| A spring / passive joint is being driven | add it to `"locked_joints"` |
| Arms or head should not be moved by the policy | `"controlled": false` on those joints |
| Too weak / too stiff | `"effort"`, `"kp"`, `"kd"` per joint |
| Walking speed | `"task": {"v_max": 0.5}` (m/s) |

Meshes not found: keep the URDF's `package://` folder layout, or put the meshes next to the URDF.
Start over from the URDF: `--reimport`.

Private repo? Clone with a read-only GitHub token:
`git clone https://<TOKEN>@github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl`
