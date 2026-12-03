# Quick start: teach a humanoid URDF to walk

You bring a **URDF** (with its mesh files). `run.py` does the rest:
import → look → train → evaluate → download.

> Works for **two-legged** robots that stand upright at their zero pose, +X forward, +Z up.
> Details and limits: [docs/WALKER.md](docs/WALKER.md).
>
> **Isaac Sim / Isaac Lab (GPU, thousands of robots) for Zeus:** see [isaac/README.md](isaac/README.md).

---

## 1. Set up (once)

**On RunPod or any Linux machine:**

```bash
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
cd zeus-pure-rl
./setup.sh                 # installs packages and runs a self-test
nvidia-smi                 # optional: is a GPU there?
```

Private repo? Clone with a read-only GitHub token:
`git clone https://<TOKEN>@github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl`

## 2. Import your robot

Put the URDF and its `meshes/` folder anywhere (for example `~/my_robot/`), then:

```bash
python run.py --robot ~/my_robot/urdf/my_robot.urdf
```

It prints what it found (joints, feet, standing height) and writes
`robots/<name>/robot.json`. **No code to edit.** If something is wrong, see [Fixing an import](#fixing-an-import).

No robot yet? Use the example: `--robot examples/simple_biped.urdf`.
Zeus (8-DoF biped) is included: `--robot examples/zeus_description/urdf/zeus.urdf`.

## 3. Look at it (needs a screen)

```bash
python run.py --robot my_robot --gui
```

Before training, it just stands on its motors. After `--robot <file>.urdf` once, you can use the short name (`my_robot`).

## 4. Train (headless, uses every CPU core + the GPU)

```bash
nohup python run.py --robot my_robot --train > train.log 2>&1 &
tail -f train.log          # Ctrl-C stops watching, not training
```

- Default: 30 M steps. Change with `--steps 50000000`.
- **Stopped or the pod restarted? Run the same command again. It resumes.**
- In the log, watch `ep_rew_mean` and `walk/episode_s` (seconds before falling) go up.

## 5. Watch it learn

| Where | Command |
|---|---|
| Your PC (screen) | `python run.py --robot my_robot --gui` (reloads each new checkpoint by itself) |
| RunPod (no screen) | `python run.py --robot my_robot --video` → `robots/my_robot/videos/*.mp4` |
| A given point | `python run.py --robot my_robot --video --checkpoint 5000000` |

Videos at 1 M, 5 M and 15 M steps show it go from falling, to standing, to stepping.

## 6. Evaluate

```bash
python run.py --robot my_robot --evaluate
```

Prints survival time and speed at three commanded speeds; saves `robots/my_robot/eval/`.

## 7. Download everything

```bash
python run.py --robot my_robot --export     # -> results/my_robot_<time>.zip
```

The zip has the final policy, all checkpoints, training config, logs, reward graphs,
evaluation results, videos and the robot configuration.

**From RunPod to your PC:** in JupyterLab's file browser open `zeus-pure-rl/results/`,
right-click the zip → **Download**. Do this **before** you terminate the pod.

To view the results on your PC: unzip into `robots/` and run `python run.py --robot my_robot --gui`.

---

## RunPod, copy-paste

1. [runpod.io/console/pods](https://www.runpod.io/console/pods) → **Deploy**. Template **RunPod PyTorch**.
   Pick a GPU **with many vCPUs** (the simulator runs on the CPU). Set **Volume** to `/workspace`, 20 GB.
2. **Connect → Start Web Terminal** (or JupyterLab → Terminal), then:

```bash
cd /workspace
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
cd zeus-pure-rl && ./setup.sh
```

3. Upload your URDF + meshes with JupyterLab (drag and drop into `/workspace/my_robot/`), then:

```bash
python run.py --robot /workspace/my_robot/urdf/my_robot.urdf
nohup python run.py --robot my_robot --train > train.log 2>&1 &
tail -f train.log
```

4. Later (or after a restart): `cd /workspace/zeus-pure-rl` and repeat the `nohup` line to resume.
5. `python run.py --robot my_robot --evaluate --video --export`, download the zip (step 7), **then terminate the pod**.

No GUI window on RunPod: use `--video` there and `--gui` on your PC.

---

## Fixing an import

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
