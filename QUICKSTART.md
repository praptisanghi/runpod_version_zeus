# QUICKSTART: make a biped walk with this folder (MuJoCo or Isaac Sim, on RunPod)

Everything below is copy-paste. The robot is **Zeus** unless you swap in your own URDF (section 2).

| | **MuJoCo** (section 3) | **Isaac Sim / Isaac Lab** (section 4) |
|---|---|---|
| Runs on | CPU (one robot per core) | GPU (4096 robots at once) |
| RunPod pod | many vCPUs (32+), any GPU | RTX GPU: RTX 4090 / L40S / A6000 |
| Code | `run.py` + `walker/` | `isaac/` |
| Tested? | yes, fresh clone: import, train, evaluate, video | written and checked without a GPU; **first real run is yours**, the checks in 4.4 come first |

---

## 1. What is in this folder

**Used in this quick start**

| Path | What it is | You... |
|---|---|---|
| `examples/zeus_description/` | Zeus: `urdf/zeus.urdf` + `meshes/*.stl` | keep; your own robot goes next to it (section 2) |
| `examples/simple_biped.urdf` | 10-joint test robot without meshes | use it to test the pipeline |
| `run.py`, `walker/`, `setup.sh` | MuJoCo: import any biped URDF, train, evaluate, video, export | run, don't edit |
| `robots/<name>/robot.json` | made by the MuJoCo import: joints, feet, height, gains | **edit** to fix an import (section 5) |
| `isaac/zeus_lab/robot_settings.py` | the robot for Isaac (URDF path, joints, feet, height, motors) | **the one Isaac file to replace** for another robot (section 2) |
| `isaac/zeus_lab/robot_settings_zeus.py` | copy of the hand-tuned Zeus settings | keep (restore with `--zeus`) |
| `isaac/make_robot_settings.py` | writes `robot_settings.py` from a `robot.json` | run |
| `isaac/setup_isaac.sh`, `isaac/env.sh` | install / activate Isaac Sim 5.1 + Isaac Lab 2.3.2 | run |
| `isaac/check_robot.py`, `train.py`, `play.py` | Isaac: pre-flight check, training, walking test + video | run |
| `isaac/zeus_lab/zeus_env*.py`, `asset.py`, `agents.py` | Isaac task: reward, observations, PPO | don't edit (reward weights: `zeus_env_cfg.py`) |

**Not used here** (leave as they are)

| Path | What it is |
|---|---|
| `train.py`, `eval.py`, `env/`, `model/zeus_fast.xml`, `tests/`, `tools/`, `scripts/`, `Dockerfile`, `README.md` | the older **Zeus-only** MuJoCo trainer (8 joints hard-coded; cannot take another URDF) and its Docker/cloud scripts |
| `RunpodGuide.md`, `zeus_team_pipeline_v1/` | a different Isaac set-up (Isaac Sim 6.1 / Isaac Lab 3.0-EA, GUI import, needs `NEXUS_RESULTS.zip`). Do not mix with section 4 on one pod |
| `experiments/` | earlier hardware-observation experiment and its results |

Created while you work (not in git): `robots/` and `results/` (MuJoCo), `isaac/logs/` and
`isaac/generated/` (Isaac).

---

## 2. Your own robot: which files to replace

Your robot must be a **biped** (two feet), standing upright at its zero pose (or give a
standing pose, section 5), **+X forward, +Z up**, meshes STL/OBJ (DAE works too).

| Step | MuJoCo | Isaac |
|---|---|---|
| Put the robot in the folder | `examples/my_robot/urdf/my_robot.urdf` + `examples/my_robot/meshes/` (any folder works; keep the URDF's `package://` layout) | same |
| Import | `python run.py --robot examples/my_robot/urdf/my_robot.urdf` → `robots/<name>/robot.json` | same import, then `python isaac/make_robot_settings.py robots/<name>/robot.json` → rewrites `isaac/zeus_lab/robot_settings.py` |
| Code to edit | none | none |
| Back to Zeus | `--robot zeus` | `python isaac/make_robot_settings.py --zeus` |

`<name>` is the `<robot name="...">` in your URDF (Zeus: `zeus`). The import prints it.

**Getting your robot onto the pod:** zip the robot folder on your PC (`my_robot.zip`
containing `urdf/` and `meshes/`), then in Jupyter Lab drag it into
`zeus-pure-rl/examples/`, and in the terminal:

```bash
cd /workspace/zeus-pure-rl/examples 2>/dev/null || cd ~/zeus-pure-rl/examples
python -m zipfile -e my_robot.zip my_robot && ls my_robot
```

If `ls my_robot` shows another `my_robot` folder inside, your path is
`examples/my_robot/my_robot/urdf/...`.

Your robot gets generic motor values (from the URDF's `effort`). Zeus has hand-tuned ones.
If your robot is too weak or too stiff, see section 5.

---

## 3. MuJoCo (CPU)

### 3.1 Pod

[runpod.io/console/pods](https://www.runpod.io/console/pods) → **Deploy** → template **RunPod PyTorch**,
a pod with **many vCPUs** (32+; the GPU hardly matters), **Volume 20 GB at `/workspace`**.
Then **Connect → Jupyter Lab → Terminal**.

### 3.2 Install (once, ~3 min)

```bash
cd /workspace 2>/dev/null || cd ~
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
```

```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
./setup.sh
```

Ends with `[selftest] ... ok` and `[setup] ok`. Already cloned? `git pull` in that folder. No `/workspace` on the pod: the code is in `~/zeus-pure-rl`.

### 3.3 Import the robot

```bash
python run.py --robot examples/zeus_description/urdf/zeus.urdf
```

Expected: `zeus: 9.917 kg, stands 0.7134 m, 8 joints (8 driven by the policy), feet left_foot / right_foot`
and `locked (passive) joints: ...4 springs`. Own robot: use its URDF path instead. From now on
the short name works: `--robot zeus`.

### 3.4 Train

```bash
nohup python run.py --robot zeus --train > train.log 2>&1 &
tail -f train.log            # Ctrl-C stops watching, not training
```

30 M steps by default (`--steps 50000000` for more). Short progress view:

```bash
grep -E "total_timesteps|episode_s|speed" train.log | tail -3
```

- `walk/episode_s` = seconds before falling (max 20). Goes up first: it learns to stand.
- `walk/speed` = forward speed. **Walking = `speed` near the command (0.2–0.4 m/s) with
  `episode_s` at 20.** Near 0 with `episode_s` 20 = standing still, not walking yet.
- Pod stopped? Run the same `nohup` line again: it resumes from the last checkpoint.
- Killed without an error (out of memory)? add `--envs 8`.

### 3.5 Watch, measure, download

```bash
python run.py --robot zeus --video        # MP4 of the newest checkpoint -> robots/zeus/videos/
python run.py --robot zeus --evaluate     # survival + speed at 3 commanded speeds -> robots/zeus/eval/
python run.py --robot zeus --export       # everything in one zip -> results/zeus_<time>.zip
```

`--video` and `--evaluate` work while training runs. An earlier point: `--checkpoint 5000000`.
Download in Jupyter Lab: open `zeus-pure-rl/results/` (or `robots/zeus/videos/`) →
right-click → **Download**. **Then terminate the pod.**

On your PC (with a screen): unzip the export into `robots/` and `python run.py --robot zeus --gui`.

---

## 4. Isaac Sim / Isaac Lab (GPU)

### 4.1 Pod

[runpod.io/console/pods](https://www.runpod.io/console/pods) → **Deploy**:

| Setting | Value |
|---|---|
| GPU | **RTX 4090** (or L40S, RTX 6000 Ada, A6000). **Not** A100/H100 (no RT cores: Isaac Sim does not run) |
| CUDA filter | **12.8 or newer** |
| Template | **RunPod PyTorch**, Ubuntu 22.04 or newer |
| Container disk / Volume | **50 GB / 100 GB at `/workspace`** |
| Environment variable | **`NVIDIA_DRIVER_CAPABILITIES` = `all`** (Edit Template → Environment Variables) |

Without that variable Isaac Sim cannot start (the setup script checks and stops with a
message). Then **Connect → Jupyter Lab → Terminal**.

### 4.2 Install (once, ~30 min, ~40 GB)

Paste the lines **one block at a time** (they work with or without a `/workspace` volume:
without one, e.g. on the KasmVNC Isaac image of `RunpodGuide.md`, everything goes to `/root`).

```bash
cd /workspace 2>/dev/null || cd ~
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
```

```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
git pull
bash isaac/setup_isaac.sh 2>&1 | tee isaac_setup.log
```

Ends with `[isaac-setup] ok`. It first prints where it installs and how much disk is free,
and stops if it is under 40 GB. Installed into `/workspace` (or `/root`); with a volume, a pod
restart keeps it and you skip this step.

**Own robot only** (Zeus is already set up, skip this): import it with the MuJoCo tools first.
Run this in a terminal *before* `source isaac/env.sh` (MuJoCo and Isaac use separate Pythons):

```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
./setup.sh                                                        # MuJoCo tools, ~3 min
python run.py --robot examples/my_robot/urdf/my_robot.urdf        # -> robots/<name>/robot.json
python isaac/make_robot_settings.py robots/<name>/robot.json      # -> isaac/zeus_lab/robot_settings.py
```

### 4.3 Every new terminal

```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl; source isaac/env.sh
```

### 4.4 Two checks before the long run (~10 min; the first Isaac start alone takes 5–10)

```bash
python isaac/check_robot.py --headless                                  # must end with PASS
python isaac/train.py --headless --num_envs 256 --max_iterations 10     # must finish 10 iterations
```

`check_robot.py` holds the robots on their standing pose for 4 s and prints mass (Zeus
9.917 kg), base height (Zeus settles at 0.664 m), foot forces (Zeus ≈ 48 / 50 N) and
`PASS`/`FAIL`. The many `[isaacsim.asset.importer.urdf] ... merged` / `IMU-1 is not a valid usd
path` warnings are normal.

`--headless` means **no window**: nothing appears on screen, results are printed. On a pod with
a desktop (KasmVNC) you can watch instead, from the **desktop** terminal:
`python isaac/check_robot.py --seconds 30` (an Isaac Sim window opens and shows the robots). If either check fails, stop and keep the output
(`python isaac/check_robot.py --headless 2>&1 | tee check.log`); see section 6.

### 4.5 Train (~1–2 h on an RTX 4090, estimated)

```bash
nohup python isaac/train.py --headless > isaac_train.log 2>&1 &
tail -f isaac_train.log                    # Ctrl-C stops watching, not training
```

4096 robots, 1500 iterations, a checkpoint every 100 in `isaac/logs/zeus_walk/<date_time>/`
(own robot: `isaac/logs/<urdf name>_walk/`). Short progress view:

```bash
grep -E "Learning iteration|Mean episode length|track_lin_vel" isaac_train.log | tail -3
```

`Mean episode length` rises toward 1000 (= 20 s without falling), then
`Episode_Reward/track_lin_vel` rises toward ~1.4 (= it follows the commanded speed).

- Pod restarted: 4.3, then `nohup python isaac/train.py --headless --resume > isaac_train.log 2>&1 &`
- CUDA out of memory: add `--num_envs 2048`.

### 4.6 Is it walking? (verdict + video)

```bash
python isaac/play.py --headless --video --vx 0.3
```

Prints e.g. `v_cmd 0.30 m/s: mean forward speed +0.27 m/s, 0/32 fell in 15 s -> WALKING`
(WALKING = at most 10 % fell and speed ≥ 60 % of the command) and saves an MP4 in
`isaac/logs/zeus_walk/<run>/videos/`. Works while training runs. Also try `--vx 0.5`, or an
earlier checkpoint: `--checkpoint isaac/logs/zeus_walk/<run>/model_500.pt`.

Pod with a desktop (KasmVNC)? In its desktop terminal, leave out `--headless --video` to watch
the robots live in the Isaac Sim window: `python isaac/play.py --vx 0.3`.

### 4.7 Download, then terminate

```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
python -m zipfile -c isaac_results.zip isaac/logs && ls -lh isaac_results.zip
```

Jupyter Lab → `zeus-pure-rl/isaac_results.zip` → right-click → **Download** (no Jupyter, e.g.
KasmVNC only: use the pod's SSH/`scp`, or upload it to Drive from the pod's browser). Then RunPod →
**Terminate** the pod (a stopped pod still bills its volume).

---

## 5. Tuning your robot

**MuJoCo:** edit `robots/<name>/robot.json`, then run any `run.py --robot <name> ...` command:
the model is rebuilt with your edits. Start over from the URDF with `--reimport`.

| Problem | In robot.json |
|---|---|
| Wrong feet found | `"feet": {"left": "<link>", "right": "<link>"}` |
| Does not stand at the zero pose | `"nominal_pose": {"<joint>": 0.3, ...}` (rad) |
| A spring / passive joint is driven | add it to `"locked_joints"` |
| A joint should not be moved by the policy | `"controlled": false` on that joint |
| Too weak / too stiff | `"effort"`, `"kp"`, `"kd"` per joint |
| Walking speed range | `"task": {"v_max": 0.5}` (m/s) |

**Isaac:** after editing `robot.json`, re-run `python isaac/make_robot_settings.py robots/<name>/robot.json`,
or edit `isaac/zeus_lab/robot_settings.py` directly (`JOINT_NAMES`, `LOCKED_JOINTS`,
`NOMINAL_POSE`, `FEET`, `BASE_BODY`, `STAND_HEIGHT`, `FALL_HEIGHT`, `ACTUATORS` kp/kd/effort).
Command speeds and reward weights: `isaac/zeus_lab/zeus_env_cfg.py`. Train from scratch after any change.

---

## 6. When something goes wrong

| Symptom | Do |
|---|---|
| `--robot ...: no such URDF file` | wrong path; `ls examples/*/urdf/` |
| MuJoCo import: `mesh files not found` | keep the URDF's `package://` folder layout, or put `meshes/` next to the URDF |
| MuJoCo training dies silently | out of memory: `--envs 8` |
| Isaac setup: `libGLX_nvidia.so.0 missing` / Vulkan errors | add `NVIDIA_DRIVER_CAPABILITIES=all` to the pod, restart, re-run 4.2 |
| Isaac setup: `GLIBC ... < 2.35` | template with Ubuntu 22.04+ |
| `cannot import name 'is_structseq_instance'` (tensordict) | `pip install "tensordict>=0.8,<0.9"` (after `source isaac/env.sh`); `setup_isaac.sh` does this now |
| `cd: /workspace: No such file or directory` | this pod has no volume: use the `... || cd ~` lines in 4.2 (the code is then in `~/zeus-pure-rl`) |
| Isaac setup: `only N GB free` | bigger container disk, or `ISAAC_ROOT=<folder with space> bash isaac/setup_isaac.sh` |
| Isaac asks to accept the EULA | `source isaac/env.sh` first, or type `Yes` |
| Isaac: `[robot] ... not found` / `is not a movable joint` | `robot_settings.py` names don't match the URDF; regenerate it (section 2) |
| Isaac: `expected 2 feet` / contact sensor finds no bodies | in `isaac/zeus_lab/zeus_env_cfg.py` set `contact_sensor` `prim_path` to `"/World/envs/env_.*/Robot/.*/.*"` |
| `check_robot.py` says FAIL | keep its full output and send it; usually standing height, feet or motor values |
| Training runs but it never walks | send the log and a `play.py`/`--video` MP4 |

Private repo? Clone with a read-only token:
`git clone https://<TOKEN>@github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl`
