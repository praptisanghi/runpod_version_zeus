# QUICKSTART: make a biped walk with this folder (MuJoCo or Isaac Sim, on RunPod)

Everything below is copy-paste. The robot is **Zeus** unless you swap in your own URDF (section 2).

| | **MuJoCo** (section 3) | **Isaac Sim / Isaac Lab** (section 4) |
|---|---|---|
| Runs on | CPU (one robot per core) | GPU (4096 robots at once) |
| RunPod pod | many vCPUs (32+), any GPU | RTX GPU: RTX 4090 / L40S / A6000 |
| Code | `run.py` + `walker/` | `isaac/` |
| Tested? | yes, fresh clone: import, train, evaluate, video | written and checked without a GPU; **first real run is yours**, the checks in 4.4 come first |

---

> **Biped v2 (10 motors + springs) and the file for the robot: see [BIPED_V2.md](BIPED_V2.md).**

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
| `isaac/run.sh` | **the Isaac command**: setup, check, smoke, train, status, play, watch, zip, doctor | run |
| `isaac/check_robot.py`, `train.py`, `play.py`, `setup_isaac.sh`, `env.sh` | what `run.sh` calls | leave |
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
containing `urdf/` and `meshes/`). On the PC, in PowerShell (`runpodctl.exe`: section 4.4):

```powershell
cd $HOME\Downloads; .\runpodctl.exe send my_robot.zip
```

It prints a code. On the pod:

```bash
cd /workspace/zeus-pure-rl/examples 2>/dev/null || cd ~/zeus-pure-rl/examples
```
```bash
runpodctl receive <the code>
```
```bash
python3 -m zipfile -e my_robot.zip my_robot && ls my_robot
```

(Or with Jupyter Lab: drag the zip into `zeus-pure-rl/examples/`, then the last command.)

If `ls my_robot` shows another `my_robot` folder inside, your path is
`examples/my_robot/my_robot/urdf/...`.

Your robot gets generic motor values (from the URDF's `effort`). Zeus has hand-tuned ones.
If your robot is too weak or too stiff, see section 5.

---

## 3. MuJoCo (CPU)

### 3.1 Pod

[runpod.io/console/pods](https://www.runpod.io/console/pods) → **Deploy** → template **RunPod PyTorch**,
a pod with **many vCPUs** (32+; the GPU hardly matters), **Volume 20 GB at `/workspace`**.
Then **Connect → Web Terminal** (or Jupyter Lab → Terminal).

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
Download to your PC: `bash send.sh mujoco` and on the PC `runpodctl receive <code>` (section 4.4),
or in Jupyter Lab right-click `zeus-pure-rl/results/<zip>` → **Download**. **Then terminate the pod.**

On your PC (with a screen): unzip the export into `robots/` and `python run.py --robot zeus --gui`.

---

## 4. Isaac Sim / Isaac Lab (GPU)

**Rules that prevent most problems**
- Paste **one command at a time** and wait for it to finish.
- Every step is `bash isaac/run.sh <step>`, run **inside the `zeus-pure-rl` folder**.
  Nothing to `source` or activate.
- Each step ends with a green **PASS** / `NEXT: ...` line (do that next) or a red **FAILED** line
  (stop, run `bash isaac/run.sh doctor`, send a screenshot of both).

### 4.1 Pod

Either pod works:

| | RunPod PyTorch template | KasmVNC Isaac image (`RunpodGuide.md`) |
|---|---|---|
| GPU | **RTX 4090** / L40S / A6000 (**not** A100/H100) | same |
| Disk | container 50 GB, **volume 100 GB at `/workspace`** | container disk with **≥ 60 GB free** |
| Also set | env variable **`NVIDIA_DRIVER_CAPABILITIES` = `all`**, CUDA filter 12.8+ | nothing |
| Terminal | Connect → Web Terminal (or Jupyter Lab → Terminal) | KasmVNC desktop → terminal |
| See Isaac Sim windows (`see`, `watch`) | no (use `play` → MP4) | yes |
| Code lives in | `/workspace/zeus-pure-rl` (kept across restarts) | `/root/zeus-pure-rl` (**lost on terminate**) |

### 4.2 Get the code (once)

**KasmVNC desktop terminal only: first type this line by hand** (do not paste it), Enter:

```bash
bind 'set enable-bracketed-paste off'
```

Without it, that terminal adds hidden characters to pasted lines (`^[[200~` in front, a stray
`~` at the end): the clone then lands in a folder called `zeus-pure-rl~` and every later
`cd` fails. Type it again in every new KasmVNC terminal. The Web Terminal does not need it.

Then paste one line at a time:

```bash
cd /workspace 2>/dev/null || cd ~
```
```bash
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
```
```bash
cd zeus-pure-rl && git pull && ls isaac/run.sh
```

The last line must print `isaac/run.sh`. If it says `No such file or directory`, run `ls` and
look at the folder name. A folder `zeus-pure-rl~` means the paste added a `~`: fix it with
`mv zeus-pure-rl~ zeus-pure-rl` (typed by hand), then `cd zeus-pure-rl`.

New terminal later: `cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl` and `git pull`.

### 4.3 The steps

| # | Command | Takes | Expect |
|---|---|---|---|
| 1 | `bash isaac/run.sh setup` | ~30 min once (re-run: 1 min) | `setup PASS` |
| 2 | `bash isaac/run.sh check` | 1–10 min (first start is slow) | mass 9.917 kg, base z 0.664 m, foot forces ≈ 48 / 50 N, `check PASS` |
| 3 | `bash isaac/run.sh smoke` | ~3 min | 10 `Learning iteration` lines, `smoke PASS` |
| 4 | `bash isaac/run.sh train` | starts in 5 s, runs ~1–2 h | `training started`. Closing the tab does not stop it |
| 5 | `bash isaac/run.sh status` | instant, any time | iteration number, `Mean episode length` rising toward 1000, then `track_lin_vel` toward ~1.4 |
| 6 | `bash isaac/run.sh play` | ~2 min | `-> WALKING` (or `not walking yet`) and an MP4 |
| 7 | `bash isaac/run.sh send` | until received | prints a code like `8338-galileo-collect-fidel`: on your PC `runpodctl receive <code>` (section 4.4), **then terminate the pod** |

Optional, KasmVNC desktop only (an Isaac Sim window opens on the desktop):

| Command | Shows |
|---|---|
| `bash isaac/run.sh see` | 4 robots standing for 30 s (before training) |
| `bash isaac/run.sh watch` | 16 trained robots walking at 0.3 m/s for 60 s (`watch 0.5` = faster) |

Only the video: `bash isaac/run.sh send video`. Other commands: `bash isaac/run.sh stop` (stop training; `train` again resumes from the last
checkpoint, saved every 100 iterations), `bash isaac/run.sh play 0.5` (test at 0.5 m/s),
`bash isaac/run.sh doctor` (diagnosis), `bash isaac/run.sh` (list).

Where things are: checkpoints and videos in `isaac/logs/zeus_walk/<date_time>/`, training log in
`isaac_train.log`, each step's output in `isaac_<step>.log`.

**Own robot** (section 2): before step 2, run these once in the same folder:

```bash
./setup.sh
```
```bash
python run.py --robot examples/my_robot/urdf/my_robot.urdf
```
```bash
python isaac/make_robot_settings.py robots/<name>/robot.json
```

Then steps 2–7 as above. Back to Zeus: `python isaac/make_robot_settings.py --zeus`.

### 4.4 Download to your PC (no Jupyter needed)

On the pod, `bash isaac/run.sh send` (all results) or `bash send.sh video` / `bash send.sh mujoco`
prints a one-time code and waits. On your **Windows PC**, in PowerShell:

Once (downloads RunPod's official `runpodctl.exe` into Downloads):

```powershell
cd $HOME\Downloads; curl.exe -L -o runpodctl.exe https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-windows-amd64.exe
```

Every time (use the code the pod printed):

```powershell
cd $HOME\Downloads; .\runpodctl.exe receive 8338-galileo-collect-fidel
```

The file lands in `Downloads` (`isaac_results.zip`: checkpoints, videos, logs). The pod
terminal shows when it is done; only then terminate the pod.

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
| `cannot import name 'is_structseq_instance'` (tensordict) | `run.sh` repairs it by itself; else `bash isaac/run.sh setup` again |
| `^[[200~` in a line, or a folder named `zeus-pure-rl~` | KasmVNC paste problem: type `bind 'set enable-bracketed-paste off'` by hand, then `mv zeus-pure-rl~ zeus-pure-rl` (section 4.2) |
| `cd: /workspace: No such file or directory` | this pod has no volume: use the `... || cd ~` lines in 4.2 (the code is then in `~/zeus-pure-rl`) |
| Isaac setup: `only N GB free` | bigger container disk, or `ISAAC_ROOT=<folder with space> bash isaac/setup_isaac.sh` |
| Isaac asks to accept the EULA | use `bash isaac/run.sh ...` (it accepts it), or type `Yes` |
| Isaac: `[robot] ... not found` / `is not a movable joint` | `robot_settings.py` names don't match the URDF; regenerate it (section 2) |
| Isaac: `expected 2 feet` / contact sensor finds no bodies | in `isaac/zeus_lab/zeus_env_cfg.py` set `contact_sensor` `prim_path` to `"/World/envs/env_.*/Robot/.*/.*"` |
| any Isaac step says FAILED | `bash isaac/run.sh doctor`, send a screenshot of it and of the failed step |
| Training runs but it never walks | send the log and a `play.py`/`--video` MP4 |
| The video shows the legs passing through each other | the simulator has leg-vs-leg collision off; limit the hip roll so the legs can't move inwards (`JOINT_LIMITS`), retrain from scratch. `isaac/render_motion.py` prints `legs closest ... cm` for every recording |
| `import_isaac_policy.py` (robot side) says `OUTSIDE: board limit` / `FAILED` | the policy was trained with ballpark limits; retrain with the real settings, `LOWER_4DEC.md` section D |

Private repo? Clone with a read-only token:
`git clone https://<TOKEN>@github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl`
