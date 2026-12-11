# CLAUDE.md: zeus-pure-rl

Trains bipeds (Zeus by default: 8 driven joints, 9.917 kg) to walk with RL. The work is done on
the user's **Windows PC** (this checkout). The code **runs on Linux RunPod pods**, where Claude
cannot run anything: the user pastes commands there and reports back with output or screenshots.

## Token rules (follow them)

- **Don't open** `examples/zeus_description/meshes/*.stl`, `*.npz`, `*.pkl`, `*.zip`,
  `model/zeus_fast.xml` (460 KB of vertices), `experiments/*/eval/*.json|tsv`, `ZEUS_DOWNLOAD/`,
  `robots/`, `results/`. To check a fact in them, use `grep`/`head`.
- **Skip unless the task is about them:** `RunpodGuide.md` (559 lines, a different Isaac set-up),
  `zeus_team_pipeline_v1/`, `experiments/`, `README.md` §6 (benchmarks).
- This file maps the repo. Read only the one file the task touches, and only the lines you need
  (`grep -n` first, then a line range). Don't re-read a doc to check what this file already says.
- For logs the user pastes, look at the first `Error`/`Traceback`/`FAIL`/`STOP` line, not the
  crash-reporter noise after it.
- Keep replies short: give the fix, the one command to paste, and what output to expect.

## Three separate pipelines (never mix them on one pod)

| | **A. Isaac Lab (main, current)** | **B. MuJoCo generic** | **C. MuJoCo Zeus-only (legacy)** |
|---|---|---|---|
| Entry | `zeus_isaac.sh` → `isaac/run.sh <step>` | `run.py` + `walker/` | `train.py`, `eval.py`, `env/zeus_pure_env.py` |
| Robot | any URDF via `isaac/zeus_lab/robot_settings.py` | any biped URDF → `robots/<name>/robot.json` | Zeus hard-coded, `model/zeus_fast.xml` |
| Hardware | RTX GPU (4096 robots in parallel) | many vCPUs, one sim per core | many vCPUs; Docker/GHCR/GCP scripts |
| Stack | Isaac Sim 5.1, Isaac Lab 2.3.2, torch 2.7.0 cu128, rsl_rl, Python 3.11 venv | mujoco 3, SB3 PPO | same as B |
| Docs | `QUICKSTART.md` §4, `isaac/README.md` | `QUICKSTART.md` §3, `docs/WALKER.md` | `README.md` |

`RunpodGuide.md` + `zeus_team_pipeline_v1/` describe a **fourth, older** set-up (Isaac Sim 6.1 /
Isaac Lab 3.0-EA, GUI import, needs `NEXUS_RESULTS.zip`). It is superseded by A. Don't change it.

## Pipeline A end to end (Isaac, what the user runs now)

The pod has an RTX 4090/L40S/A6000 (not A100/H100: no RT cores), Ubuntu 22.04+, and
`NVIDIA_DRIVER_CAPABILITIES=all`. The volume is at `/workspace`, or `~` when there is none.

```
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl
bash zeus_isaac.sh          # runs everything below in the background; re-run = resume
```
`zeus_isaac.sh` (uncommitted as of 2026-12-05) runs these stages, with markers in `isaac/.state/*.ok`:

| Stage | `isaac/run.sh` step | Calls | PASS looks like |
|---|---|---|---|
| 1 install | `setup` | `isaac/setup_isaac.sh` → `$ROOT/isaac-env`, `$ROOT/IsaacLab` (~30 min, ~40 GB) | `setup PASS` |
| 2 robot check | `check` | `isaac/check_robot.py --headless` | mass 9.917 kg, base z 0.664 m, foot forces ≈48/50 N, `[check] PASS` |
| 3 smoke | `smoke` | `isaac/train.py --num_envs 256 --max_iterations 10 --run_name smoke` | 10 iterations, `smoke PASS` (the `_smoke` dir is deleted) |
| 4 train | `train` | `isaac/train.py --headless [--resume]`, nohup, pid in `isaac/.train.pid` | `Mean episode length`→1000, `track_lin_vel`→~1.4 |
| 5 verdict | `play 0.3` / `0.5` | `isaac/play.py --headless --video` (32 robots, 15 s) | `-> WALKING` (≤10 % fell, speed ≥60 % of the command) + MP4 |

Other commands: `status`, `stop`, `see`/`watch` (an Isaac window, KasmVNC desktop only), `zip`,
`send [video]` (→ `send.sh`, runpodctl one-time code; on the PC: `runpodctl.exe receive <code>`),
`doctor` (versions, GPU, the last errors in each `isaac_<step>.log`).
Outputs: `isaac/logs/zeus_walk/<date_time>/model_<it>.pt` (every 100 iterations) and `videos/`;
logs `isaac_<step>.log` and `zeus_isaac.log` in the repo root. `isaac/generated/` holds the rewritten URDF.

**Code flow:** `robot_settings.py` (robot values) → `asset.py` (writes `isaac/generated/robot_isaac.urdf`
with absolute mesh paths and locked joints welded; merges fixed joints; self-collision off) →
`zeus_env_cfg.py` (all task numbers: timing 200 Hz physics / 50 Hz policy, commands, reward weights,
fall height) → `zeus_env.py` (DirectRLEnv: obs `14+3N`, action = nominal + 0.5 rad × a) →
`agents.py` (PPO 256-128-128, 1500 iterations) → `__init__.py` registers `Zeus-Walk-v0`.

**Active robot (2026-12-06): Lower_4Dec** (`examples/lower_4dec/`, `robot_settings_lower_4dec.py`, guide `LOWER_4DEC.md`):
8 motors + 4 springs, 10.28 kg, URDF faces +Y with base origin at the floor -> `BASE_YAW=pi/2`, `BASE_ORIGIN=(-0.01,0,0.69)`;
URDF joint names don't match legs (Revolute_11 = LEFT hip), right-leg joints mirrored -> per-joint limits/pose,
`JOINT_LABELS` (exported to manifest), `knee_flex_sign [-1,1]`. Directions measured by moving joints in MuJoCo.
Previous: **biped v2 (2026-12-05)** (`examples/biped_v2/`, 10 motors + 4 simulated springs, `BASE_YAW=pi`
because the URDF faces -X, ballpark `JOINT_LIMITS`, no lin-vel obs, obs noise). Settings: `robot_settings_biped_v2.py`;
switch with `make_robot_settings.py --use biped_v2|zeus`. Logs/state are per robot (`isaac/logs/<urdf stem>_walk`,
`isaac/.state/<stem>/`). Stage 6 `run.sh export` → `isaac/export_policy.py` (torch only) → `isaac/export/<robot>_<it>{/,.zip}`
with `deploy/run_policy.py` (numpy-only Pi runner; team fills in its `Hardware` class) + `policy.npz` + `manifest.json`.
User guide: `BIPED_V2.md`. Zeus deployment is different (residual bundle, `experiments/z2_hwobs`).

**Changing the robot:** edit only `isaac/zeus_lab/robot_settings.py`, or generate it:
`python run.py --robot <urdf>` then `python isaac/make_robot_settings.py robots/<name>/robot.json`.
`--zeus` restores it from `robot_settings_zeus.py` (keep these two in sync when tuning Zeus).

## Pipelines B and C (short)

- **B:** `./setup.sh` (runs `run.py --selftest`) → `python run.py --robot <urdf>` (import:
  `walker/robot.py` writes `robots/<name>/{robot.json,robot.xml,meshes}`) → `--train` (`walker/train.py`)
  → `--evaluate`/`--video`/`--gui` (`walker/play.py`) → `--export` (`walker/export.py` → `results/*.zip`).
  The user tunes the robot in `robot.json`. The model is rebuilt on the next run; `--reimport` drops the edits.
- **C:** `python train.py --run X` / `python eval.py --run X`, output in `runs/X/`. Resumes from the newest
  checkpoint. SIGTERM saves a checkpoint. Docker image (`Dockerfile`, entry `scripts/runpod_start.sh`).
  **Every push to `main` builds and pushes the GHCR image** (`.github/workflows/docker.yml`).

## Invariants: don't break these

- In `isaac/*.py`, every `isaaclab*`/`rsl_rl`/torch-sim import must come **after** `AppLauncher(...)`.
  Package checks in shell use `importlib.util.find_spec`, never `import`. Importing needs the running simulator.
- Isaac scripts must find `$ROOT` the same way everywhere: `$ISAAC_ROOT` → `/workspace` if it exists → `$HOME`
  (`setup_isaac.sh`, `env.sh`, `run.sh`).
- Pin `tensordict>=0.8,<0.9` (torch 2.7). `run.sh need_env` repairs it by itself.
- Checkpoint pickers skip `_smoke` runs (`run.sh latest_ckpt`, `train.py newest_checkpoint`, `zeus_isaac.sh last_iter`).
- `.sh`/`.py`/`Dockerfile` stay **LF** (`.gitattributes`). Windows CRLF breaks bash on the pod (`$'\r'`).
- Pipeline C behaviour must not change: `python tests/golden.py check` has to pass (the Docker build runs it).
- Commands in user-facing docs: **one per line or block**, `cd /workspace/... 2>/dev/null || cd ~/...`
  fallbacks, and each step ends with a green PASS/NEXT or a red FAILED line.
- Stand heights don't match across pipelines: Isaac measures 0.664 m (`STAND_HEIGHT`), the MuJoCo import
  computes 0.7134 m from the mesh geometry, and the legacy reward uses 0.6643. Don't change one to
  match another without a measurement.

## Testing locally (Windows, no GPU)

Isaac code can only be syntax-checked here: `python -m py_compile isaac/*.py isaac/zeus_lab/*.py`;
`bash -n isaac/run.sh zeus_isaac.sh`. MuJoCo: `pip install -r requirements-dev.txt`,
`python run.py --selftest`, `pytest tests`, `python tests/golden.py check`.
Real verification happens on the pod: the user runs the step and pastes the result.

## Issues hit while configuring → fix (keep this list updated)

When the user reports a new failure and it gets fixed, **add a row here** (symptom → cause → where
it was fixed), and put the user-facing version in the `QUICKSTART.md` §6 troubleshooting table.
Before you debug, check whether the symptom is already listed.

| Symptom | Cause | Fix / where |
|---|---|---|
| `libGLX_nvidia.so.0 missing`, Vulkan / `Failed to create any GPU devices` | pod lacks graphics driver libs | pod env `NVIDIA_DRIVER_CAPABILITIES=all`, restart; checked in `setup_isaac.sh` |
| Vulkan errors on A100/H100 | no RT cores | use an RTX 4090 / L40S / A6000 |
| `GLIBC < 2.35` | old image | Ubuntu 22.04+ template |
| `cd: /workspace: No such file` | pod without a volume | `$HOME` fallback in all scripts (commit 9ce1421) |
| setup "ok" but an `isaaclab_*` package missing | `isaaclab.sh --install` skips quietly | per-package `pip install -e` loop in `setup_isaac.sh` |
| setup check fails importing `isaaclab` | import needs the simulator (pxr) | `find_spec` check |
| `flatdict` build fails (pkg_resources) | setuptools ≥81 | `setuptools<81`, `--no-build-isolation` |
| `cannot import name 'is_structseq_instance'` | tensordict too new for torch 2.7 | pin `<0.9`; auto-repair in `run.sh` |
| EULA prompt hangs | Kit wants acceptance | `OMNI_KIT_ACCEPT_EULA=YES` (set by `run.sh`/`env.sh`) |
| `^[[200~` in commands, folder `zeus-pure-rl~` | KasmVNC bracketed paste | type `bind 'set enable-bracketed-paste off'`; `mv zeus-pure-rl~ zeus-pure-rl` |
| can't download results without Jupyter | KasmVNC image has no Jupyter | `send.sh` + runpodctl codes (commit 0b0ab97) |
| `expected 2 feet` / ContactSensor no prims | importer nested links | `contact_sensor.prim_path="/World/envs/env_.*/Robot/.*/.*"` in `zeus_env_cfg.py` |
| (prevented) leg-vs-leg contact at rest | Zeus ankle meshes overlap by 23 mm in the standing pose | self-collision off in `asset.py`; don't turn it on |
| robot too weak / sags | URDF `effort="25"` placeholders | hand-tuned `ACTUATORS` in `robot_settings.py` |
| `$'\r': command not found` | CRLF from Windows | `.gitattributes` eol=lf; `sed -i 's/\r$//' *.sh` |
| setup stops `only N GB free` | <40 GB in `$ROOT` | bigger disk or `ISAAC_ROOT=<dir>` (`FORCE=1` to override) |
| biped v2 check FAIL: tilts (upright ~0.75), base z bounces 0.34-0.45 | ankle kp 20 < m*g*h/2 ~30 N*m/rad (inverted pendulum) | ankle kp 60, hip roll kp 60 in `robot_settings_biped_v2.py` |
| `play` / `watch` segfault (core dumped), "ECC Errors" in crash log, training fine | rendering/camera crashes on that pod (GPU) | `run.sh play` reruns without `--video`, `run.sh watch` falls back to `--record`; video: `play.py --headless --record m.npz` on the pod, `isaac/render_motion.py m.npz` on the PC (MuJoCo) |
| biped v2 walks stiff-legged: knees locked at +0.05 stop, 5 cm foot lift, roll joints at limits | rewards only asked for speed + survival | `REWARDS` in `robot_settings_biped_v2.py`: feet_clearance, gait_phase, knee_straight (new terms in `zeus_env.py`), retrain from scratch |
| Lower_4Dec video: legs pass through each other (shins overlap 6 cm, 37 % of frames) | lower legs only 1 cm (ankles) / 2.5 cm (shins) apart in the CAD; policy rolled hips inwards 0.27 rad; self-collision is off | hip roll limits outwards only `(0, 0.4)` / `(-0.4, 0)` + nominal 0.02 out in `robot_settings_lower_4dec.py` (3000 random poses: min gap 1.0 cm); `render_motion.py` prints the leg gap |
| policy outputs in the 100s (bang-bang, every joint at a target limit), saturating torque | penalties can be traded for reward | CaT (constraints as terminations) in `zeus_env.py` `_cat_terminations`, on via `REWARDS["cat_enable"]`; limits: effort, velocity, JOINT_LIMITS, action ±1; off in `play.py` |
| CaT on but actions still in the 100s (98 % beyond ±1), Lower_4Dec hopped, 0.12 m/s | paper's running-max normaliser c_max grew with the violations, delta fell to ~0.002 | fixed `cat_scale` in `zeus_env_cfg.py` (full p_max at torque/speed 25 % over, 0.05 rad, action 1.5) |
| Lower_4Dec CaT run hopped (56 % flight), drifted 1 m sideways, 0.12 m/s | CaT terminations + asymmetric policy | CaT off (`cat_enable` False); mirror data augmentation `zeus_lab/symmetry.py` via `RslRlSymmetryCfg` in `agents.py` (`MIRROR` in settings, verified 0.2 mm in MuJoCo; `ZEUS_SYMMETRY=0` disables); `[play] symmetry:` line |
| user wants to watch training; video/play crashes on the pod | rendering on a faulty GPU (ECC) | `VIEW=1 bash zeus_isaac.sh` trains in a window (run.sh train without `--headless`), falls back to headless resume if it dies; new pod if it crashes |
| Lower_4Dec run 4 refused by the Zeus 8-DOF board: targets up to 88 deg hip / 123 deg knee (board ~40 / 53 deg, residual <= 0.1 turn), actions median 17 | ballpark limits/gains | real `g_joint_limit` (our signs, zeus = S*ours, S=[-1,1,-1,1,1,1,1,-1]), gains 150/12, 60/4, 30/1.2, real drives in `robot_settings_lower_4dec.py`; `rew_action_saturation`, `action_delay_max` in `zeus_env.py`; Pi side `zeus_8dof_deploy/.../isaac_policy.py` + `import_isaac_policy.py` (refuses out-of-limit policies) + `make_stand_gait.py` (constant stance gait table, reflash) |
| Lower_4Dec: no robot access, first Zeus 8-DOF walk stalled (hips 7-10 deg short), IMU loose, joint zeros off up to 5 deg | sim had 0.05 N*m friction, perfect sensors | sim-to-real terms in `zeus_env.py`/`zeus_env_cfg.py` (all off by default): `joint_friction` (Coulomb, feed-forward effort), `kp_scale`/`kd_scale`, `joint_offset` (obs + drive target), `gravity_bias`, `push_vel`; values from zeus_8dof_deploy bring-up notes in `robot_settings_lower_4dec.py`; `cmd_vx` (0, 0.4) via REWARDS, read by `export_policy.cfg_value` |
| Lower_4Dec sim-to-real run (2026-12-08, 3000 it): ep. length 950 but play 0.3 -> 0.03 m/s, 5/32 fell, feet up 5-10 %; MuJoCo falls in 1.5 s; actions 73 % beyond 1 | full gearbox friction (hip 15.5 N*m) from step 0: learned to shuffle, never to walk | `friction_ramp_iters` 1000 (friction x it/1000, ITERS=2000, in `_reset_idx`; train.py restores the step counter on resume), `rew_action_saturation` -0.2; play.py uses full friction |
| Kit crash 139 / TfNotice (old 6.1/3.0-EA set-up only) | standalone `usd-core` conflicts | see `RunpodGuide.md` §3.1; not relevant to pipeline A |

**Done 2026-12-07:** Lower_4Dec walks symmetrically (run 2026-12-07_14-56-32, model_2498: WALKING 0.491 m/s, 0/32 fell, flight 0.1 %, L/R air 50.2/49.8 %, drift -0.001 m/s, legs >= 2.4 cm apart). Recipe: hip roll outwards only + mirror symmetry + biped v2 round-3 rewards, CaT off. Motors/limits/springs are still ballpark.

**Open as of 2026-12-05:** in Isaac the robot check has been measured (stands at 0.664 m). A full
1500-iteration training run with a WALKING verdict has not been confirmed yet. If training
fails to walk, look first at the reward weights in `zeus_env_cfg.py` and at the joint signs and
forward axis (+X of `base_link`).
