# Biped v2: from the new URDF to the file that runs on the robot

This guide takes the new robot (`examples/biped_v2/`: 10 motors, 4 springs, 13.51 kg) through
three stages:

1. **Training** on a RunPod GPU pod (Isaac Lab, about 2 h).
2. **Export**, which makes `biped_urdf_<it>.zip`.
3. **The robot team** runs `run_policy.py` from that zip on the Raspberry Pi.

Run one command per box and wait for its last line before you go on.

## What is already set up in the repo

| What | Where |
|---|---|
| URDF + meshes + specs | `examples/biped_v2/` |
| Robot settings (active now) | `isaac/zeus_lab/robot_settings.py` (copy of `robot_settings_biped_v2.py`) |
| Springs | Simulated at 60–70 N·m/° and drawn again for every spring at every episode start. Damping 0.5–5 (ballpark). |
| Motors | 80 % of peak torque and speed, per the README |
| Joint limits | **Ballpark** (the URDF has none). Edit `JOINT_LIMITS` in the settings file. |
| Forward direction | The URDF faces −X. `BASE_YAW = pi` turns it so that the policy's +X is forward. |
| Program for the robot | `deploy/run_policy.py`. It is copied into the export zip with `policy.npz` and `manifest.json`. |

The policy uses only what the real robot can measure (IMU and joint encoders). It does not use
the body's speed.

## A. On the pod (RunPod)

**A1.** Use a pod with an RTX 4090 / L40S / A6000, at least 60 GB of disk, and the environment
variable `NVIDIA_DRIVER_CAPABILITIES=all`. The pod you used before is fine.

**A2.** In the KasmVNC terminal, type this line **by hand**. Pasting adds `^[[200~`.
```bash
bind 'set enable-bracketed-paste off'
```

**A3.** Get the code. If you already have `zeus-pure-rl` on the pod:
```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
```
```bash
git fetch origin && git reset --hard origin/main
```
Your trained logs and the Isaac install are not touched; only the code files are updated.

If you don't have it yet:
```bash
cd /workspace 2>/dev/null || cd ~
```
```bash
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl && cd zeus-pure-rl
```

**A4.** Start everything. It runs in the background, so closing the tab does not stop it.
```bash
bash zeus_isaac.sh
```
It prints `robot: biped_urdf` and then 6 stages:

| Stage | Time | Good result |
|---|---|---|
| install | skipped if done, else ~30 min | `setup PASS` |
| robot check | 2 min | `[check] PASS`, `total mass 13.5 kg`, `base z` about 0.42–0.46 m |
| training test | 3 min | `smoke PASS` |
| training | about 1.5–2.5 h | `Mean episode length` rising towards 1000 |
| walking test | 3 min | `-> WALKING` |
| export | 10 s | `export PASS` |

Ctrl-C only stops the watching. Check on it any time:
```bash
bash zeus_isaac.sh status
```

**A5.** When it says `DONE`, send the robot file to your PC:
```bash
bash zeus_isaac.sh send policy
```
It prints a code like `1234-word-word-word`. Keep the tab open.

## B. On your PC (Windows PowerShell)

```powershell
cd $HOME\Downloads
```
```powershell
.\runpodctl.exe receive 1234-word-word-word
```
You now have `biped_urdf_<iteration>.zip`. **This zip is what you give the robot team.** It
contains:

- `run_policy.py`, the program for the Raspberry Pi;
- `policy.npz` and `manifest.json`, the trained network and its settings;
- `README.md`, the step-by-step guide for the robot (self-test, sign check, stand, dry run, live).

To see the walking video too:
```bash
bash zeus_isaac.sh send video
```

## C. What to tell the robot team

> "Unzip it on the Pi and follow its README.md. Fill in the `Hardware` class in run_policy.py.
> It is the only robot-specific part: read the motor encoders and the IMU, and send the joint
> targets with the kp/kd from manifest.json. Run the steps in order: `--selftest`, `--sensors`
> (sign check), `--stand`, `--dry-run`, then live on a safety rope. The joint limits, PD gains
> and spring damping are ballpark values: send me the real numbers and I will retrain."

## If something fails

| You see | Do |
|---|---|
| `FAILED at stage: check` with `a robot fell` | Send a screenshot of the `[check]` lines. Usually `STAND_HEIGHT` or `kp` in `robot_settings_biped_v2.py` needs a change. |
| check: `upright` drops below 0.8, then `a robot fell` | Ankles too soft. Fixed in the repo (ankle `kp` 60): `git fetch origin && git reset --hard origin/main`, then `bash zeus_isaac.sh` |
| `FAILED at stage: train` | `bash zeus_isaac.sh doctor`, then send a screenshot |
| play says `not walking yet` | Train longer: `ITERS=3000 bash zeus_isaac.sh restart` (it continues from the last checkpoint) |
| anything else | `bash zeus_isaac.sh doctor`, then send a screenshot |

## When you have the real joint limits

1. Edit `JOINT_LIMITS` (and `NOMINAL_POSE` if needed) in **both** `isaac/zeus_lab/robot_settings_biped_v2.py`
   and `isaac/zeus_lab/robot_settings.py`. They must stay identical.
2. Push, then on the pod: `git fetch origin && git reset --hard origin/main`.
3. Train again. It continues from the last checkpoint with the new limits:
   ```bash
   bash zeus_isaac.sh restart
   ```
   To start from zero instead, run `rm -rf isaac/logs/biped_urdf_walk` first.

Switch robots with `python isaac/make_robot_settings.py --use biped_v2` or `--zeus`.
