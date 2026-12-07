# Lower_4Dec: from the URDF to the file that runs on the robot

**The robot:** `examples/lower_4dec/`, with 8 motors and 4 series springs, 10.28 kg. It is set as
the active robot in the repo. The pipeline is the same one that made biped v2 walk properly.

**The deliverable:** `isaac/export/Lower_4Dec_<it>.zip`, which contains:

- `run_policy.py`, the program for the Raspberry Pi;
- `policy.npz` and `manifest.json`, the trained network and its settings;
- `README.md`, the robot team's step-by-step guide.

## What was changed for this URDF

| Problem in the URDF | What the repo does |
|---|---|
| Joint names don't match the legs (`Revolute_11_Hip_spring_right` is the **left** hip) | Each joint is identified from the CAD by moving it. `JOINT_LABELS` says what each one is and which way + turns it. These labels go into `manifest.json`, and `run_policy.py --sensors` prints them. |
| The right leg's joints turn the opposite way | Per-joint limits and standing pose, plus a per-knee bend direction (`knee_flex_sign [-1, +1]`) |
| Forward is +Y, and the base origin is at the floor | `BASE_YAW = pi/2` and `BASE_ORIGIN` (root moved up into the hip plate, 0.79 m) |
| Limits are ±180°, 100 N·m on every joint (placeholders) | **Ballpark** limits and motors, at 80 % of the biped v2 motors |
| 4 actuator meshes with 235k triangles | Simplified automatically for the PC video only. Isaac uses its own collision shapes. |
| The springs have no values | The biped v2 springs (60–70 N·m/°, randomised during training) |
| The lower legs are only 1 cm (ankles) and 2.5 cm (shins) apart. The first policy rolled the hips inwards, so in the video its legs passed through each other. | Hip roll **outwards only** (0 to 0.4 rad). Tested on 3000 random leg poses: the legs never come closer than 1.0 cm. The PC replay prints `legs closest ... cm`. |

Gait rewards: the biped v2 round-3 set, which gave no hopping, feet apart and bent knees.

**Symmetric walking: mirror training.** Every PPO batch is doubled with its left-right mirror
image, with the legs swapped, sideways and turning motions reversed, and the gait clock shifted by
half a step (`zeus_lab/symmetry.py`, `MIRROR` in the settings). The policy learns one gait for both
legs, so it can't favour one side or drift.

- **Checked in MuJoCo:** a mirrored pose puts every leg part at its twin's mirror position, to
  within 0.2 mm (500 random poses). A wrong sign gives 400 mm.
- **The walking test prints** `[play] symmetry: left foot in the air X %, right Y %` and the
  sideways drift.
- **If the training test (smoke) fails** with an error about symmetry, run with `ZEUS_SYMMETRY=0`
  in front of the command. That switches the mirror training off.

**Limits:** the joint stops (hip roll outward only), the torque clamp (`effort`, 80 % of peak) and
the target clamp in `run_policy.py`. CaT (`cat_enable`) is in the code but **off**: the CaT run
hopped at 0.12 m/s.

**Watch training:** `VIEW=1` trains in an Isaac window on the KasmVNC desktop, with all robots
learning at once. It runs slower. If the window crashes or you close it, training continues without
a window from the last checkpoint.

## A. Your PC: push

```
git add -A examples/lower_4dec isaac deploy LOWER_4DEC.md
```
```
git commit -m "Lower_4Dec robot"
```
```
git push origin main
```

## B. Pod

Use an RTX 4090 or L40S with `NVIDIA_DRIVER_CAPABILITIES=all`. In the KasmVNC terminal, type
`bind 'set enable-bracketed-paste off'` by hand first.

If the repo is already on the pod:
```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
```
```bash
git fetch origin && git reset --hard origin/main
```
If it is a new pod:
```bash
cd /workspace 2>/dev/null || cd ~
```
```bash
git clone https://github.com/praptisanghi/runpod_version_zeus.git zeus-pure-rl && cd zeus-pure-rl
```

Then run everything. On a new pod, setup takes about 30 min more.
```bash
ITERS=2500 bash zeus_isaac.sh
```

| Stage | Good result |
|---|---|
| robot: | `robot: Lower_4Dec` |
| check | `total mass 10.279 kg`, `base z` about 0.77–0.80, `upright` above 0.95, `[check] PASS` |
| smoke | `smoke PASS` |
| training | about 50 min, `Mean episode length` rising towards 1000 |
| walking test | `-> WALKING`. On some pods the video crashes; it then measures again without video. |
| gait | `both feet in the air` under 5 %, `foot height difference` 4–10 cm, `feet apart` 15 cm or more |
| export | `export PASS`, `DONE` |

## C. Get the files

The policy for the team:
```bash
bash send.sh "$(ls -t isaac/export/*.zip | head -1)"
```
On your PC (Command Prompt): `D:\runpodctl\runpodctl.exe receive <code>`

The walk recording, for the video:
```bash
ls motion_vx*.npz || { export OMNI_KIT_ACCEPT_EULA=YES; R=/workspace; [ -d $R/isaac-env ] || R=~; $R/isaac-env/bin/python isaac/play.py --headless --vx 0.5 --record motion_vx0.5.npz 2>&1 | grep "^\[play\]"; }
```
```bash
bash send.sh motion_vx0.5.npz
```
On your PC, from `D:\zeus-pure-rl`, run `py -3.12 isaac/render_motion.py motion_vx0.5.npz --window`.
Without `--window`, it writes an MP4.

## If something fails

| You see | Do |
|---|---|
| check: `upright` drops, then `a robot fell` | Send a screenshot of the `[check]` lines |
| `FAILED at stage: ...` | `bash zeus_isaac.sh doctor`, then send a screenshot |
| gait line misses its targets | Send a screenshot before you stop the pod |
