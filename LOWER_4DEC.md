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

## D. Real robot: retrain for the Zeus 8-DOF board (2026-12-08)

Run 4 (`Lower_4Dec_2498`) walks in simulation but was trained with BALLPARK limits: it asks for
hip pitch up to 88 deg and knee up to 123 deg; the board accepts about 40 and 53 deg
(`g_joint_limit`) and a residual of 36 deg at most. Its actions were also far beyond +-1
(median 17). So the settings are now the real robot's (`robot_settings_lower_4dec.py`):

| What | Now |
|---|---|
| Joint limits | the board's `g_joint_limit` in our signs; hip roll outwards only, 0..10.9 deg; hip pitch at most 0.42 rad behind the stance (residual limit) |
| PD gains kp/kd | 150/12 hip+knee, 60/4 roll, 30/1.2 ankle = the board's `gains.yaml` (no change on the robot) |
| Motors | effort 169.2/39.3/22.7 N*m (0.9 x peak), speed 6.283 (60 rpm at the joint, not 76)/11.57/20.05 rad/s, armature 1.1045/0.151/0.050 |
| Springs | 3100-3800 N*m/rad (real 3437.7), damping 1-3 |
| New rewards | `rew_action_saturation` -0.05 per unit of action beyond +-1 |
| Real-world effects (measured on the Zeus 8-DOF, same hardware: zeus_8dof_deploy notes) | gearbox friction hip 15.5 / knee 11 / roll 3 / ankle 1.5 N*m (x0.5-1.2); kp +-15 %, kd +-20 %; joint zero error +-2 deg; IMU mount error +-3 deg; delay 0-20 ms; pushes 0.3 m/s every 5 s |
| Speed range | 0-0.4 m/s (the team walks at 0.2); the verdict and recording run at 0.3 |

Checked on the PC: the robot stands in MuJoCo with these gains (base 0.786 m, upright 1.000, also
under a 20 N push), and the trained target range passes the board check
(`import_isaac_policy.py`, every joint at least 1 deg inside the limits).

**Retrain from scratch** (new limits and gains: do NOT resume run 4). Push on the PC:
```
git add -A isaac LOWER_4DEC.md CLAUDE.md QUICKSTART.md
```
```
git commit -m "Lower_4Dec: real robot limits, gains, drives; action saturation penalty; actuation delay"
```
```
git push origin main
```
On the pod:
```bash
cd /workspace/zeus-pure-rl 2>/dev/null || cd ~/zeus-pure-rl
```
```bash
git fetch origin && git reset --hard origin/main
```
```bash
bash isaac/run.sh stop; mv isaac/logs/Lower_4Dec_walk isaac/logs/OLD_run4_Lower_4Dec_walk; rm -rf isaac/.state/Lower_4Dec; rm -f motion_vx*.npz; echo NEXT: train
```
```bash
ITERS=3000 bash zeus_isaac.sh
```
Good result: the log shows a `[zeus] sim-to-real: friction [15.5, 3.0, ...` line, then as in B, plus
`Episode_Reward/action_saturation` shrinking towards 0. The verdict at 0.3 m/s must say `-> WALKING`
(the one at 0.5 is outside the trained range and may not). Then C: send the zip and
`motion_vx0.3.npz`.

On the robot side (zeus_8dof_deploy, see its `docs/POLICY_CHANGES.md`):
```
python zeus_control_interface/scripts/import_isaac_policy.py Lower_4Dec_<it>.zip --name lower4dec_<it> --vx 0.3
```
```
python zeus_control_interface/scripts/make_stand_gait.py --bundle lower4dec_<it>
```
then flash `firmware_handoff/stand_lower4dec_<it>/gait_ref.c/.h`, rebuild, and start the node with
`bundle:=lower4dec_<it>` (dry_run first).

## If something fails

| You see | Do |
|---|---|
| check: `upright` drops, then `a robot fell` | Send a screenshot of the `[check]` lines |
| `FAILED at stage: ...` | `bash zeus_isaac.sh doctor`, then send a screenshot |
| gait line misses its targets | Send a screenshot before you stop the pod |
