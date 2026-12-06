#!/usr/bin/env python3
"""Run the trained walking policy on the real robot (Raspberry Pi). Needs only Python 3.8+ and numpy.

Keep this file next to policy.npz and manifest.json (the folder isaac/export_policy.py makes).

    python3 run_policy.py --selftest              1. no hardware: network matches the trainer, speed of the Pi
    python3 run_policy.py --fake --dry-run        2. no hardware: the whole loop with a fake robot
    python3 run_policy.py --sensors               3. motors OFF: prints joint angles + IMU (sign check)
    python3 run_policy.py --stand                 4. robot HELD/hung: moves to the standing pose and holds it
    python3 run_policy.py --dry-run --vx 0.2      5. policy runs on real sensors, motors only hold the stand
    python3 run_policy.py --vx 0.2                6. live: the policy drives the motors

Before step 3, fill in the class Hardware below (the only part that knows your motor drivers and IMU).
Ctrl-C at any time: motors go limp (relax) and the program stops.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# =====================================================================================
#  HARDWARE: fill this in for your robot. Everything else in this file stays as it is.
# =====================================================================================
class Hardware:
    """Your motors and IMU. All values in the POLICY convention:

    joints: radians, in manifest["joint_names"] order, 0 = the URDF zero pose (legs straight
            down), signs as in the URDF. manifest["joint_labels"] says what each joint is and
            which way + turns it (run --sensors and check each one: see README.md).
            Motor joints only: read the MOTOR encoder (the springs are not policy joints).
    IMU:    body frame x = forward, y = left, z = up.
              gyro: rad/s.   gravity: unit vector of gravity in the body frame,
              (0, 0, -1) when upright. Use gravity_from_quat() or gravity_from_accel() below.
    """

    # per joint, policy order: angle_policy = SIGN * (angle_motor - ZERO)
    JOINT_SIGN = None      # e.g. np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1])
    JOINT_ZERO = None      # motor reading (rad) when the joint is at the URDF zero pose
    # rotation from the IMU's axes to the body frame (x forward, y left, z up)
    IMU_TO_BODY = np.eye(3)

    def __init__(self, n_joints):
        self.n = n_joints

    def start(self):
        """Open CAN/serial, enable the motors in position-PD mode. Called once."""
        raise NotImplementedError("fill in Hardware.start() in run_policy.py (motor drivers + IMU)")

    def read(self):
        """Return (q, dq, gyro, gravity): numpy arrays (N,), (N,), (3,), (3,)."""
        raise NotImplementedError("fill in Hardware.read() in run_policy.py")

    def send(self, q_target, kp, kd):
        """Each motor: torque = kp*(q_target - q) - kd*dq (motor-side PD), in policy units/signs.
        Convert back to motor units: angle_motor = q_target / SIGN + ZERO."""
        raise NotImplementedError("fill in Hardware.send() in run_policy.py")

    def relax(self):
        """Motors limp (or pure damping). Must never raise. Called on stop, fall and Ctrl-C."""
        pass


def gravity_from_quat(w, x, y, z):
    """Gravity direction in the body frame from the IMU orientation quaternion (body -> world)."""
    # third row of the rotation matrix, negated: R^T @ (0, 0, -1)
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def gravity_from_accel(acc):
    """Gravity direction from the accelerometer (standing still: it reads +9.81 upwards)."""
    a = np.asarray(acc, dtype=np.float64)
    return -a / max(np.linalg.norm(a), 1e-6)


# =====================================================================================
#  Fake robot (for --fake): a first-order joint model, upright IMU. Only for testing the loop.
# =====================================================================================
class FakeHardware(Hardware):
    def start(self):
        self.q = np.zeros(self.n)
        self.dq = np.zeros(self.n)
        self.t = time.monotonic()

    def read(self):
        return self.q.copy(), self.dq.copy(), np.zeros(3), np.array([0.0, 0.0, -1.0])

    def send(self, q_target, kp, kd):
        now = time.monotonic()
        dt, self.t = min(now - self.t, 0.05), now
        new = self.q + (q_target - self.q) * min(1.0, 10.0 * dt)
        self.dq = (new - self.q) / max(dt, 1e-3)
        self.q = new


# =====================================================================================
#  Policy (numpy copy of the trained network)
# =====================================================================================
class Policy:
    def __init__(self, folder):
        with open(os.path.join(folder, "manifest.json")) as f:
            self.m = json.load(f)
        z = np.load(os.path.join(folder, "policy.npz"))
        L = self.m["layers"]
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(L)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(L)]
        self.mean, self.std, self.eps = z["obs_mean"], z["obs_std"], float(z["obs_eps"])
        self.golden = (z["golden_obs"], z["golden_act"])
        self.act = {"elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))),
                    "relu": lambda x: np.maximum(x, 0), "tanh": np.tanh}[self.m["activation"]]
        self.n_obs = self.W[0].shape[1]

    def __call__(self, obs):
        x = (np.asarray(obs, dtype=np.float64) - self.mean) / (self.std + self.eps)
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = w @ x + b if x.ndim == 1 else x @ w.T + b
            if i < len(self.W) - 1:
                x = self.act(x)
        return x


class Controller:
    """Builds the observation exactly as the simulator did and turns actions into joint targets."""

    def __init__(self, pol):
        m = pol.m
        self.pol = pol
        self.n = len(m["joint_names"])
        self.nominal = np.array(m["nominal_pose"])
        self.lo, self.hi = np.array(m["target_min"]), np.array(m["target_max"])
        self.kp, self.kd = np.array(m["kp"]), np.array(m["kd"])
        self.scale, self.clip = m["action_scale"], m["action_clip"]
        self.dt, self.period = m["control_dt"], m["gait_period_s"]
        self.last_action = np.zeros(self.n)
        self.step = 0

    def obs(self, q, dq, gyro, gravity, cmd):
        phase = 2 * math.pi * ((self.step * self.dt / self.period) % 1.0)
        parts = ([np.zeros(3)] if self.pol.m["obs_base_lin_vel"] else []) + [
            gyro, gravity, cmd, q - self.nominal, self.pol.m["joint_vel_scale"] * dq,
            self.last_action, [math.sin(phase)], [math.cos(phase)]]
        return np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1) for p in parts])

    def act(self, q, dq, gyro, gravity, cmd):
        a = np.clip(self.pol(self.obs(q, dq, gyro, gravity, cmd)), -self.clip, self.clip)
        self.last_action = a
        self.step += 1
        return np.clip(self.nominal + self.scale * a, self.lo, self.hi)


# =====================================================================================
#  Modes
# =====================================================================================
def selftest(pol):
    g_obs, g_act = pol.golden
    err = float(np.abs(pol(g_obs) - g_act).max())
    scale = max(1.0, float(np.abs(g_act).max()))   # random test inputs can give outputs in the 1000s
    ok = err < 1e-3 * scale             # float32 trainer vs float64 numpy: rounding only
    print(f"[selftest] network vs trainer: max error {err:.2e} (outputs up to {scale:.0f}) -> {'ok' if ok else 'MISMATCH'}")
    x = g_obs[0]
    t = time.perf_counter()
    for _ in range(500):
        pol(x)
    ms = (time.perf_counter() - t) / 500 * 1000
    budget = pol.m["control_dt"] * 1000
    print(f"[selftest] one policy step: {ms:.3f} ms (budget {budget:.0f} ms) -> {'ok' if ms < budget / 4 else 'SLOW'}")
    for i, (nm, lb) in enumerate(zip(pol.m["joint_names"], pol.m.get("joint_labels", pol.m["joint_names"]))):
        print(f"[selftest] q[{i}] {nm}: {lb}")
    print(f"[selftest] {'PASS' if ok else 'FAIL'}")
    return ok


def run(args, pol, hw):
    ctl = Controller(pol)
    names, n = pol.m["joint_names"], ctl.n
    labels = pol.m.get("joint_labels", names)
    cmd = np.array([args.vx, 0.0, args.wz])
    tilt_cos = pol.m.get("fall_tilt_cos", 0.6)
    hw.start()
    try:
        q, dq, gyro, grav = hw.read()
        if args.sensors:
            print("[sensors] motors are NOT driven. Move each joint by hand and check the sign. Ctrl-C to stop.")
            for i, (nm, lb) in enumerate(zip(names, labels)):
                print(f"  q[{i}] {nm}: {lb}")
            while True:
                q, dq, gyro, grav = hw.read()
                print("  ".join(f"q[{i}] {v:+.2f}" for i, v in enumerate(q)),
                      f"| gyro {np.round(gyro, 2)} grav {np.round(grav, 2)}", flush=True)
                time.sleep(0.2)

        # 1) move slowly from where the joints are to the standing pose
        q0 = q.copy()
        print(f"[run] moving to the standing pose in {args.ramp:.0f} s")
        t0 = time.monotonic()
        while (s := (time.monotonic() - t0) / args.ramp) < 1.0:
            hw.send(q0 + (ctl.nominal - q0) * s, ctl.kp, ctl.kd)
            time.sleep(ctl.dt)
        if args.stand:
            print("[run] standing pose held. Ctrl-C to stop.")
            while True:
                hw.send(ctl.nominal, ctl.kp, ctl.kd)
                q, dq, gyro, grav = hw.read()
                if -grav[2] < tilt_cos:
                    print("[run] STOP: robot tilted over"); break
                time.sleep(ctl.dt)
            return

        # 2) the policy loop at control_dt (50 Hz)
        mode = "DRY-RUN (targets computed, motors hold the stand)" if args.dry_run else "LIVE"
        print(f"[run] policy {mode}, command vx {args.vx} m/s, wz {args.wz} rad/s, {args.seconds:.0f} s")
        nxt, t_end, late, k = time.monotonic(), time.monotonic() + args.seconds, 0, 0
        while time.monotonic() < t_end:
            q, dq, gyro, grav = hw.read()
            if -grav[2] < tilt_cos:
                print("[run] STOP: robot tilted over (fall)"); break
            ramp = min(1.0, k * ctl.dt / 2.0)                 # command builds up over 2 s
            target = ctl.act(q, dq, gyro, grav, cmd * ramp)
            hw.send(ctl.nominal if args.dry_run else target, ctl.kp, ctl.kd)
            if k % 25 == 0:
                print(f"[run] t {k * ctl.dt:5.1f}s tilt {math.degrees(math.acos(max(-1, min(1, -grav[2])))):4.1f}deg "
                      f"target {np.round(target, 2)}", flush=True)
            k += 1
            nxt += ctl.dt
            sl = nxt - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                late += 1
                nxt = time.monotonic()
        print(f"[run] done: {k} steps, {late} late")
    finally:
        hw.relax()
        print("[run] motors relaxed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fake", action="store_true", help="fake robot (test the loop on any computer)")
    ap.add_argument("--sensors", action="store_true", help="print sensors only, motors not driven")
    ap.add_argument("--stand", action="store_true", help="go to the standing pose and hold it")
    ap.add_argument("--dry-run", action="store_true", help="run the policy but send only the standing pose")
    ap.add_argument("--vx", type=float, default=0.2, help="forward speed command, m/s")
    ap.add_argument("--wz", type=float, default=0.0, help="turn rate command, rad/s")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--ramp", type=float, default=3.0, help="seconds to move into the standing pose")
    ap.add_argument("--policy", default=HERE, help="folder with policy.npz + manifest.json")
    args = ap.parse_args()

    pol = Policy(args.policy)
    if args.selftest:
        sys.exit(0 if selftest(pol) else 1)
    rng = pol.m.get("command_ranges", {})
    if "vx" in rng and not (rng["vx"][0] - 1e-6 <= args.vx <= rng["vx"][1] + 1e-6):
        sys.exit(f"--vx {args.vx} is outside what the policy was trained for {rng['vx']}")
    hw = (FakeHardware if args.fake else Hardware)(len(pol.m["joint_names"]))
    try:
        run(args, pol, hw)
    except KeyboardInterrupt:
        print("\n[run] Ctrl-C")


if __name__ == "__main__":
    main()
