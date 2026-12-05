"""Make a video on your PC of the motion recorded on the pod (play.py --record), with MuJoCo.

For pods where Isaac Sim's rendering crashes: the pod records robot 0's base pose and joint
angles, and this script replays them on the robot's own URDF (no physics, just the recording).

    py -3.12 -m pip install mujoco imageio imageio-ffmpeg          (once)
    py -3.12 isaac/render_motion.py motion.npz                      -> motion.mp4 next to it
    py -3.12 isaac/render_motion.py motion.npz --window             replay in a window instead
"""
import argparse
import importlib.util
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def settings_urdf():
    spec = importlib.util.spec_from_file_location("rs", os.path.join(HERE, "zeus_lab", "robot_settings.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.URDF if os.path.isabs(m.URDF) else os.path.join(REPO, m.URDF)


def build_model(urdf):
    import mujoco
    # MuJoCo reads URDF itself; tell it where the meshes are and keep all links (no fusing)
    tree = ET.parse(urdf)
    root = tree.getroot()
    for m in root.iter("mesh"):
        fn = m.get("filename").replace("package://", "")
        p = fn if os.path.isabs(fn) else os.path.join(os.path.dirname(urdf), fn)
        m.set("filename", os.path.abspath(p))
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", strippath="false", discardvisual="false",
                  fusestatic="false", balanceinertia="true")
    tmp = os.path.join(tempfile.mkdtemp(), "robot.urdf")
    tree.write(tmp)
    spec = mujoco.MjSpec.from_file(tmp)
    base = spec.worldbody.first_body()
    base.add_freejoint()
    for g in spec.geoms:                       # replay only: no contacts needed
        g.contype = 0
        g.conaffinity = 0
        g.rgba = [0.75, 0.75, 0.8, 1]
    floor = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], rgba=[0.55, 0.6, 0.65, 1])
    try:                                       # checkered floor: you can see it move forward
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.82, 0.84, 0.86], rgb2=[0.62, 0.65, 0.7], width=512, height=512)
        mat = spec.add_material(name="grid", texrepeat=[0.5, 0.5], texuniform=True)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        floor.material = "grid"
        floor.rgba = [1, 1, 1, 1]
    except Exception:
        pass
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.rgba.haze = [0.85, 0.9, 0.95, 1]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    return spec.compile()


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("motion")
    ap.add_argument("--urdf", default=None, help="default: URDF of the active robot_settings.py")
    ap.add_argument("--out", default=None, help="mp4 path (default: next to the .npz)")
    ap.add_argument("--window", action="store_true", help="replay in a window instead of writing an mp4")
    a = ap.parse_args()

    import mujoco
    rec = np.load(a.motion)
    model = build_model(a.urdf or settings_urdf())
    data = mujoco.MjData(model)
    # Isaac's base frame was turned by BASE_YAW about z: undo it for the original URDF
    yaw = float(rec["base_yaw"])
    q_fix = np.array([np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)])
    adr = []
    for n in rec["joint_names"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(n))
        if jid < 0:
            sys.exit(f"[render] joint {n} not in the URDF")
        adr.append(model.jnt_qposadr[jid])
    dt, steps = float(rec["dt"]), len(rec["t"])
    print(f"[render] {steps} steps, {steps * dt:.1f} s, command {float(rec['vx_cmd'])} m/s, "
          f"distance walked {rec['pos'][-1][0] - rec['pos'][0][0]:+.2f} m (x)")

    def pose(i):
        data.qpos[0:3] = rec["pos"][i]
        data.qpos[3:7] = quat_mul(rec["quat"][i], q_fix)
        data.qpos[adr] = rec["q"][i]
        mujoco.mj_kinematics(model, data)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 2.4, -12.0, 135.0

    if a.window:
        import time
        import mujoco.viewer
        with mujoco.viewer.launch_passive(model, data) as v:
            while v.is_running():
                for i in range(steps):
                    t0 = time.time()
                    pose(i)
                    v.cam.lookat[:] = data.qpos[0:3]
                    v.sync()
                    time.sleep(max(0.0, dt - (time.time() - t0)))
                    if not v.is_running():
                        break
        return

    import imageio
    out = a.out or os.path.splitext(a.motion)[0] + ".mp4"
    r = mujoco.Renderer(model, height=720, width=1280)
    with imageio.get_writer(out, fps=round(1 / dt), macro_block_size=8) as w:
        for i in range(steps):
            pose(i)
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.35]
            r.update_scene(data, camera=cam)
            w.append_data(r.render())
    print(f"[render] video -> {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
