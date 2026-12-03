"""
URDF -> a MuJoCo model ready to walk, plus robots/<name>/robot.json describing it.

    import_urdf("my_robot.urdf")      # what `python run.py --robot my_robot.urdf` calls

Found automatically (all written to robot.json, which you may edit; re-importing
keeps your edits unless --reimport):
  * root (pelvis) link: the link that is nobody's child; it gets a free joint
  * actuated joints: every revolute / continuous / prismatic joint, with limits
    and effort from the URDF
  * locked joints: passive ones the URDF cannot mark - name contains "spring",
    "passive" or "mimic", or a range under 10 deg - are welded
  * feet: the two lowest collision bodies at the zero pose, left = +Y
  * legs: the joints on the path from the root to each foot
  * standing height: root height that puts the lowest foot point on the floor

Assumes a humanoid/biped: +X forward, +Z up, two feet, stands at the zero pose
(otherwise set "nominal_pose" in robot.json). Mesh formats MuJoCo reads: STL, OBJ
(others are converted with trimesh if it is installed).
"""
import hashlib
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np

ROBOTS_DIR = os.environ.get("ROBOTS_DIR", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "robots"))
LOCK_NAMES = ("spring", "passive", "mimic")
LOCK_RANGE_RAD = math.radians(10.0)


def robot_dir(name):
    return os.path.join(ROBOTS_DIR, name)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _resolve_mesh(fn, urdf_dir):
    """package://pkg/rest, file://..., absolute or relative -> an existing file, or None."""
    fn = fn.replace("file://", "")
    cands = []
    m = re.match(r"package://([^/]+)/(.*)", fn)
    if m:
        pkg, rest = m.groups()
        d = urdf_dir
        for _ in range(6):                       # walk up looking for a folder named pkg
            cands += [os.path.join(d, pkg, rest), os.path.join(d, rest)]
            if os.path.basename(d) == pkg:
                cands.append(os.path.join(d, rest))
            d = os.path.dirname(d)
        rel = rest
    else:
        cands += [fn if os.path.isabs(fn) else os.path.join(urdf_dir, fn)]
        rel = fn
    for c in cands:
        if os.path.isfile(c):
            return c
    base = os.path.basename(rel).lower()        # last resort: same file name nearby
    top = os.path.dirname(os.path.dirname(urdf_dir)) or urdf_dir
    for root, _, files in os.walk(top):
        for f in files:
            if f.lower() == base:
                return os.path.join(root, f)
    return None


def _convert_mesh(src, dst_dir):
    """Copy a mesh MuJoCo can read; convert anything else to OBJ with trimesh."""
    ext = os.path.splitext(src)[1].lower()
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(src))
    if ext in (".stl", ".obj"):
        dst = os.path.join(dst_dir, stem)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        return os.path.basename(dst)
    try:
        import trimesh
    except ImportError:
        raise SystemExit(f"[import] {src}: {ext} meshes need trimesh (pip install trimesh pycollada) "
                         "or convert them to STL/OBJ")
    dst = os.path.join(dst_dir, os.path.splitext(stem)[0] + ".obj")
    if not os.path.exists(dst):
        mesh = trimesh.load(src, force="mesh")
        mesh.export(dst)
    return os.path.basename(dst)


def _parse_urdf(path):
    root = ET.parse(path).getroot()
    if root.tag != "robot":
        raise SystemExit(f"[import] {path}: not a URDF (<robot> root expected)")
    links = [l.get("name") for l in root.findall("link")]
    joints, children = [], set()
    for j in root.findall("joint"):
        lim = j.find("limit")
        joints.append(dict(
            name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
            child=j.find("child").get("link"),
            lower=float(lim.get("lower", "nan")) if lim is not None else float("nan"),
            upper=float(lim.get("upper", "nan")) if lim is not None else float("nan"),
            effort=float(lim.get("effort", 0) or 0) if lim is not None else 0.0))
        children.add(j.find("child").get("link"))
    roots = [l for l in links if l not in children]
    if len(roots) != 1:
        raise SystemExit(f"[import] expected one root link, found {roots}")
    return root, links, joints, roots[0]


def _lowest_points(m, d):
    """World z of the lowest corner of each collision geom (AABB corners)."""
    import itertools
    out = np.full(m.ngeom, np.inf)
    for g in range(m.ngeom):
        if (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0) or m.geom_bodyid[g] == 0:
            continue                                  # visual-only, or the floor itself
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        out[g] = min((d.geom_xpos[g] + R @ (c + np.array(s) * h))[2]
                     for s in itertools.product((-1, 1), repeat=3))
    return out


def import_urdf(urdf, name=None, keep_config=True):
    import mujoco
    urdf = os.path.abspath(urdf)
    tree, links, joints, root_link = _parse_urdf(urdf)
    name = name or re.sub(r"[^A-Za-z0-9_-]", "_", tree.get("name") or os.path.splitext(os.path.basename(urdf))[0])
    out = robot_dir(name)
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)
    cfg_path = os.path.join(out, "robot.json")
    old = json.load(open(cfg_path)) if (keep_config and os.path.exists(cfg_path)) else None

    # 1. a URDF copy whose meshes sit in out/meshes, plus MuJoCo compiler flags
    missing = []
    for mesh in tree.iter("mesh"):
        src = _resolve_mesh(mesh.get("filename", ""), os.path.dirname(urdf))
        if src is None:
            missing.append(mesh.get("filename"))
            continue
        mesh.set("filename", "meshes/" + _convert_mesh(src, os.path.join(out, "meshes")))
    if missing:
        raise SystemExit(f"[import] {len(missing)} mesh files not found, e.g. {missing[:3]}. "
                         "Put the meshes next to the URDF (or its ROS package) and retry.")
    for old_mj in tree.findall("mujoco"):
        tree.remove(old_mj)
    mj = ET.SubElement(tree, "mujoco")
    ET.SubElement(mj, "compiler", fusestatic="false", discardvisual="false", strippath="false",
                  balanceinertia="true")
    ET.ElementTree(tree).write(os.path.join(out, "robot.urdf"))

    spec = mujoco.MjSpec.from_file(os.path.join(out, "robot.urdf"))

    # 2. which joints are driven, which are welded
    movable = [j for j in joints if j["type"] in ("revolute", "continuous", "prismatic")]
    prev_locked = set(old["locked_joints"]) if old else None
    locked, actuated = [], []
    for j in movable:
        rng = j["upper"] - j["lower"] if j["type"] != "continuous" else float("inf")
        auto_lock = any(s in j["name"].lower() for s in LOCK_NAMES) or (
            math.isfinite(rng) and rng < LOCK_RANGE_RAD)
        (locked if (j["name"] in prev_locked if prev_locked is not None else auto_lock)
         else actuated).append(j)
    for j in locked:
        spec.delete(spec.joint(j["name"]))

    # 3. world: free base, floor, light; collisions only robot-vs-floor (self-collision
    #    off: CAD meshes of neighbouring links often overlap and would fight forever)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    base = spec.body(root_link)
    base.add_freejoint(name="root")
    base.add_site(name="imu", pos=[0, 0, 0])
    for g in spec.geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity, g.condim = 2, 1, 3
            g.friction = [1.0, 0.02, 0.002]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            contype=1, conaffinity=3, rgba=[0.8, 0.82, 0.85, 1])
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]

    m0 = spec.compile()
    total_mass = float(m0.body_mass.sum())

    # 4. actuators: position servos (implicit damping: stable for any link inertia)
    acts = []
    prev = {a["name"]: a for a in old["joints"]} if old else {}
    for j in actuated:
        p = prev.get(j["name"], {})
        lo, hi = (j["lower"], j["upper"]) if j["type"] != "continuous" else (-math.pi, math.pi)
        effort = p.get("effort") or j["effort"] or max(5.0, 2.0 * total_mass)
        kp = p.get("kp") or round(effort / 0.35, 2)
        kd = p.get("kd") or round(0.05 * kp, 3)
        jt = spec.joint(j["name"])
        # rotor inertia and a little damping: URDFs rarely carry either, and a bare
        # light link (a foot) driven by a stiff servo rings
        jt.armature = np.maximum(jt.armature, p.get("armature", 0.01))
        jt.damping = np.maximum(jt.damping, 0.1)
        a = spec.add_actuator(name=j["name"], target=j["name"],
                              trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kd)
        a.forcelimited = True
        a.forcerange = [-effort, effort]
        a.ctrllimited = True
        a.ctrlrange = [lo, hi]
        acts.append(dict(name=j["name"], lower=lo, upper=hi, effort=effort, kp=kp, kd=kd,
                         controlled=p.get("controlled", True)))

    m = spec.compile()
    d = mujoco.MjData(m)
    with open(os.path.join(out, "robot.xml"), "w") as f:
        f.write(spec.to_xml())

    # 5. nominal pose, feet, legs, standing height
    nominal = dict(old.get("nominal_pose", {})) if old else {}
    for a in acts:
        q = nominal.get(a["name"], 0.0)
        nominal[a["name"]] = float(min(max(q, a["lower"]), a["upper"]))
    for n, q in nominal.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    d.qpos[0:3] = 0.0
    mujoco.mj_forward(m, d)
    low = _lowest_points(m, d)
    zmin = float(np.min(low))
    body_low = {}
    for g in np.flatnonzero(low < zmin + 0.02):
        b = int(m.geom_bodyid[g])
        body_low[b] = min(body_low.get(b, np.inf), low[g])

    def leg_root(b):                              # climb to the nearest body with a joint
        while m.body_jntnum[b] == 0 and m.body_parentid[b] != 0:
            b = int(m.body_parentid[b])
        return b
    feet_b = sorted({leg_root(b) for b in body_low}, key=lambda b: d.xpos[b][1])
    if old and old.get("feet"):
        feet_b = [m.body(old["feet"]["right"]).id, m.body(old["feet"]["left"]).id]
    if len(feet_b) < 2:
        raise SystemExit(f"[import] found {len(feet_b)} foot near the floor at the zero pose; "
                         "set \"feet\" in robot.json (and a standing \"nominal_pose\") and re-run")
    right, left = feet_b[0], feet_b[-1]
    if not (d.xpos[left][1] > d.xpos[right][1]):
        raise SystemExit("[import] could not tell left from right foot (+Y = left)")

    def chain(b):
        js = []
        while b != 0:
            for k in range(m.body_jntnum[b]):
                jn = m.joint(m.body_jntadr[b] + k).name
                if jn != "root":
                    js.append(jn)
            b = int(m.body_parentid[b])
        return js[::-1]
    stand_h = round(-zmin + 0.002, 4)             # root height with the lowest point on the floor
    leg_len = float(abs(d.xpos[m.body(root_link).id][2] - zmin))

    def foot_subtree(b):
        ids = [b]
        for c in range(m.nbody):
            p = c
            while p not in (0, b):
                p = int(m.body_parentid[p])
            if p == b and c != b:
                ids.append(c)
        return [m.body(i).name for i in ids]

    cfg = dict(
        name=name, source_urdf=urdf, source_sha256=_sha(urdf), mjcf="robot.xml",
        root_body=root_link, mass_kg=round(total_mass, 3), leg_length_m=round(leg_len, 3),
        stand_height_m=stand_h, feet=dict(left=m.body(left).name, right=m.body(right).name),
        foot_bodies=dict(left=foot_subtree(left), right=foot_subtree(right)),
        legs=dict(left=chain(left), right=chain(right)),
        joints=acts, locked_joints=[j["name"] for j in locked], nominal_pose=nominal,
        # walking task; defaults scale with leg length (0.8 m leg -> 0.5 m/s, 0.8 s stride)
        task=(old or {}).get("task") or dict(
            v_max=round(0.6 * leg_len, 2), gait_period_s=round(0.6 + 0.25 * leg_len, 2),
            action_scale_rad=0.5, control_hz=50, episode_s=20.0),
        notes=["Edit and re-run `python run.py --robot <urdf>`: your edits are kept.",
               "locked_joints are welded; joints with controlled=false are held at nominal_pose.",
               "kp/kd/effort: servo gains (Nm/rad, Nm s/rad) and torque limit, per joint."],
    )
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    return cfg
