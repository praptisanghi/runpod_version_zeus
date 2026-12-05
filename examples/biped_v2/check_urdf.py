#!/usr/bin/env python3
"""Check a URDF exported from Fusion (ACDC4Robot) before taking it to Isaac Sim.

Usage:
    python3 check_urdf.py path/to/robot.urdf            # text report only
    python3 check_urdf.py path/to/robot.urdf --view     # + PyBullet window, base fixed, joint sliders
    python3 check_urdf.py path/to/robot.urdf --drop     # + PyBullet, free base, robot dropped on a floor

The report needs only Python 3. --view / --drop need:  pip3 install pybullet
"""
import argparse
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET

OK, WARN, ERR = "  ok ", "WARN ", "ERR  "
problems = {"WARN": 0, "ERR": 0}


def say(level, msg):
    if level == WARN:
        problems["WARN"] += 1
    elif level == ERR:
        problems["ERR"] += 1
    print(f"{level}{msg}")


def floats(s, n, default=None):
    if s is None:
        return default
    v = [float(x) for x in s.split()]
    return v if len(v) == n else default


# ---------------------------------------------------------------- meshes
def resolve_mesh(fname, urdf_dir):
    """Return (path_on_disk, style) for a mesh filename."""
    if fname.startswith("package://"):
        rest = fname[len("package://"):]
        parts = rest.split("/", 1)
        tail = parts[1] if len(parts) > 1 else parts[0]
        # try to find it next to the urdf (common layout: <pkg>/urdf/x.urdf, <pkg>/meshes/...)
        for base in (urdf_dir, os.path.dirname(urdf_dir), os.path.dirname(os.path.dirname(urdf_dir))):
            for cand in (os.path.join(base, rest), os.path.join(base, tail)):
                if os.path.exists(cand):
                    return cand, "package"
        return os.path.join(urdf_dir, tail), "package"
    if fname.startswith("file://"):
        return fname[len("file://"):], "file"
    if os.path.isabs(fname):
        return fname, "absolute"
    return os.path.normpath(os.path.join(urdf_dir, fname)), "relative"


def stl_bbox(path):
    """Size (dx, dy, dz) of an STL in its own units, or None."""
    with open(path, "rb") as f:
        data = f.read()
    pts = []
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + n * 50 == len(data):
            for i in range(n):
                off = 84 + i * 50 + 12
                for k in range(3):
                    pts.append(struct.unpack_from("<3f", data, off + 12 * k))
    if not pts:  # ASCII
        for line in data.decode("ascii", "ignore").splitlines():
            line = line.strip()
            if line.startswith("vertex"):
                pts.append(tuple(float(x) for x in line.split()[1:4]))
    if not pts:
        return None
    return tuple(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3))


# ---------------------------------------------------------------- inertia
def check_inertia(name, inertial):
    if inertial is None:
        say(ERR, f"link '{name}': no <inertial> (physics engines will give it a default mass)")
        return 0.0
    m_el = inertial.find("mass")
    mass = float(m_el.get("value")) if m_el is not None else 0.0
    if mass <= 0:
        say(ERR, f"link '{name}': mass {mass} kg")
    elif mass < 1e-3:
        say(WARN, f"link '{name}': mass only {mass*1000:.3f} g - check its material in Fusion")
    i_el = inertial.find("inertia")
    if i_el is None:
        say(ERR, f"link '{name}': no <inertia>")
        return mass
    g = lambda k: float(i_el.get(k, 0))
    ixx, iyy, izz, ixy, ixz, iyz = g("ixx"), g("iyy"), g("izz"), g("ixy"), g("ixz"), g("iyz")
    # positive definite (Sylvester) + triangle inequality on principal moments
    d1 = ixx
    d2 = ixx * iyy - ixy * ixy
    d3 = (ixx * (iyy * izz - iyz * iyz) - ixy * (ixy * izz - iyz * ixz) + ixz * (ixy * iyz - iyy * ixz))
    if not (d1 > 0 and d2 > 0 and d3 > 0):
        say(ERR, f"link '{name}': inertia tensor not positive definite "
                 f"(ixx={ixx:.3e} iyy={iyy:.3e} izz={izz:.3e})")
    else:
        tol = 1e-9 + 1e-6 * (ixx + iyy + izz)
        if ixx + iyy < izz - tol or ixx + izz < iyy - tol or iyy + izz < ixx - tol:
            say(WARN, f"link '{name}': inertia fails triangle inequality (diagonal values)")
    # sanity: radius of gyration should be < ~1 m for a leg part
    if mass > 0 and max(ixx, iyy, izz) > 0:
        rg = math.sqrt(max(ixx, iyy, izz) / mass)
        if rg > 1.0:
            say(WARN, f"link '{name}': radius of gyration {rg:.2f} m - inertia units may be wrong")
    return mass


# ---------------------------------------------------------------- main report
def report(urdf_path):
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
    root = ET.parse(urdf_path).getroot()
    print(f"robot: {root.get('name')}   file: {urdf_path}\n")

    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")

    # ---- names
    print("== names")
    seen = set()
    for kind, items in (("link", root.findall("link")), ("joint", joints)):
        for el in items:
            n = el.get("name")
            if n in seen:
                say(ERR, f"duplicate {kind} name '{n}'")
            seen.add(n)
            if not n or not all(c.isalnum() or c in "_-" for c in n):
                say(WARN, f"{kind} name '{n}' has characters other than letters, digits, _ or -")
    print(f"{OK}{len(links)} links, {len(joints)} joints")

    # ---- tree
    print("\n== kinematic tree")
    children, parent_of = {}, {}
    for j in joints:
        p = j.find("parent").get("link")
        c = j.find("child").get("link")
        for ln in (p, c):
            if ln not in links:
                say(ERR, f"joint '{j.get('name')}' refers to missing link '{ln}'")
        if c in parent_of:
            say(ERR, f"link '{c}' has two parents ({parent_of[c][0]} and {p}) - closed loop")
        parent_of[c] = (p, j)
        children.setdefault(p, []).append((c, j))
    roots = [l for l in links if l not in parent_of]
    if len(roots) != 1:
        say(ERR, f"expected 1 root link, found {len(roots)}: {roots}")
    else:
        print(f"{OK}root link: {roots[0]}")

    reached = set()

    def walk(link, depth):
        if link in reached:
            say(ERR, f"cycle at link '{link}'")
            return
        reached.add(link)
        for c, j in sorted(children.get(link, []), key=lambda t: t[0]):
            print(f"      {'  ' * depth}└─ {c}   [{j.get('type')}: {j.get('name')}]")
            walk(c, depth + 1)

    for r in roots:
        print(f"      {r}")
        walk(r, 0)
    orphans = set(links) - reached
    if orphans:
        say(ERR, f"links not connected to the tree: {sorted(orphans)}")

    # ---- joints
    print("\n== joints")
    counts = {}
    for j in joints:
        n, t = j.get("name"), j.get("type")
        counts[t] = counts.get(t, 0) + 1
        if t not in ("revolute", "continuous", "prismatic", "fixed"):
            say(WARN, f"joint '{n}': type '{t}' (Isaac/PyBullet support may be limited)")
        if t == "fixed":
            continue
        ax_el = j.find("axis")
        ax = floats(ax_el.get("xyz") if ax_el is not None else None, 3, [1, 0, 0])
        norm = math.sqrt(sum(a * a for a in ax))
        axis_txt = "(" + ", ".join(f"{a/norm if norm else 0:+.3f}" for a in ax) + ")"
        if ax_el is None:
            say(WARN, f"joint '{n}': no <axis>, defaults to +X")
        if abs(norm - 1) > 1e-3:
            say(WARN, f"joint '{n}': axis length {norm:.4f}, not 1")
        lim = j.find("limit")
        if t in ("revolute", "prismatic"):
            if lim is None:
                say(ERR, f"joint '{n}': {t} without <limit>")
            else:
                lo, hi = float(lim.get("lower", 0)), float(lim.get("upper", 0))
                eff, vel = float(lim.get("effort", 0)), float(lim.get("velocity", 0))
                if hi <= lo:
                    say(WARN, f"joint '{n}': limits {lo:.3f}..{hi:.3f} - joint cannot move (set limits in Fusion)")
                if eff <= 0 or vel <= 0:
                    say(WARN, f"joint '{n}': effort={eff} velocity={vel} - set real values before simulating")
                print(f"{OK}{n:32s} {t:9s} axis {axis_txt}  range {math.degrees(lo):7.1f}..{math.degrees(hi):6.1f} deg")
        else:
            print(f"{OK}{n:32s} {t:9s} axis {axis_txt}")
    print(f"      types: {counts}")

    # ---- links: mass, inertia, meshes
    print("\n== links (mass / meshes)")
    total = 0.0
    styles = set()
    masses = {}
    for name, l in links.items():
        m = check_inertia(name, l.find("inertial"))
        masses[name] = m
        total += m
        vis = l.findall("visual")
        col = l.findall("collision")
        if not vis:
            say(WARN, f"link '{name}': no <visual>")
        if not col:
            say(WARN, f"link '{name}': no <collision> (no contacts in sim - Isaac importer can make convex ones)")
        sizes = []
        for el in vis + col:
            mesh = el.find("geometry/mesh")
            if mesh is None:
                continue
            path, style = resolve_mesh(mesh.get("filename"), urdf_dir)
            styles.add(style)
            if not os.path.exists(path):
                say(ERR, f"link '{name}': mesh not found: {mesh.get('filename')}  (looked at {path})")
                continue
            scale = floats(mesh.get("scale"), 3, [1, 1, 1])
            if path.lower().endswith(".stl"):
                bb = stl_bbox(path)
                if bb:
                    sizes.append(max(b * s for b, s in zip(bb, scale)))
        size_txt = ""
        if sizes:
            sz = max(sizes)
            size_txt = f"  mesh size {sz*1000:.0f} mm"
            if sz > 2.0:
                say(ERR, f"link '{name}': mesh is {sz:.1f} m across - probably exported in mm without scale 0.001")
            elif sz < 0.002:
                say(WARN, f"link '{name}': mesh only {sz*1000:.2f} mm across - scale may be wrong")
        print(f"{OK}{name:28s} {m*1000:9.1f} g{size_txt}")
    print(f"\n      TOTAL MASS: {total:.3f} kg")
    if "package" in styles:
        say(WARN, "meshes use package:// paths - Isaac Sim's URDF importer needs plain relative paths "
                  "unless you set up a ROS package")
    elif styles:
        print(f"{OK}mesh path style: {', '.join(sorted(styles))}")

    # ---- left / right symmetry
    pairs = [(n, "R_" + n[2:]) for n in links if n.startswith("L_") and "R_" + n[2:] in links]
    if pairs:
        print("\n== left/right mass symmetry")
        for a, b in sorted(pairs):
            ma, mb = masses[a], masses[b]
            diff = abs(ma - mb) / max(ma, mb, 1e-9)
            line = f"{a[2:]:24s} L {ma*1000:8.1f} g   R {mb*1000:8.1f} g"
            if diff < 0.01:
                print(f"{OK}{line}")
            else:
                say(WARN, f"{line}   diff {diff*100:.1f}%")

    print(f"\n== result: {problems['ERR']} errors, {problems['WARN']} warnings")
    return problems["ERR"] == 0


# ---------------------------------------------------------------- pybullet
def view(urdf_path, drop):
    try:
        import pybullet as p
        import pybullet_data
    except ImportError:
        sys.exit("pybullet not installed:  pip3 install pybullet")
    import time

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    flags = p.URDF_USE_INERTIA_FROM_FILE | p.URDF_MAINTAIN_LINK_ORDER
    old = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(urdf_path)))  # so relative mesh paths resolve
    if drop:
        p.loadURDF("plane.urdf")
        p.setGravity(0, 0, -9.81)
        robot = p.loadURDF(os.path.basename(urdf_path), [0, 0, 1.0], flags=flags, useFixedBase=False)
    else:
        robot = p.loadURDF(os.path.basename(urdf_path), [0, 0, 0], flags=flags, useFixedBase=True)
    os.chdir(old)

    sliders = []
    for i in range(p.getNumJoints(robot)):
        info = p.getJointInfo(robot, i)
        name, jtype, lo, hi = info[1].decode(), info[2], info[8], info[9]
        if jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            if hi <= lo:
                lo, hi = -math.pi, math.pi
            sliders.append((i, p.addUserDebugParameter(name, lo, hi, 0.0)))
            p.setJointMotorControl2(robot, i, p.VELOCITY_CONTROL, force=0)  # free unless slider drives it
    mass = sum(p.getDynamicsInfo(robot, i)[0] for i in range(-1, p.getNumJoints(robot)))
    print(f"\nPyBullet loaded {p.getNumJoints(robot)} joints, total mass {mass:.3f} kg")
    print("Move the sliders (fixed base) or watch it fall (--drop). Close the window to quit.")

    while p.isConnected():
        for i, s in sliders:
            if not drop:
                p.resetJointState(robot, i, p.readUserDebugParameter(s))
        if drop:
            for i, s in sliders:
                p.setJointMotorControl2(robot, i, p.POSITION_CONTROL,
                                        targetPosition=p.readUserDebugParameter(s), force=20)
            p.stepSimulation()
        time.sleep(1 / 240)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urdf")
    ap.add_argument("--view", action="store_true", help="open PyBullet with fixed base and joint sliders")
    ap.add_argument("--drop", action="store_true", help="open PyBullet with free base on a floor, gravity on")
    a = ap.parse_args()
    good = report(a.urdf)
    if a.view or a.drop:
        view(a.urdf, a.drop)
    sys.exit(0 if good else 1)
