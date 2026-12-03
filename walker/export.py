"""
Everything for one robot in one zip: robots/<name>/ -> results/<name>_<UTC time>.zip

Inside: robot.json + robot.xml + robot.urdf + meshes (the robot configuration),
runs/<run>/ (final policy, every checkpoint, config.json, progress.csv, TensorBoard
logs), eval/ (evaluation results), videos/, and plots/<run>_training.png drawn
here from progress.csv.
"""
import csv
import datetime
import os
import zipfile

RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results"))


def plot(rdir, out_png):
    path = os.path.join(rdir, "progress.csv")
    if not os.path.exists(path):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None

    def col(k):
        return [float(r[k]) if r.get(k) not in (None, "") else float("nan") for r in rows]
    x = [v / 1e6 for v in col("time/total_timesteps")]
    panels = [("rollout/ep_rew_mean", "episode reward"), ("walk/episode_s", "episode length, s"),
              ("walk/fell", "fraction of episodes ending in a fall"), ("walk/speed", "forward speed, m/s")]
    panels = [p for p in panels if p[0] in rows[0]]
    fig, ax = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4))
    for a, (k, title) in zip(ax if len(panels) > 1 else [ax], panels):
        a.plot(x, col(k)); a.set_title(title); a.set_xlabel("steps (M)"); a.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def export(robot_dir):
    name = os.path.basename(robot_dir.rstrip("/"))
    runs = os.path.join(robot_dir, "runs")
    for run in sorted(os.listdir(runs)) if os.path.isdir(runs) else []:
        plot(os.path.join(runs, run), os.path.join(robot_dir, "plots", f"{run}_training.png"))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    zpath = os.path.join(RESULTS_DIR, f"{name}_{stamp}.zip")
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(robot_dir):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.join(name, os.path.relpath(p, robot_dir)))
                n += 1
    mb = os.path.getsize(zpath) / 1e6
    print(f"[export] {n} files, {mb:.1f} MB -> {zpath}")
    return zpath
