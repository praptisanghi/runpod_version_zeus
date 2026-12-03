"""Where things live, and finding the newest policy."""
import glob
import os
import re

CKPT_RE = re.compile(r"ppo_(\d+)_steps\.zip$")


def run_dir(robot_dir, run):
    return os.path.join(robot_dir, "runs", run)


def latest_checkpoint(rdir):
    """(zip, vecnorm pkl, steps) of the newest checkpoint in a run, or None."""
    best = None
    for p in glob.glob(os.path.join(rdir, "ckpt", "ppo_*_steps.zip")):
        m = CKPT_RE.search(p)
        if m and (best is None or int(m.group(1)) > best[2]):
            pkl = os.path.join(rdir, "ckpt", f"ppo_vecnormalize_{m.group(1)}_steps.pkl")
            if os.path.exists(pkl):
                best = (p, pkl, int(m.group(1)))
    return best


def best_policy(rdir, steps=None):
    """final.zip if training finished, else the newest checkpoint; None if neither.
    steps: that checkpoint instead (the one at or just below it)."""
    if steps is not None:
        cks = []
        for p in glob.glob(os.path.join(rdir, "ckpt", "ppo_*_steps.zip")):
            m = CKPT_RE.search(p)
            pkl = os.path.join(rdir, "ckpt", f"ppo_vecnormalize_{m.group(1)}_steps.pkl") if m else ""
            if m and int(m.group(1)) <= steps and os.path.exists(pkl):
                cks.append((int(m.group(1)), p, pkl))
        if not cks:
            return None
        n, p, pkl = max(cks)
        return p, pkl, f"{n:,} steps"
    z, p = os.path.join(rdir, "final.zip"), os.path.join(rdir, "final_vecnorm.pkl")
    if os.path.exists(z) and os.path.exists(p):
        ck = latest_checkpoint(rdir)
        if ck is None or os.path.getmtime(z) >= os.path.getmtime(ck[0]):
            return z, p, "final"
    ck = latest_checkpoint(rdir)
    return (ck[0], ck[1], f"{ck[2]:,} steps") if ck else None


def load_policy(robot_dir, rdir, steps=None):
    """(predict(obs) -> action, label) for the run's best policy, or (None, None)."""
    found = best_policy(rdir, steps)
    if not found:
        return None, None
    import pickle

    from stable_baselines3 import PPO
    model = PPO.load(found[0], device="cpu")
    with open(found[1], "rb") as f:
        vn = pickle.load(f)

    def predict(obs):
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        return a[0]
    return predict, found[2]
