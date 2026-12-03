#!/usr/bin/env python3
"""
plots.py - the experiment's graphs, from files the run and the evaluations wrote.

    python plots.py --run z2_hwobs_ft3M --base eval/passbar_baseline.json --new eval/passbar_z2_hwobs.json

  plots/training.png    episode reward, walking time, termination reasons, policy std, KL
  plots/walk_eval.png   eval.csv: deterministic 10 s walks at three speeds during training
  plots/passbar.png     the 96 estimator trials: alive time per start, baseline vs new
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for r in rows:
        for k, v in r.items():
            try:
                cols.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                cols.setdefault(k, []).append(np.nan)
    return {k: np.array(v) for k, v in cols.items()}


def training(run_dir, out):
    p = read_csv(os.path.join(run_dir, "progress.csv"))
    x = p["time/total_timesteps"] / 1e6
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    ax = ax.ravel()
    ax[0].plot(x, p["rollout/ep_rew_mean"]); ax[0].set_title("episode reward (mean of last 100)")
    ax[1].plot(x, p["episode/walk_s_mean"]); ax[1].set_title("episode length, s (20 s max)")
    for k in ("time", "tilt", "height", "unstable"):
        if f"episode/end_{k}" in p:
            ax[2].plot(x, p[f"episode/end_{k}"], label=k)
    ax[2].legend(); ax[2].set_title("how episodes end (fraction)")
    ax[3].plot(x, p["train/std"]); ax[3].set_title("policy action std")
    ax[4].plot(x, p["train/approx_kl"]); ax[4].axhline(0.03, ls="--", c="k", lw=0.8)
    ax[4].set_title("approx KL (target_kl 0.03)")
    ax[5].plot(x, p["train/value_loss"]); ax[5].set_title("value loss")
    for a in ax:
        a.set_xlabel("fine-tune steps (M)"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def walk_eval(run_dir, out):
    path = os.path.join(run_dir, "eval.csv")
    if not os.path.exists(path):
        return
    e = read_csv(path)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for v in sorted(set(e["v"])):
        s = e["v"] == v
        steps = sorted(set(e["steps"][s]))
        alive = [e["alive_s"][s & (e["steps"] == t)].mean() for t in steps]
        tilt = [e["tilt95_deg"][s & (e["steps"] == t)].mean() for t in steps]
        ax[0].plot(np.array(steps) / 1e6, alive, marker="o", label=f"{v:.2f} m/s")
        ax[1].plot(np.array(steps) / 1e6, tilt, marker="o", label=f"{v:.2f} m/s")
    ax[0].set_title("deterministic walk, training sim + DR: alive s (of 10)")
    ax[1].set_title("tilt p95, deg")
    for a in ax:
        a.legend(); a.grid(alpha=0.3); a.set_xlabel("fine-tune steps (M)")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def passbar(base, new, out):
    B, N = json.load(open(base)), json.load(open(new))
    tb = np.array([t["alive_s"] for t in B["modes"]["est"]["trials"]])
    tn = np.array([t["alive_s"] for t in N["modes"]["est"]["trials"]])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[3, 1]))
    k = np.arange(len(tb))
    ax[0].bar(k - 0.2, tb, 0.4, label=f"{B['policy']} ({(tb >= 10).sum()}/96, mean {tb.mean():.2f} s)")
    ax[0].bar(k + 0.2, tn, 0.4, label=f"{N['policy']} ({(tn >= 10).sum()}/96, mean {tn.mean():.2f} s)")
    ax[0].set_xlabel("start (phase k/96, paired seeds)"); ax[0].set_ylabel("alive, s")
    ax[0].legend(loc="lower right"); ax[0].set_title("firmware estimator, measured IMU noise, IMU mount +-2 deg, switch 0.5-3 mm")
    ax[1].boxplot([tb, tn], tick_labels=["baseline", "new"]); ax[1].axhline(8.9, ls="--", c="r", lw=1)
    ax[1].set_title("mean must be > 8.9 s")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base")
    ap.add_argument("--new")
    a = ap.parse_args()
    run_dir = os.path.join(HERE, "runs", a.run)
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    training(run_dir, os.path.join(HERE, "plots", "training.png"))
    walk_eval(run_dir, os.path.join(HERE, "plots", "walk_eval.png"))
    if a.base and a.new:
        passbar(a.base, a.new, os.path.join(HERE, "plots", "passbar.png"))


if __name__ == "__main__":
    main()
