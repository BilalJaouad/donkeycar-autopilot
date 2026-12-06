"""
make_figures.py - the figures of the report (report/figures/*.png).

    python make_figures.py

Reads only files that are in logs/ (training outputs and race logs).
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("report/figures", exist_ok=True)


def read_training(name):
    """epoch, train loss, val loss, val steering MAE from logs/train_NAME.txt"""
    rows = []
    for line in open(f"logs/train_{name}.txt"):
        m = re.match(r"epoch\s+(\d+)\s+train loss ([\d.]+)\s+val loss ([\d.]+)\s+val steering MAE ([\d.]+)", line)
        if m:
            rows.append([float(x) for x in m.groups()])
    return list(zip(*rows))


# 1. training curves
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for name in ["v1", "v3", "race3", "race5"]:
    if not os.path.exists(f"logs/train_{name}.txt"):
        continue
    ep, tl, vl, vs = read_training(name)
    ax[0].plot(ep, vl, label=name)
    ax[1].plot(ep, vs, label=name)
    if name == "race3":
        ax[0].plot(ep, tl, "--", color="grey", label="race3 (train loss)")
ax[0].set_title("loss per epoch")
ax[0].set_xlabel("epoch")
ax[0].legend()
ax[1].set_title("validation steering error (MAE)")
ax[1].set_xlabel("epoch")
ax[1].axhline(0.265, color="red", ls=":", label="baseline (always the mean)")
ax[1].legend()
plt.tight_layout()
plt.savefig("report/figures/training.png", dpi=110)
plt.close()

# 2. interventions per model (2 laps on each of the 8 tracks, from logs/survey_*.txt)
# careful: race1 was counted with the older, stricter road edges on circuit_launch/mountain_track
models = ["race1", "race2", "race3", "race3_cam"]
interventions = [19, 2, 2, 2]
# (race4 and race5 were tested with race.py instead, see the race test table in the report)
plt.figure(figsize=(5, 3.2))
plt.bar(models, interventions, color="#4a7")
for i, v in enumerate(interventions):
    plt.text(i, v + 0.5, str(v), ha="center")
plt.ylabel("times the car had to be put back")
plt.title("mistakes over the 8 tracks (lower is better)")
plt.tight_layout()
plt.savefig("report/figures/interventions.png", dpi=110)
plt.close()

# 3. race test on circuit_launch (race.py, nobody helps): race3 vs race5
races = [("race3_circuit_launch_fail", "race3 on circuit_launch"),
         ("race5_circuit_launch_1", "race5 on circuit_launch (3 perfect laps)")]
races = [(f, t) for f, t in races if os.path.exists(f"logs/{f}.jsonl")]
if races:
    fig, axes = plt.subplots(len(races), 1, figsize=(9, 2.4 * len(races)), squeeze=False)
    for ax, (f, title) in zip(axes[:, 0], races):
        rows = [json.loads(l) for l in open(f"logs/{f}.jsonl")]
        t = [r["frame"] * 0.05 for r in rows]
        ax.plot(t, [r["cte"] for r in rows], lw=1, label="distance to centre line (cte)")
        ax.plot(t, [r["steering"] for r in rows], lw=0.6, alpha=0.6, label="steering")
        for edge in (-0.75, 0.75):
            ax.axhline(edge, color="red", ls=":", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xlim(0, 47)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    axes[-1, 0].set_xlabel("time (s); red dotted = road edges")
    plt.tight_layout()
    plt.savefig("report/figures/races.png", dpi=110)
    plt.close()

print("figures written to report/figures/")
