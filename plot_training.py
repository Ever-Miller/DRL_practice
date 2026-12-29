"""Draw pong_training.png from the log written by pong.py."""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "pong_training.csv"
with open(path) as f:
    rows = list(csv.DictReader(f))
steps = [int(r["step"]) / 1000 for r in rows]

fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
ax.axhline(0, color="#bbbbbb", lw=1)
ax.plot(steps, [float(r["eval_score"]) for r in rows], color="#1f5fbf", lw=2,
        marker="o", ms=4, label="evaluation, 10 games without exploration")
ax.plot(steps, [float(r["train_score_last_20"]) for r in rows], color="#c76a15",
        lw=2, ls="--", label="last 20 training games")
ax.set(xlabel="decisions made (thousands)", ylabel="score (agent minus opponent)",
       ylim=(-22, 22), title="Pong training")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("pong_training.png")
