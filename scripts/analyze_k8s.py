"""Summarize and plot a Kubernetes scheduling log from intentsched_scheduler.
Awake nodes and decision latency are measured from real placements;
power and latency factor are MODELLED from pod requests (virtual capacity).
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "results/k8s_demo.csv"
rows = list(csv.DictReader(open(path)))
if not rows:
    sys.exit("empty log")

x = np.arange(len(rows))
ver = np.array([int(r["pref_version"]) for r in rows])
awake = np.array([int(r["awake_nodes"]) for r in rows])
power = np.array([float(r["modelled_power"]) for r in rows])
lat = np.array([float(r["latency_factor"]) for r in rows])
dec = np.array([float(r["decision_ms"]) for r in rows])
bind = np.array([float(r["bind_ms"]) for r in rows])

print(f"\nKUBERNETES RUN: {path}  ({len(rows)} pods placed)")
print(f"{'pref':<26}{'pods':>6}{'awake':>8}{'power':>9}{'lat x':>8}"
      f"{'lat>4x %':>10}{'relaxed':>9}")
for v in sorted(set(ver)):
    sel = ver == v
    mode = rows[int(np.where(sel)[0][0])]["pref_mode"]
    relaxed = sum(int(r["cap_relaxed"]) for r, s in zip(rows, sel) if s)
    print(f"v{v} {mode:<23}{sel.sum():>6}{awake[sel].mean():>8.2f}"
          f"{power[sel].mean():>9.3f}{lat[sel].mean():>8.2f}"
          f"{100*np.mean(lat[sel] > 4):>10.1f}{relaxed:>9}")
print(f"\nDecision latency: mean {dec.mean():.1f} ms, "
      f"p95 {np.percentile(dec, 95):.1f} ms | bind: mean {bind.mean():.1f} "
      f"ms, p95 {np.percentile(bind, 95):.1f} ms")

nodes = sorted(set(r["node"] for r in rows))
print("Placements per node:",
      {n: sum(r["node"] == n for r in rows) for n in nodes})

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
axes[0].step(x, awake, where="post")
axes[0].set_ylabel("Awake nodes")
axes[1].plot(x, power)
axes[1].set_ylabel("Modelled power")
axes[2].plot(x, lat)
axes[2].axhline(4, color="k", ls=":", label="SLO (4x)")
axes[2].set_ylabel("Latency factor\n(modelled)")
axes[2].set_xlabel("Pod placement index")
for i in np.where(np.diff(ver) != 0)[0]:
    for ax in axes:
        ax.axvline(i + 1, color="red", ls="--")
    axes[0].text(i + 1, awake.max(), f" intent v{ver[i+1]}",
                 color="red", va="top", fontsize=8)
for ax in axes:
    ax.grid(alpha=0.3)
axes[2].legend(fontsize=7)
fig.suptitle("IntentSched on kind: live intent switch")
fig.tight_layout()
out = path.replace(".csv", ".png")
fig.savefig(out, dpi=200)
print(f"Saved {out}")