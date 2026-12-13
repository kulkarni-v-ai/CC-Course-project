"""Aggregate the controlled kind benchmark (results/k8s_bench/*.csv).
Awake nodes, placements and decision latency are measured; power and
latency factor are MODELLED from requests (virtual capacity)."""
import csv
import glob
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["ppo_energy", "ppo_latency", "least_loaded", "best_fit"]
data = {}
for f in sorted(glob.glob("results/k8s_bench/*_s*.csv")):
    m = re.match(r".*/(.+)_s(\d+)\.csv$", f)
    rows = list(csv.DictReader(open(f)))
    if not m or not rows:
        continue
    col = lambda k: np.array([float(r[k]) for r in rows])
    lat, dec = col("latency_factor"), col("decision_ms")
    data.setdefault(m.group(1), []).append({
        "pods": len(rows),
        "awake": col("awake_nodes").mean(),
        "power": col("modelled_power").mean(),
        "lat": lat.mean(),
        "slo": 100 * np.mean(lat > 4),
        "dec": dec.mean(),
        "dec95": np.percentile(dec, 95),
    })

keys = [("pods", "Pods", ".0f"), ("awake", "Awake", ".2f"),
        ("power", "Power*", ".3f"), ("lat", "Lat x*", ".2f"),
        ("slo", ">4x %*", ".1f"), ("dec", "Decide ms", ".1f"),
        ("dec95", "p95 ms", ".1f")]
print("\nKIND BENCHMARK (mean ± std over seeds; * = modelled)")
print(f"{'Config':<14}{'n':>3}" + "".join(f"{l:>16}" for _, l, _ in keys))
summary = []
for name in [n for n in ORDER if n in data]:
    runs = data[name]
    line = f"{name:<14}{len(runs):>3}"
    rec = {"config": name, "seeds": len(runs)}
    for k, _, fmt in keys:
        v = np.array([r[k] for r in runs])
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        line += f"{v.mean():>10{fmt}} ±{sd:<4{fmt}}"
        rec[k], rec[k + "_std"] = v.mean(), sd
    print(line)
    summary.append(rec)

with open("results/k8s_bench/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
names = [s["config"] for s in summary]
for ax, (k, title) in zip(axes, [("awake", "Awake nodes (measured)"),
                                  ("power", "Power (modelled)"),
                                  ("slo", "Placements > 4x slowdown (%)")]):
    ax.bar(names, [s[k] for s in summary],
           yerr=[s[k + "_std"] for s in summary], capsize=4,
           color=["tab:green", "tab:red", "gray", "black"][:len(names)])
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("IntentSched on kind (5 workers, shared laptop)")
fig.tight_layout()
fig.savefig("results/k8s_bench/k8s_bench.png", dpi=200)
print("\nSaved results/k8s_bench/summary.csv and k8s_bench.png")