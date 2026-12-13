"""Analyse results/k8s_final: per-config mean +/- std over seeds, and
paired comparisons. With n=5 seeds, Wilcoxon cannot go below p=0.0625, so
we report sign consistency (k/5 seeds) and a paired t-test.
Power and latency factor are MODELLED proxies; awake nodes comes from
actual placements; decision/bind times are MEASURED.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402

D = os.environ.get("K8S_DIR", "results/k8s_final")
ORDER = ["scorer_energy", "scorer_latency", "ppo_energy", "ppo_latency", "bestfit_cap", "bestfit",
         "least_loaded", "ppo_v22_energy"]


def per_run(path):
    r = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(x[k]) for x in r])  # noqa: E731
    lat = f("latency_factor")
    dec = f("decision_ms")
    return {"pods": len(r), "awake": f("awake_nodes").mean(),
            "power": f("modelled_power").mean(), "lat": lat.mean(),
            "over4": 100 * np.mean(lat > 4.0), "dec": dec.mean(),
            "dec_p95": np.percentile(dec, 95), "bind": f("bind_ms").mean(),
            "relax": f("cap_relaxed").sum(), "pending": f("pending_s").mean()}


runs = defaultdict(dict)
for p in glob.glob(f"{D}/*_s*.csv"):
    m = re.match(r"(.+)_s(\d+)\.csv", os.path.basename(p))
    if m:
        runs[m.group(1)][int(m.group(2))] = per_run(p)
cfgs = [c for c in ORDER if c in runs] + sorted(set(runs) - set(ORDER))

cols = [("pods", "Pods", 0), ("awake", "Awake", 2), ("power", "Power*", 3),
        ("lat", "Lat x*", 2), ("over4", ">4x %*", 1), ("dec", "Dec ms", 1),
        ("dec_p95", "p95 ms", 1), ("bind", "Bind ms", 1),
        ("relax", "Relax", 1), ("pending", "Pend s", 1)]
print("\nFINAL KIND BENCHMARK (mean ± std over seeds; * = modelled proxy)")
print(f"{'Config':<16}{'n':>3}" + "".join(f"{h:>15}" for _, h, _ in cols))
summary = {}
for c in cfgs:
    seeds = sorted(runs[c])
    line = f"{c:<16}{len(seeds):>3}"
    for k, _, d in cols:
        v = np.array([runs[c][s][k] for s in seeds])
        summary[(c, k)] = v.mean()
        line += f"{v.mean():>9.{d}f}±{v.std():<5.{d}f}"
    print(line)

PAIRS = [("scorer_energy", "scorer_latency"),
         ("scorer_energy", "bestfit_cap"),
         ("scorer_energy", "least_loaded"),
         ("scorer_latency", "least_loaded"),
         ("ppo_energy", "ppo_latency"), ("ppo_energy", "bestfit_cap"),
         ("ppo_energy", "least_loaded"), ("ppo_energy", "ppo_v22_energy"),
         ("ppo_latency", "least_loaded")]
print("\nPAIRED COMPARISONS (diff = A - B; k/n = seeds with diff < 0)")
for a, b in PAIRS:
    if a not in runs or b not in runs:
        continue
    common = sorted(set(runs[a]) & set(runs[b]))
    print(f"\n{a} vs {b}  (n={len(common)})")
    for k in ("power", "lat", "over4", "awake"):
        x = np.array([runs[a][s][k] for s in common])
        y = np.array([runs[b][s][k] for s in common])
        d = x - y
        try:
            p = ttest_rel(x, y).pvalue
            ps = "n/a" if np.isnan(p) else f"{p:.4f}"
        except ValueError:
            ps = "n/a"
        print(f"  {k:<7} diff={d.mean():+8.3f}  lower in "
              f"{int((d < 0).sum())}/{len(d)} seeds  paired-t p={ps}")

os.makedirs(D, exist_ok=True)
with open(f"{D}/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["config", "seed"] + [k for k, _, _ in cols])
    for c in cfgs:
        for s in sorted(runs[c]):
            w.writerow([c, s] + [round(runs[c][s][k], 4) for k, _, _ in cols])

fig, ax = plt.subplots(figsize=(7, 5))
for c in cfgs:
    seeds = sorted(runs[c])
    px = np.array([runs[c][s]["power"] for s in seeds])
    ly = np.array([runs[c][s]["lat"] for s in seeds])
    ax.errorbar(px.mean(), ly.mean(), xerr=px.std(), yerr=ly.std(),
                fmt="o" if c.startswith("ppo") else "s", capsize=3)
    ax.annotate(c, (px.mean(), ly.mean()), textcoords="offset points",
                xytext=(6, 4), fontsize=8)
ax.set_xlabel("Mean modelled cluster power (proxy)")
ax.set_ylabel("Mean modelled latency factor (proxy)")
ax.set_title("Final kind benchmark (5 workers on one laptop)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{D}/k8s_final.png", dpi=150)
print(f"\nSaved {D}/summary.csv and {D}/k8s_final.png")