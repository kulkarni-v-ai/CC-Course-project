"""
Trade-off plots, Pareto analysis and paired statistics for simulator v2.
All energy values are MODELLED proxies; latency is an M/M/1 slowdown proxy.
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

FILES = {
    "v2 (myopic)": "results/v2_eval_marginal.csv",
    "v2.1 (aligned)": "results/v2_eval_intentsched_ppo_v21.csv",
    "v2.2 (hybrid)": "results/v2_eval_intentsched_ppo_v22.csv",
}
BASELINES = ["first_fit", "least_loaded", "best_fit", "random",
             "weighted_score"]
PPO_ORDER = ["ppo_energy_max", "ppo_energy", "ppo_balanced",
             "ppo_latency", "ppo_latency_max"]
METRICS = ["energy_total", "mean_latency_factor", "slo_violation_rate",
           "mean_awake_nodes"]


def load(path):
    data = defaultdict(lambda: defaultdict(dict))  # sched -> metric -> seed
    with open(path) as f:
        for r in csv.DictReader(f):
            for m in METRICS:
                data[r["scheduler"]][m][int(r["seed"])] = float(r[m])
    return data


def summary(data, sched, metric):
    v = np.array(list(data[sched][metric].values()))
    return v.mean(), v.std(ddof=1)


def paired(data_a, sa, data_b, sb, metric):
    seeds = sorted(data_a[sa][metric])
    a = np.array([data_a[sa][metric][s] for s in seeds])
    b = np.array([data_b[sb][metric][s] for s in seeds])
    d = a - b
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(),
                          scale=stats.sem(d)) if d.std() > 0 else (0, 0)
    try:
        p = stats.wilcoxon(a, b).pvalue
    except ValueError:
        p = float("nan")
    return d.mean(), ci, p


all_data = {k: load(v) for k, v in FILES.items()}
base = all_data["v2.2 (hybrid)"]

# ---------- Plot 1: energy vs latency ----------
fig, ax = plt.subplots(figsize=(8, 5.5))
markers = {"first_fit": "s", "least_loaded": "^", "best_fit": "v",
           "random": "x", "weighted_score": "D"}
for b in BASELINES:
    e, es = summary(base, b, "energy_total")
    l, ls = summary(base, b, "mean_latency_factor")
    ax.errorbar(e, l, xerr=es, yerr=ls, fmt=markers[b], color="gray",
                capsize=3, label=b)
colors = {"v2 (myopic)": "tab:red", "v2.1 (aligned)": "tab:orange",
          "v2.2 (hybrid)": "tab:blue"}
for name, data in all_data.items():
    es_ = [summary(data, p, "energy_total") for p in PPO_ORDER]
    ls_ = [summary(data, p, "mean_latency_factor") for p in PPO_ORDER]
    ax.errorbar([x[0] for x in es_], [y[0] for y in ls_],
                xerr=[x[1] for x in es_], yerr=[y[1] for y in ls_],
                fmt="o-", color=colors[name], capsize=3,
                label=f"PPO {name}")
    if name == "v2.2 (hybrid)":
        for p, (e, _), (l, _) in zip(PPO_ORDER, es_, ls_):
            ax.annotate(p.replace("ppo_", ""), (e, l), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("Modelled cluster energy (normalized units)")
ax.set_ylabel("Mean latency slowdown factor (M/M/1 proxy)")
ax.set_title("Energy–latency trade-off, 10 shared-workload seeds")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("results/tradeoff_v2.png", dpi=200)

# ---------- Plot 2: SLO violations vs energy ----------
fig, ax = plt.subplots(figsize=(8, 5.5))
for b in BASELINES:
    e, _ = summary(base, b, "energy_total")
    s, ss = summary(base, b, "slo_violation_rate")
    ax.errorbar(e, s, yerr=ss, fmt=markers[b], color="gray", capsize=3,
                label=b)
for name, data in all_data.items():
    xs = [summary(data, p, "energy_total")[0] for p in PPO_ORDER]
    ys = [summary(data, p, "slo_violation_rate")[0] for p in PPO_ORDER]
    ax.plot(xs, ys, "o-", color=colors[name], label=f"PPO {name}")
ax.set_xlabel("Modelled cluster energy (normalized units)")
ax.set_ylabel("SLO violation rate (%) [slowdown > 4x]")
ax.set_title("SLO violations vs energy")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("results/slo_vs_energy.png", dpi=200)

# ---------- Pareto front over all mean points ----------
points = []
for b in BASELINES:
    points.append((b, summary(base, b, "energy_total")[0],
                   summary(base, b, "mean_latency_factor")[0]))
for name, data in all_data.items():
    for p in PPO_ORDER:
        points.append((f"{name}:{p}",
                       summary(data, p, "energy_total")[0],
                       summary(data, p, "mean_latency_factor")[0]))
pareto = [p for p in points if not any(
    (q[1] <= p[1] and q[2] <= p[2]) and (q[1] < p[1] or q[2] < p[2])
    for q in points)]
print("\nPARETO-OPTIMAL (energy, latency) — lower is better for both")
for name, e, l in sorted(pareto, key=lambda x: x[1]):
    print(f"  {name:<34} energy={e:7.1f}  latency={l:5.2f}")

# ---------- Paired statistics ----------
v21 = all_data["v2.1 (aligned)"]
tests = [
    ("Steering: v2.2 energy_max vs latency_max",
     base, "ppo_energy_max", base, "ppo_latency_max"),
    ("Steering: v2.2 energy vs latency",
     base, "ppo_energy", base, "ppo_latency"),
    ("v2.1 balanced vs least_loaded",
     v21, "ppo_balanced", base, "least_loaded"),
    ("v2.1 balanced vs best_fit",
     v21, "ppo_balanced", base, "best_fit"),
]
print("\nPAIRED TESTS (same 10 seeds; diff = A - B; Wilcoxon p-value)")
for title, da, sa, db, sb in tests:
    print(f"\n{title}")
    for m in METRICS:
        mean_d, ci, p = paired(da, sa, db, sb, m)
        print(f"  {m:<22} diff={mean_d:9.3f}  "
              f"95% CI=[{ci[0]:8.3f}, {ci[1]:8.3f}]  p={p:.4f}")
print("\nSaved results/tradeoff_v2.png and results/slo_vs_energy.png")