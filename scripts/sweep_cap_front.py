"""A2: SLO-safe Pareto front. Every policy gets the same cap (0.75).
PPO is swept over its preference range (no cherry-picking). Simulator only.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_slo_cap import CAP, SEEDS, heur, ppo_factory, run  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402

PREFS = [(0.90, 0.05, 0.05), (0.80, 0.10, 0.10), (0.70, 0.20, 0.10),
         (0.50, 0.40, 0.10), (1 / 3, 1 / 3, 1 / 3), (0.20, 0.70, 0.10),
         (0.10, 0.80, 0.10)]
BAL = [1 / 3, 1 / 3, 1 / 3]

CONFIGS = [(f"ppo_cap e={p[0]:.2f}", ppo_factory, list(p), CAP, "ppo")
           for p in PREFS]
CONFIGS += [
    ("best_fit_cap", heur("best_fit"), BAL, CAP, "heur"),
    ("first_fit_cap", heur("first_fit"), BAL, CAP, "heur"),
    ("weighted_score_cap", heur("weighted_score"), BAL, CAP, "heur"),
    ("least_loaded", heur("least_loaded"), BAL, None, "heur"),
]
METRICS = ["energy_total", "mean_latency_factor", "p95_latency_factor",
           "slo_violation_rate", "mean_awake_nodes"]


def main():
    agg = {}
    rows = []
    workloads = {s: generate_workload_v2(s) for s in SEEDS}
    for name, factory, pref, cap, kind in CONFIGS:
        ms = [run(factory(s), workloads[s], pref, cap, False) for s in SEEDS]
        agg[name] = {k: (np.mean([m[k] for m in ms]),
                         np.std([m[k] for m in ms])) for k in METRICS}
        agg[name]["kind"] = kind
        for s, m in zip(SEEDS, ms):
            rows.append({"config": name, "seed": s,
                         **{k: m[k] for k in METRICS}})
        print(f"{name} done")

    names = list(agg)
    E = {n: agg[n]["energy_total"][0] for n in names}
    L = {n: agg[n]["mean_latency_factor"][0] for n in names}
    pareto = [n for n in names if not any(
        E[o] <= E[n] and L[o] <= L[n] and (E[o] < E[n] or L[o] < L[n])
        for o in names if o != n)]

    print(f"\nSLO-SAFE FRONT (cap={CAP}, n={len(SEEDS)} seeds; "
          "* = Pareto-optimal on energy vs mean latency)")
    print(f"{'Config':<22}{'Energy':>16}{'MeanLat':>14}{'p95Lat':>14}"
          f"{'SLO%':>10}{'Awake':>10}")
    for n in sorted(names, key=lambda x: E[x]):
        a = agg[n]
        print(f"{n:<20}{'*' if n in pareto else ' ':>2}"
              f"{a['energy_total'][0]:>10.1f}±{a['energy_total'][1]:<5.1f}"
              f"{a['mean_latency_factor'][0]:>10.2f}±"
              f"{a['mean_latency_factor'][1]:<3.2f}"
              f"{a['p95_latency_factor'][0]:>12.2f}"
              f"{a['slo_violation_rate'][0]:>12.2f}"
              f"{a['mean_awake_nodes'][0]:>10.2f}")

    os.makedirs("results", exist_ok=True)
    with open("results/slo_cap_front.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed"] + METRICS)
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    for n in names:
        is_ppo = agg[n]["kind"] == "ppo"
        ax.errorbar(E[n], L[n], xerr=agg[n]["energy_total"][1],
                    yerr=agg[n]["mean_latency_factor"][1],
                    fmt="o" if is_ppo else "s",
                    color="tab:blue" if is_ppo else "tab:orange",
                    ms=7 if n in pareto else 5, capsize=2, alpha=0.9)
        ax.annotate(n.replace("ppo_cap ", ""), (E[n], L[n]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ppo_names = sorted([n for n in names if agg[n]["kind"] == "ppo"],
                       key=lambda x: E[x])
    ax.plot([E[n] for n in ppo_names], [L[n] for n in ppo_names],
            "--", color="tab:blue", alpha=0.5, label="PPO + cap (sweep)")
    ax.scatter([], [], marker="s", color="tab:orange", label="heuristics")
    ax.set_xlabel("Modelled energy (proxy)")
    ax.set_ylabel("Mean modelled latency factor")
    ax.set_title(f"SLO-safe operating points (cap {CAP}, simulator, n=10)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/slo_cap_front.png", dpi=150)
    print("\nSaved results/slo_cap_front.csv and slo_cap_front.png")


if __name__ == "__main__":
    main()