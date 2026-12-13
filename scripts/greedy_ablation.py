"""A3 ablation: PPO vs one-step greedy on the SAME objective.
Greedy tries every allowed node on a copy of the env and picks the one with
the highest immediate reward (same preference, same cap, same hybrid reward
PPO was trained on). The only difference is learned lookahead.
Held-out seeds 1000-1009. SIMULATOR results only.
Usage: MODEL=rl/models/intentsched_ppo_v22.zip \
       PYTHONPATH="$PWD" python scripts/greedy_ablation.py
"""
import copy
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_slo_cap import CAP, MODEL, SEEDS, ppo_factory, run  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402

PREFS = [(0.90, 0.05, 0.05), (0.80, 0.10, 0.10), (0.70, 0.20, 0.10),
         (0.50, 0.40, 0.10), (1 / 3, 1 / 3, 1 / 3), (0.20, 0.70, 0.10),
         (0.10, 0.80, 0.10)]
METRICS = ["energy_total", "mean_latency_factor", "p95_latency_factor",
           "slo_violation_rate", "mean_awake_nodes", "success_rate"]
TAG = os.path.splitext(os.path.basename(MODEL))[0]
OUT = f"results/greedy_ablation_{TAG}.csv"


def greedy_factory(_seed):
    def act(env, obs):
        cand = np.flatnonzero(env.action_masks())
        if len(cand) == 1:
            return int(cand[0])
        best_a, best_r = int(cand[0]), -np.inf
        for a in cand:                      # lowest index wins ties
            trial = copy.deepcopy(env)
            _, r, *_ = trial.step(int(a))
            if r > best_r:
                best_a, best_r = int(a), r
        return best_a
    return act


def ptest(x, y):
    try:
        return f"{wilcoxon(x, y).pvalue:.3f}"
    except ValueError:
        return "n/a"


def main():
    wls = {s: generate_workload_v2(s) for s in SEEDS}
    rows, summary = [], []
    settings = [(p, CAP) for p in PREFS] + [((0.80, 0.10, 0.10), None)]
    for pref, cap in settings:
        label = f"e={pref[0]:.2f}" + (" cap" if cap else " NOcap")
        res = {}
        for name, fac in (("ppo", ppo_factory), ("greedy", greedy_factory)):
            res[name] = [run(fac(s), wls[s], list(pref), cap, False)
                         for s in SEEDS]
            for s, m in zip(SEEDS, res[name]):
                rows.append({"setting": label, "policy": name, "seed": s,
                             **{k: m[k] for k in METRICS}})
        P = {k: np.array([m[k] for m in res["ppo"]]) for k in METRICS}
        G = {k: np.array([m[k] for m in res["greedy"]]) for k in METRICS}
        summary.append((label, P, G))
        print(f"{label} done")

    print(f"\nPPO ({TAG}) vs ONE-STEP GREEDY, same objective "
          f"(n={len(SEEDS)}, paired Wilcoxon; diff = PPO - greedy)")
    print(f"{'Setting':<13}{'E ppo':>8}{'E grd':>8}{'dE':>8}{'p':>7}"
          f"{'L ppo':>8}{'L grd':>8}{'dL':>7}{'p':>7}"
          f"{'SLO ppo':>9}{'SLO grd':>9}{'Succ g':>8}")
    for label, P, G in summary:
        dE = (P["energy_total"] - G["energy_total"]).mean()
        dL = (P["mean_latency_factor"] - G["mean_latency_factor"]).mean()
        print(f"{label:<13}"
              f"{P['energy_total'].mean():>8.1f}"
              f"{G['energy_total'].mean():>8.1f}{dE:>+8.1f}"
              f"{ptest(P['energy_total'], G['energy_total']):>7}"
              f"{P['mean_latency_factor'].mean():>8.2f}"
              f"{G['mean_latency_factor'].mean():>8.2f}{dL:>+7.2f}"
              f"{ptest(P['mean_latency_factor'], G['mean_latency_factor']):>7}"
              f"{P['slo_violation_rate'].mean():>9.1f}"
              f"{G['slo_violation_rate'].mean():>9.1f}"
              f"{G['success_rate'].mean():>8.1f}")

    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "policy", "seed"]
                           + METRICS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT}")
    print("Reading: PPO better on BOTH energy and latency at a setting = "
          "lookahead adds value there. Mixed signs = a trade-off, not a win.")


if __name__ == "__main__":
    main()