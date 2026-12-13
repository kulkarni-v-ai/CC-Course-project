"""Greedy-guided PPO (top-k hybrid). Greedy ranks allowed nodes by the SAME
immediate reward; PPO chooses only among the top-k (via the action mask).
k=1 == greedy, k=N == PPO. Reports k=2 and k=3 (no post-hoc selection).
Held-out seeds 1000-1009, cap 0.75. SIMULATOR results only.
"""
import copy
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_slo_cap as esc  # noqa: E402
from greedy_ablation import PREFS, greedy_factory  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402

TAG = os.path.splitext(os.path.basename(esc.MODEL))[0]
OUT = f"results/hybrid_topk_{TAG}.csv"
METRICS = ["energy_total", "mean_latency_factor", "p95_latency_factor",
           "slo_violation_rate", "mean_awake_nodes", "total_reward"]


def topk_factory(k):
    def fac(_seed):
        def act(env, obs):
            mask = env.action_masks()
            cand = np.flatnonzero(mask)
            if len(cand) <= 1:
                return int(cand[0])
            rs = []
            for a in cand:
                trial = copy.deepcopy(env)
                _, r, *_ = trial.step(int(a))
                rs.append(r)
            keep = cand[np.argsort(-np.array(rs), kind="stable")[:k]]
            m2 = np.zeros_like(mask)
            m2[keep] = True
            a, _ = esc.model.predict(obs, action_masks=m2,
                                     deterministic=True)
            return int(a)
        return act
    return fac


POLICIES = [("ppo", esc.ppo_factory), ("greedy", greedy_factory),
            ("top2", topk_factory(2)), ("top3", topk_factory(3))]


def p(x, y):
    try:
        return f"{wilcoxon(x, y).pvalue:.3f}"
    except ValueError:
        return "n/a"


def main():
    wls = {s: generate_workload_v2(s) for s in esc.SEEDS}
    rows, table = [], []
    for pref in PREFS:
        res = {}
        for name, fac in POLICIES:
            res[name] = {k: np.array([0.0] * len(esc.SEEDS)) for k in METRICS}
            for i, s in enumerate(esc.SEEDS):
                m = esc.run(fac(s), wls[s], list(pref), esc.CAP, False)
                for k in METRICS:
                    res[name][k][i] = m.get(k, np.nan)
                rows.append({"e": pref[0], "policy": name, "seed": s,
                             **{k: m.get(k, np.nan) for k in METRICS}})
        table.append((pref[0], res))
        print(f"e={pref[0]:.2f} done")

    print(f"\nTOP-K HYBRID vs PPO ({TAG}) vs GREEDY  (cap {esc.CAP}, "
          f"n={len(esc.SEEDS)})   energy / mean latency")
    print(f"{'e':<6}" + "".join(f"{n:>18}" for n, _ in POLICIES)
          + f"{'top2-greedy dE (p)':>24}{'dL (p)':>16}")
    for e, res in table:
        line = f"{e:<6.2f}"
        for n, _ in POLICIES:
            line += (f"{res[n]['energy_total'].mean():>10.1f} /"
                     f"{res[n]['mean_latency_factor'].mean():>5.2f}")
        g, t = res["greedy"], res["top2"]
        dE = (t["energy_total"] - g["energy_total"]).mean()
        dL = (t["mean_latency_factor"] - g["mean_latency_factor"]).mean()
        line += (f"{dE:>+14.1f} ({p(t['energy_total'], g['energy_total'])})"
                 f"{dL:>+8.2f} ({p(t['mean_latency_factor'], g['mean_latency_factor'])})")
        print(line)

    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["e", "policy", "seed"] + METRICS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()