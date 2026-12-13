"""Steering through the utilization cap (the mask actuator) instead of the
preference weights. Every policy gets the SAME cap sweep (fair).
Also: paired tests at cap 0.75 (v24_bc vs greedy / best_fit, v24 vs v24_bc).
Held-out seeds 1000-1009, soft cap. SIMULATOR results only.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_slo_cap import SEEDS, heur, run  # noqa: E402
from greedy_ablation import greedy_factory  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402

CAPS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
PREF = [0.8, 0.1, 0.1]                    # energy intent, fixed
MODELS = {"ppo_v22": "rl/models/intentsched_ppo_v22.zip",
          "ppo_v24_bc": "rl/models/intentsched_ppo_v24_bc.zip",
          "ppo_v24": "rl/models/intentsched_ppo_v24.zip"}
METRICS = ["energy_total", "mean_latency_factor", "p95_latency_factor",
           "slo_violation_rate", "mean_awake_nodes", "success_rate"]


def ppo_fac(model):
    def fac(_seed):
        def act(env, obs):
            a, _ = model.predict(obs, action_masks=env.action_masks(),
                                 deterministic=True)
            return int(a)
        return act
    return fac


POLICIES = {n: ppo_fac(MaskablePPO.load(p, device="cpu"))
            for n, p in MODELS.items()}
POLICIES["best_fit"] = heur("best_fit")
POLICIES["greedy"] = greedy_factory


def ptest(x, y):
    try:
        return f"{wilcoxon(x, y).pvalue:.3f}"
    except ValueError:
        return "n/a"


def main():
    wls = {s: generate_workload_v2(s) for s in SEEDS}
    res, rows = {}, []
    for pol, fac in POLICIES.items():
        for cap in CAPS:
            ms = [run(fac(s), wls[s], PREF, cap, False) for s in SEEDS]
            res[(pol, cap)] = {k: np.array([m[k] for m in ms])
                               for k in METRICS}
            for s, m in zip(SEEDS, ms):
                rows.append({"policy": pol, "cap": cap, "seed": s,
                             **{k: m[k] for k in METRICS}})
        print(f"{pol} done", flush=True)
    ll = [run(heur("least_loaded")(s), wls[s], PREF, None, False)
          for s in SEEDS]
    res[("least_loaded", None)] = {k: np.array([m[k] for m in ll])
                                   for k in METRICS}

    keys = list(res)
    E = {k: res[k]["energy_total"].mean() for k in keys}
    L = {k: res[k]["mean_latency_factor"].mean() for k in keys}
    front = {k for k in keys if not any(
        E[o] <= E[k] and L[o] <= L[k] and (E[o] < E[k] or L[o] < L[k])
        for o in keys if o != k)}

    print(f"\nCAP STEERING (pref {PREF}, n={len(SEEDS)}; * = Pareto-optimal "
          "on energy vs mean latency across ALL policy/cap points)")
    print(f"{'Policy':<13}{'Cap':>6}{'Energy':>10}{'MeanLat':>9}"
          f"{'p95Lat':>8}{'SLO%':>7}{'Awake':>7}{'Succ%':>7}")
    for k in keys:
        r = res[k]
        cap = "none" if k[1] is None else f"{k[1]:.2f}"
        print(f"{k[0]:<13}{cap:>6}{E[k]:>10.1f}{L[k]:>9.2f}"
              f"{r['p95_latency_factor'].mean():>8.2f}"
              f"{r['slo_violation_rate'].mean():>7.1f}"
              f"{r['mean_awake_nodes'].mean():>7.2f}"
              f"{r['success_rate'].mean():>7.1f}  {'*' if k in front else ''}")

    print("\nPAIRED TESTS AT CAP 0.75 (diff = A - B, Wilcoxon n=10)")
    for a, b in [("ppo_v24_bc", "greedy"), ("ppo_v24_bc", "best_fit"),
                 ("ppo_v24", "ppo_v24_bc"), ("ppo_v24_bc", "ppo_v22")]:
        A, B = res[(a, 0.75)], res[(b, 0.75)]
        for m in ("energy_total", "mean_latency_factor"):
            d = (A[m] - B[m]).mean()
            print(f"  {a:<11} vs {b:<11} {m:<20} diff={d:+8.3f}  "
                  f"p={ptest(A[m], B[m])}")

    os.makedirs("results", exist_ok=True)
    with open("results/cap_steering.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "cap", "seed"] + METRICS)
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for pol in POLICIES:
        xs = [E[(pol, c)] for c in CAPS]
        ys = [L[(pol, c)] for c in CAPS]
        ax.plot(xs, ys, "o-", label=pol, ms=4)
        for c, x, y in zip(CAPS, xs, ys):
            if c in (0.55, 0.75, 0.85):
                ax.annotate(f"{c:.2f}", (x, y), fontsize=7,
                            textcoords="offset points", xytext=(4, 3))
    k = ("least_loaded", None)
    ax.plot(E[k], L[k], "ks", label="least_loaded (no cap)")
    ax.set_xlabel("Modelled energy (proxy)")
    ax.set_ylabel("Mean modelled latency factor")
    ax.set_title("Steering by utilization cap (simulator, n=10)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/cap_steering.png", dpi=150)
    print("\nSaved results/cap_steering.csv and cap_steering.png")


if __name__ == "__main__":
    main()