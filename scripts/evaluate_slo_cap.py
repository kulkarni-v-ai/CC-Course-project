"""Optimization A: SLO-derived utilization cap (rho_max = 1 - 1/4 = 0.75)
composed with each policy through the action mask (survey eq. 11).
Fair comparison: the SAME cap is given to the heuristics.
Held-out seeds 1000-1009 (same as evaluate_v2). SIMULATOR results only.
"""
import csv
import os
import sys

import numpy as np
from sb3_contrib import MaskablePPO
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402
from evaluate_v2 import heuristic_policy  # noqa: E402

SEEDS = list(range(1000, 1010))
CAP = 0.75                       # 1 - 1/SLO_FACTOR, SLO_FACTOR = 4
MODEL = os.environ.get("MODEL", "rl/models/intentsched_ppo_v22.zip")
P_ENERGY = [0.8, 0.1, 0.1]
P_BAL = [1 / 3, 1 / 3, 1 / 3]
OUT = "results/slo_cap_eval.csv"

model = MaskablePPO.load(MODEL, device="cpu")


def ppo_factory(_seed):
    def act(env, obs):
        a, _ = model.predict(obs, action_masks=env.action_masks(),
                             deterministic=True)
        return int(a)
    return act


def heur(name):
    return lambda seed: heuristic_policy(name, np.random.default_rng(seed))


# name -> (policy factory, preference, cap, hard)
CONFIGS = {
    "least_loaded":        (heur("least_loaded"), P_BAL, None, False),
    "best_fit":            (heur("best_fit"), P_BAL, None, False),
    "best_fit_cap_soft":   (heur("best_fit"), P_BAL, CAP, False),
    "best_fit_cap_hard":   (heur("best_fit"), P_BAL, CAP, True),
    "ppo_energy":          (ppo_factory, P_ENERGY, None, False),
    "ppo_energy_cap_soft": (ppo_factory, P_ENERGY, CAP, False),
    "ppo_energy_cap_hard": (ppo_factory, P_ENERGY, CAP, True),
}

PAIRS = [
    ("ppo_energy_cap_soft", "best_fit_cap_soft"),
    ("ppo_energy_cap_hard", "best_fit_cap_hard"),
    ("ppo_energy_cap_soft", "least_loaded"),
    ("ppo_energy_cap_soft", "ppo_energy"),
]
TEST_METRICS = ["energy_total", "mean_awake_nodes",
                "slo_violation_rate", "success_rate"]


def run(policy, workload, pref, cap, hard):
    env = IntentSchedEnvV2(energy_reward="hybrid")
    obs, info = env.reset(options={
        "workload": workload,
        "preference": np.array(pref, dtype=np.float32)})
    env.set_util_cap(cap, hard)          # after reset so it cannot be wiped
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy(env, obs))
        done = term or trunc
    return {k: float(v) for k, v in info.items()
            if isinstance(v, (int, float, np.integer, np.floating))}


def main():
    results = {name: [] for name in CONFIGS}
    rows = []
    for seed in SEEDS:
        wl = generate_workload_v2(seed)
        for name, (factory, pref, cap, hard) in CONFIGS.items():
            m = run(factory(seed), wl, pref, cap, hard)
            results[name].append(m)
            rows.append({"config": name, "seed": seed, **m})
        print(f"seed {seed} done")

    os.makedirs("results", exist_ok=True)
    keys = sorted({k for r in rows for k in r} - {"config", "seed"})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed"] + keys)
        w.writeheader()
        w.writerows(rows)

    show = [k for k in ["success_rate", "energy_total", "mean_awake_nodes",
                        "slo_violation_rate", "cap_relaxations"] if k in keys]
    show += [k for k in keys if "latency" in k and k not in show]

    print(f"\nSLO-CAP EVALUATION (simulator, cap={CAP}, "
          f"n={len(SEEDS)} seeds, mean ± std)")
    print(f"{'Config':<22}" + "".join(f"{k[:18]:>20}" for k in show))
    for name in CONFIGS:
        line = f"{name:<22}"
        for k in show:
            v = np.array([m.get(k, np.nan) for m in results[name]])
            line += f"{np.nanmean(v):>12.3f} ±{np.nanstd(v):<6.3f}"
        print(line)

    print("\nPAIRED TESTS (Wilcoxon, n=10; min possible p = 0.002)")
    for a, b in PAIRS:
        print(f"\n{a}  vs  {b}")
        for k in TEST_METRICS:
            if k not in keys:
                continue
            x = np.array([m[k] for m in results[a]])
            y = np.array([m[k] for m in results[b]])
            d = x - y
            try:
                p = wilcoxon(x, y).pvalue
                ps = f"p={p:.4f}"
            except ValueError:
                ps = "p=n/a (all differences zero)"
            print(f"  {k:<20} diff={d.mean():+.4f}  "
                  f"(min {d.min():+.4f}, max {d.max():+.4f})  {ps}")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()