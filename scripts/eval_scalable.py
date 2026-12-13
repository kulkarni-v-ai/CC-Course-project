"""Evaluate the size-independent node scorer on HELD-OUT workloads
(seeds 1000-1004) at cluster sizes 5, 10, 20 and 50 (50 is never seen in
training), against greedy (same reward), Best-Fit and Least-Loaded, and
the 5-node policy v2.4-BC where it can run (n=5).

All policies except Least-Loaded get the same soft cap 0.75. Energy intent
(0.8, 0.1, 0.1). Per-decision time is measured for every policy.
Load per node is kept constant: 40*N pods, durations scaled by N/5.

Usage:
  PYTHONPATH="$PWD" python -u scripts/eval_scalable.py          # all sizes
  SIZES="5 10" PYTHONPATH="$PWD" python -u scripts/eval_scalable.py
Output: results/scalable_eval.csv and a printed table. SIMULATOR results.
"""
import csv
import os
import sys
import time

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402
from evaluate_v2 import heuristic_policy  # noqa: E402
from greedy_ablation import greedy_factory  # noqa: E402
import scalable_policy as sp  # noqa: E402

th.set_num_threads(1)                      # fair single-thread timing
SIZES = [int(s) for s in os.environ.get("SIZES", "5 10 20 50").split()]
SEEDS = [1000, 1001, 1002, 1003, 1004]
PREF = np.array([0.8, 0.1, 0.1], dtype=np.float32)
CAP = 0.75
OUT = "results/scalable_eval.csv"
METRICS = ["energy_total", "mean_awake_nodes", "mean_latency_factor",
           "p95_latency_factor", "slo_violation_rate", "success_rate"]

scorer = sp.load()
v24 = MaskablePPO.load("rl/models/intentsched_ppo_v24_bc.zip", device="cpu")
v24.policy.set_training_mode(False)


def scorer_fac(n):
    return lambda env, obs: sp.choose(scorer, obs, env.action_masks(), n)


def v24_fac(n):
    def act(env, obs):
        mask = env.action_masks()
        with th.inference_mode():
            o = th.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            d = v24.policy.get_distribution(o, action_masks=mask[None, :])
            return int(th.argmax(d.distribution.logits, dim=1).item())
    return act


POLICIES = {
    "scorer (new)": (scorer_fac, CAP),
    "greedy": (lambda n: greedy_factory(0), CAP),
    "best_fit": (lambda n: heuristic_policy("best_fit",
                                            np.random.default_rng(0)), CAP),
    "least_loaded": (lambda n: heuristic_policy(
        "least_loaded", np.random.default_rng(0)), None),
    "v2.4-BC (5-node)": (v24_fac, CAP),
}


def episode(fac, n, seed, cap):
    pods = 40 * n
    dr = (int(20 * n / 5), int(60 * n / 5))
    wl = generate_workload_v2(seed, num_nodes=n, num_pods=pods,
                              duration_range=dr)
    env = IntentSchedEnvV2(num_nodes=n, num_pods=pods, duration_range=dr,
                           energy_reward="hybrid")
    obs, info = env.reset(options={"workload": wl, "preference": PREF})
    env.set_util_cap(cap, False)
    act = fac(n)
    times, done = [], False
    while not done:
        t0 = time.perf_counter()
        a = act(env, obs)
        times.append((time.perf_counter() - t0) * 1000)
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    m = {k: float(info[k]) for k in METRICS if k in info}
    m["awake_frac"] = m.get("mean_awake_nodes", np.nan) / n
    m["ms_mean"] = float(np.mean(times))
    m["ms_p95"] = float(np.percentile(times, 95))
    return m


def main():
    rows, agg = [], {}
    for n in SIZES:
        for name, (fac, cap) in POLICIES.items():
            if name.startswith("v2.4") and n != 5:
                continue                      # fixed 5-node input
            t0 = time.time()
            res = [episode(fac, n, s, cap) for s in SEEDS]
            agg[(n, name)] = res
            for s, m in zip(SEEDS, res):
                rows.append({"n": n, "policy": name, "seed": s, **m})
            print(f"n={n:3d} {name:<18s} done ({time.time() - t0:.0f}s)",
                  flush=True)

    os.makedirs("results", exist_ok=True)
    keys = list(rows[0])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def ms(n, name, k, d=2):
        v = np.array([m[k] for m in agg[(n, name)]])
        return f"{v.mean():.{d}f}±{v.std():.{d}f}"

    print("\nSCALABILITY (simulator, held-out seeds 1000-1004, cap 0.75 "
          "except Least-Loaded; mean ± std)")
    print(f"{'n':>4} {'Policy':<19}{'Energy':>16}{'Awake frac':>13}"
          f"{'Mean lat':>13}{'SLO %':>11}{'Succ %':>9}{'ms/decision':>14}"
          f"{'p95 ms':>9}")
    for n in SIZES:
        for name in POLICIES:
            if (n, name) not in agg:
                continue
            print(f"{n:>4} {name:<19}{ms(n, name, 'energy_total', 1):>16}"
                  f"{ms(n, name, 'awake_frac'):>13}"
                  f"{ms(n, name, 'mean_latency_factor'):>13}"
                  f"{ms(n, name, 'slo_violation_rate', 1):>11}"
                  f"{np.mean([m['success_rate'] for m in agg[(n, name)]]):>9.1f}"
                  f"{ms(n, name, 'ms_mean', 3):>14}"
                  f"{np.mean([m['ms_p95'] for m in agg[(n, name)]]):>9.3f}")
        print()

    print("SIGN CONSISTENCY (scorer minus other, over 5 seeds; n=5 seeds "
          "cannot reach p<0.05 with Wilcoxon)")
    for n in SIZES:
        for other in ["greedy", "best_fit"]:
            if (n, other) not in agg:
                continue
            a, b = agg[(n, "scorer (new)")], agg[(n, other)]
            for k in ["energy_total", "mean_latency_factor"]:
                d = np.array([x[k] - y[k] for x, y in zip(a, b)])
                print(f"  n={n:3d} vs {other:<9s} {k:<20s} "
                      f"diff={d.mean():+9.3f}  lower in {(d < 0).sum()}/5")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
