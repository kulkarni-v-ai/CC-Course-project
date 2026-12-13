"""
Evaluate all schedulers on identical shared workloads in simulator v2.
Energy is a MODELLED proxy; latency is an M/M/1 slowdown proxy.
"""
import csv
import os
import sys

import numpy as np
from sb3_contrib import MaskablePPO

from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2
from simulator.workload_v2 import generate_workload_v2

SEEDS = list(range(1000, 1010))          # evaluation seeds
MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else \
    "rl/models/intentsched_ppo_v2.zip"
OUT_CSV = "results/v2_eval_" + os.path.basename(
    MODEL_PATH).replace(".zip", "") + ".csv"

PPO_PREFS = {                             # [energy, latency, balance]
    "ppo_energy_max":  [0.8, 0.1, 0.1],
    "ppo_energy":      [0.7, 0.2, 0.1],
    "ppo_balanced":    [0.33, 0.33, 0.34],
    "ppo_latency":     [0.1, 0.7, 0.2],
    "ppo_latency_max": [0.1, 0.8, 0.1],
}
BASELINES = ["first_fit", "least_loaded", "best_fit", "random",
             "weighted_score"]
METRICS = [
    ("success_rate", "Success %", ".1f"),
    ("energy_total", "Energy", ".1f"),
    ("mean_awake_nodes", "Awake", ".2f"),
    ("mean_latency_factor", "Lat", ".2f"),
    ("p95_latency_factor", "Lat p95", ".2f"),
    ("slo_violation_rate", "SLO viol %", ".1f"),
    ("mean_balance", "Balance", ".3f"),
]


def heuristic_policy(name, rng):
    def act(env, obs):
        cand = np.where(env.action_masks())[0]
        if len(cand) == 1:
            return int(cand[0])   # includes rejection sentinel case
        pod_cpu, pod_mem, _ = env._current_pod()
        load = 0.7 * env.cpu_usage + 0.3 * env.mem_usage
        if name == "first_fit":
            return int(cand[0])
        if name == "least_loaded":
            return int(cand[np.argmin(load[cand])])
        if name == "best_fit":
            slack = ((1 - env.cpu_usage[cand] - pod_cpu)
                     + (1 - env.mem_usage[cand] - pod_mem))
            return int(cand[np.argmin(slack)])
        if name == "random":
            return int(rng.choice(cand))
        if name == "weighted_score":
            # Reference-project style: w_cpu(1-CPU)+w_mem(1-Mem)
            # + w_pods(1-PodDensity); recency term omitted.
            density = env.running_count[cand] / max(
                env.running_count.max(), 1)
            score = (0.4 * (1 - env.cpu_usage[cand])
                     + 0.4 * (1 - env.mem_usage[cand])
                     + 0.2 * (1 - density))
            return int(cand[np.argmax(score)])
        raise ValueError(name)
    return act


def run_episode(env, workload, pref, policy):
    obs, info = env.reset(options={"workload": workload,
                                   "preference": pref})
    done = False
    while not done:
        obs, _, done, _, info = env.step(policy(env, obs))
    return info


def main():
    env = IntentSchedEnvV2()
    model = MaskablePPO.load(MODEL_PATH, device="cpu")
    if model.observation_space.shape != env.observation_space.shape:
        raise SystemExit(f"Obs mismatch: model "
                         f"{model.observation_space.shape} vs env "
                         f"{env.observation_space.shape}")

    def ppo_policy(env, obs):
        a, _ = model.predict(obs, action_masks=env.action_masks(),
                             deterministic=True)
        return int(a)

    rows = []
    schedulers = [(b, [1/3, 1/3, 1/3]) for b in BASELINES] + \
        list(PPO_PREFS.items())

    for name, pref in schedulers:
        for seed in SEEDS:
            wl = generate_workload_v2(seed)
            if name.startswith("ppo"):
                policy = ppo_policy
            else:
                policy = heuristic_policy(
                    name, np.random.default_rng(seed + 1000))
            info = run_episode(env, wl, pref, policy)
            row = {"scheduler": name, "seed": seed,
                   "pref_energy": pref[0], "pref_latency": pref[1],
                   "pref_balance": pref[2]}
            row.update({k: info[k] for k, _, _ in METRICS})
            rows.append(row)

    os.makedirs("results", exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSIMULATOR v2 — SHARED WORKLOADS, "
          f"{len(SEEDS)} seeds (mean ± std)")
    print("Energy = modelled proxy; Lat = M/M/1 slowdown proxy\n")
    header = f"{'Scheduler':<17}" + "".join(
        f"{label:>18}" for _, label, _ in METRICS)
    print(header)
    print("-" * len(header))
    for name, _ in schedulers:
        sub = [r for r in rows if r["scheduler"] == name]
        line = f"{name:<17}"
        for key, _, fmt in METRICS:
            vals = np.array([r[key] for r in sub], dtype=float)
            line += f"{vals.mean():>10{fmt}} ±{vals.std(ddof=1):<6{fmt}}"
        print(line)
    print(f"\nPer-seed results saved to {OUT_CSV}")


if __name__ == "__main__":
    main()