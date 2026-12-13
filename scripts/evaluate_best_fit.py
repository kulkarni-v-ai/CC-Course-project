import numpy as np
from simulator.envs.intentsched_env import IntentSchedEnv

SEEDS = [42, 123, 2026, 7, 99]


def run_best_fit(seed):
    env = IntentSchedEnv(max_pods=100)
    obs, info = env.reset(seed=seed)

    while True:
        mask = env.action_masks()
        feasible = np.flatnonzero(mask)

        # If no node can fit the pod, action 0 is the rejection sentinel.
        if not env._feasibility_mask().any():
            action = 0
        else:
            # Remaining CPU and memory after placement
            cpu_remaining = 1.0 - env.cpu_usage[feasible] - env.pod_cpu
            mem_remaining = 1.0 - env.mem_usage[feasible] - env.pod_mem

            # Best Fit: choose the feasible node with least remaining
            # combined resource capacity, while considering both dimensions.
            residual = cpu_remaining + mem_remaining
            action = int(feasible[np.argmin(residual)])

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    env.close()
    return info


results = []

for seed in SEEDS:
    info = run_best_fit(seed)

    results.append([
        info["success_rate"] * 100,
        info["energy_proxy"],
        info["latency_proxy"],
        info["balance_penalty"],
    ])

avg = np.mean(results, axis=0)

print("\nBEST FIT BASELINE — 5 SEEDS")
print("=" * 65)
print(f"Success Rate: {avg[0]:.2f}%")
print(f"Energy Proxy: {avg[1]:.4f}")
print(f"Latency Proxy: {avg[2]:.4f}")
print(f"Balance Penalty: {avg[3]:.4f}")
print("=" * 65)
