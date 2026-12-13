import numpy as np
from simulator.envs.intentsched_env import IntentSchedEnv

PREFERENCES = {
    "energy_priority": {
        "energy": 0.7,
        "latency": 0.2,
        "balance": 0.1,
    },
    "latency_priority": {
        "energy": 0.1,
        "latency": 0.7,
        "balance": 0.2,
    },
    "balanced": {
        "energy": 0.33,
        "latency": 0.33,
        "balance": 0.34,
    },
}

SEEDS = [42, 123, 2026, 7, 99]


def run_policy(preference, seed):
    env = IntentSchedEnv(
        max_pods=100,
        preference=preference,
    )

    obs, info = env.reset(seed=seed)

    while True:
        mask = env.action_masks()
        feasible = np.flatnonzero(mask)

        loads = env.cpu_usage + env.mem_usage
        action = int(feasible[np.argmin(loads[feasible])])

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    env.close()
    return info


print("\nPREFERENCE-CONDITIONED LEAST-LOADED EVALUATION")
print("=" * 80)

for name, preference in PREFERENCES.items():
    results = []

    for seed in SEEDS:
        info = run_policy(preference, seed)

        results.append([
            info["success_rate"] * 100,
            info["energy_proxy"],
            info["latency_proxy"],
            info["balance_penalty"],
        ])

    avg = np.mean(results, axis=0)

    print(f"\nPreference: {name}")
    print(f"Weights: {preference}")
    print(f"Success Rate: {avg[0]:.2f}%")
    print(f"Energy Proxy: {avg[1]:.4f}")
    print(f"Latency Proxy: {avg[2]:.4f}")
    print(f"Balance Penalty: {avg[3]:.4f}")

print("=" * 80)
