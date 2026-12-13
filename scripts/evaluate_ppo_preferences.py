import numpy as np
from sb3_contrib import MaskablePPO
from simulator.envs.intentsched_env import IntentSchedEnv

MODEL_PATH = "rl/models/intentsched_ppo.zip"
SEEDS = [42, 123, 2026, 7, 99]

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

model = MaskablePPO.load(MODEL_PATH)

print("\nPPO PREFERENCE-CONDITIONED EVALUATION")
print("=" * 75)

for name, preference in PREFERENCES.items():
    results = []

    for seed in SEEDS:
        env = IntentSchedEnv(
            max_pods=100,
            preference=preference,
        )

        obs, info = env.reset(seed=seed)

        while True:
            mask = env.action_masks()

            action, _ = model.predict(
                obs,
                action_masks=mask,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = env.step(
                int(action)
            )

            if terminated or truncated:
                break

        results.append([
            info["success_rate"] * 100,
            info["energy_proxy"],
            info["latency_proxy"],
            info["balance_penalty"],
        ])

        env.close()

    avg = np.mean(results, axis=0)

    print(f"\nPreference: {name}")
    print("Weights:", preference)
    print(f"Success Rate: {avg[0]:.2f}%")
    print(f"Energy Proxy: {avg[1]:.4f}")
    print(f"Latency Proxy: {avg[2]:.4f}")
    print(f"Balance Penalty: {avg[3]:.4f}")

print("\n" + "=" * 75)
