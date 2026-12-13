import numpy as np
from sb3_contrib import MaskablePPO
from simulator.envs.intentsched_env import IntentSchedEnv

MODEL_PATH = "rl/models/intentsched_ppo.zip"
SEEDS = [42, 123, 2026, 7, 99]


def run_policy(policy_name, seed):
    env = IntentSchedEnv(max_pods=100)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    model = None
    if policy_name == "ppo":
        model = MaskablePPO.load(MODEL_PATH)

    while True:
        mask = env.action_masks()

        if policy_name == "first":
            action = int(np.flatnonzero(mask)[0])

        elif policy_name == "least_loaded":
            loads = env.cpu_usage + env.mem_usage
            feasible = np.flatnonzero(mask)
            action = int(feasible[np.argmin(loads[feasible])])

        elif policy_name == "random":
            action = int(rng.choice(np.flatnonzero(mask)))

        elif policy_name == "ppo":
            action, _ = model.predict(
                obs,
                action_masks=mask,
                deterministic=True,
            )
            action = int(action)

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    env.close()
    return info


policies = ["first", "least_loaded", "random", "ppo"]
results = {}

for policy in policies:
    results[policy] = []

    for seed in SEEDS:
        info = run_policy(policy, seed)

        results[policy].append([
            info["success_rate"] * 100,
            info["energy_proxy"],
            info["latency_proxy"],
            info["balance_penalty"],
        ])

print("\n" + "=" * 85)
print("INTENTSCHED POLICY EVALUATION — 5 SEEDS")
print("=" * 85)

print(
    f"{'Policy':<15}"
    f"{'Success %':>12}"
    f"{'Energy Proxy':>16}"
    f"{'Latency Proxy':>16}"
    f"{'Balance':>14}"
)

for policy in policies:
    avg = np.mean(results[policy], axis=0)

    print(
        f"{policy:<15}"
        f"{avg[0]:>12.2f}"
        f"{avg[1]:>16.4f}"
        f"{avg[2]:>16.4f}"
        f"{avg[3]:>14.4f}"
    )

print("=" * 85)
