import numpy as np
from simulator.envs.intentsched_env import IntentSchedEnv

SEEDS = [42, 123, 2026, 7, 99]

for seed in SEEDS:
    env = IntentSchedEnv(max_pods=100)
    obs, info = env.reset(seed=seed)

    total_cpu_demand = 0.0
    total_mem_demand = 0.0
    rejected_cpu = 0
    rejected_mem = 0
    rejected_both = 0

    while True:
        feasible = env._feasibility_mask()

        if feasible.any():
            action = int(np.flatnonzero(feasible)[0])
        else:
            cpu_blocked = np.all(
                env.cpu_usage + env.pod_cpu > env.cpu_capacity
            )
            mem_blocked = np.all(
                env.mem_usage + env.pod_mem > env.mem_capacity
            )

            if cpu_blocked and mem_blocked:
                rejected_both += 1
            elif cpu_blocked:
                rejected_cpu += 1
            elif mem_blocked:
                rejected_mem += 1

            action = 0

        total_cpu_demand += env.pod_cpu
        total_mem_demand += env.pod_mem

        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    print(f"\nSeed: {seed}")
    print(f"Scheduled: {info['pods_scheduled']}")
    print(f"Unscheduled: {info['pods_unscheduled']}")
    print(f"CPU demand: {total_cpu_demand:.3f}")
    print(f"Memory demand: {total_mem_demand:.3f}")
    print(f"Final CPU usage: {env.cpu_usage.sum():.3f} / 3.0")
    print(f"Final Memory usage: {env.mem_usage.sum():.3f} / 3.0")
    print(f"CPU blocked: {rejected_cpu}")
    print(f"Memory blocked: {rejected_mem}")
    print(f"Both blocked: {rejected_both}")

    env.close()
