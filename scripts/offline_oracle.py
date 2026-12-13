import numpy as np
from simulator.envs.intentsched_env import IntentSchedEnv

SEEDS = [42, 123, 2026, 7, 99]
NUM_NODES = 3
CAPACITY = 1.0


def collect_workload(seed):
    env = IntentSchedEnv(max_pods=100)
    env.reset(seed=seed)

    pods = []

    for _ in range(100):
        pods.append((float(env.pod_cpu), float(env.pod_mem)))
        env._generate_pod()

    background_cpu = env.cpu_usage.copy()
    background_mem = env.mem_usage.copy()

    env.close()

    return pods, background_cpu, background_mem


def offline_oracle(pods, background_cpu, background_mem):
    cpu = background_cpu.copy()
    mem = background_mem.copy()

    # Largest pods first: offline packing heuristic
    pods = sorted(pods, key=lambda p: p[0] + p[1], reverse=True)

    scheduled = 0

    for pod_cpu, pod_mem in pods:
        candidates = []

        for node in range(NUM_NODES):
            if (
                cpu[node] + pod_cpu <= CAPACITY
                and mem[node] + pod_mem <= CAPACITY
            ):
                remaining = (
                    CAPACITY - cpu[node] - pod_cpu
                    + CAPACITY - mem[node] - pod_mem
                )
                candidates.append((remaining, node))

        if candidates:
            _, node = min(candidates)
            cpu[node] += pod_cpu
            mem[node] += pod_mem
            scheduled += 1

    return scheduled


for seed in SEEDS:
    pods, bg_cpu, bg_mem = collect_workload(seed)

    oracle_scheduled = offline_oracle(
        pods, bg_cpu, bg_mem
    )

    print(
        f"Seed {seed}: "
        f"Oracle scheduled {oracle_scheduled}/100 "
        f"({oracle_scheduled}%)"
    )
