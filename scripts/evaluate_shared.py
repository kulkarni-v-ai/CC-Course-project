import numpy as np
from simulator.workload import generate_workload

SEEDS = [42, 123, 2026, 7, 99]
NUM_NODES = 3
CAPACITY = 1.0


def run_scheduler(seed, algorithm):
    initial_cpu, initial_mem, pods = generate_workload(seed)

    cpu = initial_cpu.copy()
    mem = initial_mem.copy()

    scheduled = 0

    rng = np.random.default_rng(seed + 1000)

    for pod_cpu, pod_mem in pods:
        feasible = [
            node for node in range(NUM_NODES)
            if cpu[node] + pod_cpu <= CAPACITY
            and mem[node] + pod_mem <= CAPACITY
        ]

        if not feasible:
            continue

        if algorithm == "first_fit":
            node = feasible[0]

        elif algorithm == "least_loaded":
            node = min(
                feasible,
                key=lambda n: 0.7 * cpu[n] + 0.3 * mem[n]
            )

        elif algorithm == "random":
            node = rng.choice(feasible)

        elif algorithm == "best_fit":
            node = min(
                feasible,
                key=lambda n: (
                    CAPACITY - cpu[n] - pod_cpu
                    + CAPACITY - mem[n] - pod_mem
                )
            )

        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        cpu[node] += pod_cpu
        mem[node] += pod_mem
        scheduled += 1

    energy = np.mean(0.7 * cpu + 0.3 * mem)
    latency = np.max(np.maximum(cpu, mem))
    balance = np.std(0.7 * cpu + 0.3 * mem)

    return scheduled, energy, latency, balance


algorithms = [
    "first_fit",
    "least_loaded",
    "random",
    "best_fit",
]

print("\nFAIR BASELINE COMPARISON — SHARED WORKLOADS")
print("=" * 65)

for algorithm in algorithms:
    results = [
        run_scheduler(seed, algorithm)
        for seed in SEEDS
    ]

    success = np.mean([r[0] for r in results])
    energy = np.mean([r[1] for r in results])
    latency = np.mean([r[2] for r in results])
    balance = np.mean([r[3] for r in results])

    print(f"\n{algorithm.upper()}")
    print(f"Success Rate: {success:.2f}%")
    print(f"Energy Proxy: {energy:.4f}")
    print(f"Latency Proxy: {latency:.4f}")
    print(f"Balance Penalty: {balance:.4f}")

print("\n" + "=" * 65)
