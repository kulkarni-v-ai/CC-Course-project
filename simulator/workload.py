import numpy as np


def generate_workload(seed, num_nodes=3, num_pods=100):
    """
    Generate a reproducible workload shared by all schedulers.

    Returns:
        initial_cpu: Background CPU usage per node
        initial_mem: Background memory usage per node
        pods: List of (cpu_request, mem_request)
    """
    rng = np.random.default_rng(seed)

    initial_cpu = rng.uniform(
        0.05, 0.15, num_nodes
    ).astype(np.float32)

    initial_mem = rng.uniform(
        0.05, 0.15, num_nodes
    ).astype(np.float32)

    pods = []

    for _ in range(num_pods):
        profile = rng.choice(
            ["small", "medium", "large"],
            p=[0.60, 0.30, 0.10],
        )

        ranges = {
            "small": (0.015, 0.04),
            "medium": (0.03, 0.07),
            "large": (0.05, 0.12),
        }

        low, high = ranges[profile]

        cpu_request = float(rng.uniform(low, high))
        mem_request = float(rng.uniform(low, high))

        pods.append((cpu_request, mem_request))

    return initial_cpu, initial_mem, pods
