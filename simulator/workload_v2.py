"""Shared workload generation for simulator v2 (pods have durations)."""
import numpy as np

PROFILES = {
    "small": (0.015, 0.04),
    "medium": (0.03, 0.07),
    "large": (0.05, 0.12),
}
PROFILE_NAMES = list(PROFILES)
PROFILE_PROBS = (0.60, 0.30, 0.10)


def sample_background(rng, num_nodes):
    """System-daemon background load per node (small)."""
    cpu = rng.uniform(0.02, 0.05, num_nodes).astype(np.float64)
    mem = rng.uniform(0.02, 0.05, num_nodes).astype(np.float64)
    return cpu, mem


def sample_pods(rng, num_pods, duration_range=(20, 60)):
    """List of (cpu_request, mem_request, duration_in_arrival_steps)."""
    pods = []
    lo_d, hi_d = duration_range
    for _ in range(num_pods):
        profile = PROFILE_NAMES[rng.choice(3, p=PROFILE_PROBS)]
        lo, hi = PROFILES[profile]
        pods.append((
            float(rng.uniform(lo, hi)),
            float(rng.uniform(lo, hi)),
            int(rng.integers(lo_d, hi_d + 1)),
        ))
    return pods


def generate_workload_v2(seed, num_nodes=5, num_pods=200,
                         duration_range=(20, 60)):
    """Reproducible workload shared by ALL schedulers for a given seed."""
    rng = np.random.default_rng(seed)
    cpu, mem = sample_background(rng, num_nodes)
    pods = sample_pods(rng, num_pods, duration_range)
    return cpu, mem, pods
