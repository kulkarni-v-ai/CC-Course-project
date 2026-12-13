"""
Evaluate the trained MaskablePPO scheduler on the SAME shared workloads
used by scripts/evaluate_shared.py (same seeds, pods, initial usage,
feasibility rule, rejection handling and final-state metrics).

Metrics are simulator proxies, NOT measured energy or application latency.
"""
import numpy as np
from sb3_contrib import MaskablePPO

from simulator.workload import generate_workload

SEEDS = [42, 123, 2026, 7, 99]
NUM_NODES = 3
NUM_PODS = 100
MAX_PODS = 100          # must match training env (pod_count normalization)
CAPACITY = 1.0
EPS = 1e-6              # same tolerance as env._feasibility_mask
MODEL_PATH = "rl/models/intentsched_ppo.zip"

PREFERENCES = {
    "energy_priority":  {"energy": 0.7,  "latency": 0.2,  "balance": 0.1},
    "latency_priority": {"energy": 0.1,  "latency": 0.7,  "balance": 0.2},
    "balanced":         {"energy": 0.33, "latency": 0.33, "balance": 0.34},
}


def normalize(pref):
    v = np.array([pref["energy"], pref["latency"], pref["balance"]],
                 dtype=np.float32)
    return v / v.sum()


def build_obs(cpu, mem, pod_count, pod_cpu, pod_mem, pref_vec):
    """Exactly mirrors IntentSchedEnv._get_obs()."""
    feats = []
    for i in range(NUM_NODES):
        feats.extend([cpu[i], mem[i], min(pod_count[i] / MAX_PODS, 1.0)])
    feats.extend([pod_cpu, pod_mem, *pref_vec])
    return np.asarray(feats, dtype=np.float32)


def feasibility(cpu, mem, pod_cpu, pod_mem):
    cpu_ok = cpu + pod_cpu <= CAPACITY + EPS
    mem_ok = mem + pod_mem <= CAPACITY + EPS
    return cpu_ok & mem_ok


def final_metrics(cpu, mem):
    """Identical to evaluate_shared.py."""
    combined = 0.7 * cpu + 0.3 * mem
    energy = float(np.mean(combined))
    latency = float(np.max(np.maximum(cpu, mem)))
    balance = float(np.std(combined))
    return energy, latency, balance


def run_ppo(model, seed, pref_vec, all_pref_vecs):
    initial_cpu, initial_mem, pods = generate_workload(
        seed, num_nodes=NUM_NODES, num_pods=NUM_PODS
    )
    cpu = initial_cpu.astype(np.float32).copy()
    mem = initial_mem.astype(np.float32).copy()
    pod_count = np.zeros(NUM_NODES, dtype=np.float32)

    scheduled = 0
    decisions = 0
    pref_disagreements = 0
    masked_violations = 0

    for pod_cpu, pod_mem in pods:
        mask = feasibility(cpu, mem, pod_cpu, pod_mem)

        if not mask.any():
            continue  # rejected; same handling as baselines

        obs = build_obs(cpu, mem, pod_count, pod_cpu, pod_mem, pref_vec)
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        action = int(action)

        # Safety check: masking must never allow an infeasible node.
        if not mask[action]:
            masked_violations += 1
            continue

        # Preference sensitivity: same state, different preferences.
        actions_all = set()
        for pv in all_pref_vecs:
            o = build_obs(cpu, mem, pod_count, pod_cpu, pod_mem, pv)
            a, _ = model.predict(o, action_masks=mask, deterministic=True)
            actions_all.add(int(a))
        decisions += 1
        if len(actions_all) > 1:
            pref_disagreements += 1

        cpu[action] += pod_cpu
        mem[action] += pod_mem
        pod_count[action] += 1
        scheduled += 1

    energy, latency, balance = final_metrics(cpu, mem)
    return {
        "success": 100.0 * scheduled / len(pods),
        "energy": energy,
        "latency": latency,
        "balance": balance,
        "active_nodes": int(np.sum(pod_count > 0)),
        "pref_sensitivity": 100.0 * pref_disagreements / max(decisions, 1),
        "mask_violations": masked_violations,
    }


def main():
    model = MaskablePPO.load(MODEL_PATH, device="cpu")

    expected = (NUM_NODES * 3 + 5,)
    if model.observation_space.shape != expected:
        raise SystemExit(
            f"Observation mismatch: model expects "
            f"{model.observation_space.shape}, evaluator builds {expected}"
        )
    if model.action_space.n != NUM_NODES:
        raise SystemExit(
            f"Action mismatch: model has {model.action_space.n} actions, "
            f"evaluator uses {NUM_NODES} nodes"
        )
    print("Model spaces OK:", model.observation_space.shape,
          "actions =", model.action_space.n)

    all_vecs = [normalize(p) for p in PREFERENCES.values()]

    print("\nPPO ON SHARED WORKLOADS (proxies, not measured energy/latency)")
    print("=" * 72)

    for name, pref in PREFERENCES.items():
        pv = normalize(pref)
        runs = [run_ppo(model, s, pv, all_vecs) for s in SEEDS]

        def mean_std(key):
            vals = np.array([r[key] for r in runs], dtype=float)
            return vals.mean(), vals.std(ddof=1)

        print(f"\nPPO [{name}]  pref={np.round(pv, 3).tolist()}")
        for key, label, fmt in [
            ("success", "Success Rate (%)", ".2f"),
            ("energy", "Energy Proxy", ".4f"),
            ("latency", "Latency Proxy", ".4f"),
            ("balance", "Balance Penalty", ".4f"),
            ("active_nodes", "Active Nodes", ".2f"),
            ("pref_sensitivity", "Pref. Sensitivity (%)", ".2f"),
        ]:
            m, s = mean_std(key)
            print(f"  {label:<24} {m:{fmt}} ± {s:{fmt}}")
        print(f"  {'Mask violations':<24} "
              f"{sum(r['mask_violations'] for r in runs)}")
        print("  Per-seed success:",
              [round(r['success'], 1) for r in runs])

    print("\n" + "=" * 72)
    print("Pref. Sensitivity = % of decisions where the 3 preferences, given")
    print("the identical state, would choose different nodes.")


if __name__ == "__main__":
    main()
