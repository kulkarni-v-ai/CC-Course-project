"""
IntentSched Kubernetes scheduler (research prototype, out-of-cluster, Python).

Fast loop: for each pending pod with spec.schedulerName=intentsched
  live mask (Ready, taints, nodeSelector, virtual-capacity fit)
  -> utilization cap from validated intent (hard/soft, eq. 11)
  -> preference-conditioned MaskablePPO (or a baseline) picks a node
  -> Binding via the Kubernetes API.
Pods with no allowed node stay Pending (deferred).

Limitations: kind nodes share one laptop, so each worker is given a
VIRTUAL capacity; utilization is request-based; energy and latency in the
log are MODELLED proxies. Decision latency (ms) is measured.
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
from kubernetes import client, config
from kubernetes.client.rest import ApiException

SCHEDULER_NAME = "intentsched"
NUM_MODEL_NODES = 5
VIRTUAL_CPU_M = 2000.0
VIRTUAL_MEM_MI = 4096.0
BACKGROUND = 0.03
P_IDLE, P_MAX = 0.6, 1.0
RHO_CAP = 0.95
EPS = 1e-6
PREF_FILE = "intent-engine/state/current_preference.json"


# ---------------- parsing helpers ----------------
def parse_cpu_m(q):
    q = str(q)
    return float(q[:-1]) if q.endswith("m") else float(q) * 1000.0


def parse_mem_mi(q):
    q = str(q)
    units = {"Ki": 1 / 1024, "Mi": 1.0, "Gi": 1024.0, "Ti": 1048576.0,
             "k": 1000 / 1048576, "K": 1000 / 1048576,
             "M": 1e6 / 1048576, "G": 1e9 / 1048576}
    for u in sorted(units, key=len, reverse=True):
        if q.endswith(u):
            return float(q[:-len(u)]) * units[u]
    return float(q) / 1048576.0


def pod_requests(pod):
    cpu = mem = 0.0
    for c in pod.spec.containers:
        req = (c.resources.requests or {}) if c.resources else {}
        cpu += parse_cpu_m(req.get("cpu", "0"))
        mem += parse_mem_mi(req.get("memory", "0"))
    return cpu / VIRTUAL_CPU_M, mem / VIRTUAL_MEM_MI


def tolerates(pod, taint):
    for t in pod.spec.tolerations or []:
        effect_ok = t.effect in (None, "", taint.effect)
        if t.operator == "Exists" and (t.key in (None, "")
                                       or t.key == taint.key) and effect_ok:
            return True
        if (t.operator in (None, "Equal") and t.key == taint.key
                and (t.value or "") == (taint.value or "") and effect_ok):
            return True
    return False


def node_predicates_ok(pod, node):
    """Live Kubernetes predicates except resource fit."""
    if node.spec.unschedulable:
        return False
    if not any(c.type == "Ready" and c.status == "True"
               for c in node.status.conditions or []):
        return False
    for t in node.spec.taints or []:
        if t.effect in ("NoSchedule", "NoExecute") and not tolerates(pod, t):
            return False
    labels = node.metadata.labels or {}
    return all(labels.get(k) == v
               for k, v in (pod.spec.node_selector or {}).items())


# ---------------- preference (slow loop output) ----------------
def load_preference():
    try:
        with open(PREF_FILE) as f:
            cfg = json.load(f)
        w = np.array([cfg["weights"]["energy"], cfg["weights"]["latency"],
                      cfg["weights"]["balance"]], dtype=np.float64)
        return {"version": cfg["version"], "mode": cfg["mode"],
                "w": w / w.sum(), "cap": cfg.get("max_node_utilization"),
                "hard": cfg.get("rule_strength") == "hard"}
    except (OSError, KeyError, ValueError):
        return {"version": 0, "mode": "default",
                "w": np.full(3, 1 / 3), "cap": None, "hard": False}


# ---------------- scheduler ----------------
class IntentScheduler:
    def __init__(self, ns, policy, model_path, log_path):
        config.load_kube_config()
        self.v1 = client.CoreV1Api()
        self.ns, self.policy, self.log_path = ns, policy, log_path
        self.model = None
        if policy == "ppo":
            from sb3_contrib import MaskablePPO
            self.model = MaskablePPO.load(model_path, device="cpu")
        self.deferred = set()
        self.last_version = None
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self.new_log = not os.path.exists(log_path)

    def workers(self):
        nodes = self.v1.list_node(
            label_selector="!node-role.kubernetes.io/control-plane").items
        nodes.sort(key=lambda n: n.metadata.name)
        if len(nodes) > NUM_MODEL_NODES:
            print(f"WARNING: {len(nodes)} workers; using first "
                  f"{NUM_MODEL_NODES} (model trained on 5)")
        return nodes[:NUM_MODEL_NODES]

    def cluster_state(self, workers):
        idx = {n.metadata.name: i for i, n in enumerate(workers)}
        k = len(workers)
        cpu = np.full(k, BACKGROUND)
        mem = np.full(k, BACKGROUND)
        count = np.zeros(k, dtype=int)
        for p in self.v1.list_namespaced_pod(self.ns).items:
            if (p.spec.node_name in idx
                    and p.status.phase not in ("Succeeded", "Failed")):
                c, m = pod_requests(p)
                i = idx[p.spec.node_name]
                cpu[i] += c
                mem[i] += m
                count[i] += 1
        return cpu, mem, count

    def choose(self, pod, workers, cpu, mem, count, pref):
        pc, pm = pod_requests(pod)
        dur = float((pod.metadata.annotations or {}).get(
            "intentsched/duration", 40))
        k = len(workers)
        live = np.array([node_predicates_ok(pod, n) for n in workers]) & \
            (cpu + pc <= 1.0 + EPS) & (mem + pm <= 1.0 + EPS)

        relaxed = False
        allowed = live
        if pref["cap"] is not None:
            under = np.maximum(cpu + pc, mem + pm) <= pref["cap"] + EPS
            capped = live & under
            if capped.any() or pref["hard"]:
                allowed = capped
            else:
                relaxed = True
        if not allowed.any():
            return None, pc, pm, relaxed

        if self.policy == "least_loaded":
            cand = np.where(allowed)[0]
            load = 0.7 * cpu + 0.3 * mem
            return int(cand[np.argmin(load[cand])]), pc, pm, relaxed
        if self.policy == "best_fit":
            cand = np.where(allowed)[0]
            slack = (1 - cpu[cand] - pc) + (1 - mem[cand] - pm)
            return int(cand[np.argmin(slack)]), pc, pm, relaxed

        # PPO: same 21-feature layout as IntentSchedEnvV2._get_obs()
        feats = []
        for i in range(NUM_MODEL_NODES):
            if i < k:
                feats += [cpu[i], mem[i], float(count[i] > 0)]
            else:                       # padding for missing nodes
                feats += [1.0, 1.0, 0.0]
        feats += [pc, pm, min(dur / 100.0, 1.0)] + pref["w"].tolist()
        obs = np.clip(np.asarray(feats, dtype=np.float32), 0.0, 1.0)
        mask = np.zeros(NUM_MODEL_NODES, dtype=bool)
        mask[:k] = allowed
        a, _ = self.model.predict(obs, action_masks=mask,
                                  deterministic=True)
        return int(a), pc, pm, relaxed

    def bind(self, pod, node_name, pref):
        body = client.V1Binding(
            metadata=client.V1ObjectMeta(name=pod.metadata.name),
            target=client.V1ObjectReference(api_version="v1", kind="Node",
                                            name=node_name))
        self.v1.create_namespaced_binding(self.ns, body,
                                          _preload_content=False)
        self.v1.patch_namespaced_pod(pod.metadata.name, self.ns, {
            "metadata": {"annotations": {
                "intentsched/policy": self.policy,
                "intentsched/pref-version": str(pref["version"]),
                "intentsched/pref-mode": pref["mode"]}}})

    def log(self, row):
        with open(self.log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if self.new_log:
                w.writeheader()
                self.new_log = False
            w.writerow(row)

    def schedule_one(self, pod):
        t0 = time.perf_counter()
        pref = load_preference()
        if pref["version"] != self.last_version:
            print(f"\n>>> PREFERENCE v{pref['version']} ({pref['mode']}) "
                  f"w={np.round(pref['w'], 3).tolist()} cap={pref['cap']} "
                  f"{'hard' if pref['hard'] else 'soft'}\n")
            self.last_version = pref["version"]
        workers = self.workers()
        cpu, mem, count = self.cluster_state(workers)
        action, pc, pm, relaxed = self.choose(pod, workers, cpu, mem,
                                              count, pref)
        decision_ms = (time.perf_counter() - t0) * 1000
        name = pod.metadata.name
        if action is None:
            if name not in self.deferred:
                print(f"DEFERRED {name}: no allowed node")
                self.deferred.add(name)
            return
        node = workers[action].metadata.name
        t1 = time.perf_counter()
        try:
            self.bind(pod, node, pref)
        except ApiException as e:
            print(f"bind failed for {name}: {e.status} {e.reason}")
            return
        bind_ms = (time.perf_counter() - t1) * 1000
        self.deferred.discard(name)

        cpu[action] += pc
        mem[action] += pm
        count[action] += 1
        awake = count > 0
        power = float(np.sum(np.where(
            awake, P_IDLE + (P_MAX - P_IDLE) * cpu, 0.0)))
        rho = min(max(cpu[action], mem[action]), RHO_CAP)
        pending_s = (datetime.now(timezone.utc)
                     - pod.metadata.creation_timestamp).total_seconds()
        print(f"[v{pref['version']} {pref['mode'][:7]}] {name} -> {node} "
              f"| awake {int(awake.sum())}/{len(workers)} "
              f"| decide {decision_ms:.0f} ms, bind {bind_ms:.0f} ms"
              f"{' | cap relaxed' if relaxed else ''}")
        self.log({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pod": name, "node": node, "policy": self.policy,
            "pref_version": pref["version"], "pref_mode": pref["mode"],
            "w_energy": round(pref["w"][0], 3),
            "w_latency": round(pref["w"][1], 3),
            "cap": pref["cap"], "cap_relaxed": int(relaxed),
            "decision_ms": round(decision_ms, 2),
            "bind_ms": round(bind_ms, 2),
            "pending_s": round(pending_s, 2),
            "awake_nodes": int(awake.sum()),
            "modelled_power": round(power, 4),
            "latency_factor": round(1.0 / (1.0 - rho), 3),
            **{f"cpu_{i}": round(float(c), 3) for i, c in enumerate(cpu)},
        })

    def run(self):
        print(f"IntentSched scheduler started: policy={self.policy}, "
              f"namespace={self.ns}, log={self.log_path}")
        selector = f"spec.schedulerName={SCHEDULER_NAME},spec.nodeName="
        while True:
            pods = [p for p in self.v1.list_namespaced_pod(
                        self.ns, field_selector=selector).items
                    if p.status.phase == "Pending"
                    and p.metadata.deletion_timestamp is None]
            pods.sort(key=lambda p: p.metadata.creation_timestamp)
            for pod in pods:
                self.schedule_one(pod)
            time.sleep(0.2 if not pods else 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ppo", "least_loaded", "best_fit"],
                    default="ppo")
    ap.add_argument("--namespace", default="intentsched-demo")
    ap.add_argument("--model", default="rl/models/intentsched_ppo_v22.zip")
    ap.add_argument("--log", default="results/k8s_schedule_log.csv")
    args = ap.parse_args()
    try:
        IntentScheduler(args.namespace, args.policy, args.model,
                        args.log).run()
    except KeyboardInterrupt:
        print("\nScheduler stopped.")


if __name__ == "__main__":
    main()