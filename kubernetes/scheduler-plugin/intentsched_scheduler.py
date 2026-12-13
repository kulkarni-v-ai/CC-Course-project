"""
IntentSched Kubernetes scheduler (research prototype, out-of-cluster, Python).

Fast loop: for each pending pod with spec.schedulerName=intentsched
  live mask (Ready, taints, nodeSelector, virtual-capacity fit)
  -> utilization cap from validated intent (hard/soft, eq. 11)
  -> MaskablePPO (or a baseline) picks a node
  -> Binding via the Kubernetes API.
Pods with no allowed node stay Pending (deferred).

Latency optimisations (v2):
  --state cache   : watch-based node/pod cache (informer pattern) + "assumed"
                    pods after bind, instead of 2 API LIST calls per decision
  --infer direct  : single-thread torch, direct masked-argmax forward pass
                    (startup self-check: identical choices to model.predict)
  preference file re-read only when its mtime changes
Legacy behaviour: --state api --infer predict

Limitations: kind nodes share one laptop, so each worker is given a
VIRTUAL capacity; utilization is request-based; energy and latency in the
log are MODELLED proxies. Decision latency (ms) is measured.
"""
import argparse
import csv
import json
import os
import threading
import time
from datetime import datetime, timezone

import numpy as np
from kubernetes import client, config, watch
from kubernetes.client.rest import ApiException

SCHEDULER_NAME = "intentsched"
NUM_MODEL_NODES = 5
LIMIT = {"n": NUM_MODEL_NODES}   # raised for the size-independent scorer
VIRTUAL_CPU_M = 2000.0
VIRTUAL_MEM_MI = 4096.0
BACKGROUND = 0.03
P_IDLE, P_MAX = 0.6, 1.0
RHO_CAP = 0.95
EPS = 1e-6
PREF_FILE = "intent-engine/state/current_preference.json"
PREF_POLL_S = 0.25   # check the intent file at most 4x per second
CP_LABEL = "node-role.kubernetes.io/control-plane"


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


def is_schedulable_pending(p):
    return (p.spec.scheduler_name == SCHEDULER_NAME and not p.spec.node_name
            and p.status.phase == "Pending"
            and p.metadata.deletion_timestamp is None)


def accumulate(pods, workers, assumed):
    """Request-based utilisation per worker (+ assumed, not yet observed)."""
    idx = {n.metadata.name: i for i, n in enumerate(workers)}
    k = len(workers)
    cpu = np.full(k, BACKGROUND)
    mem = np.full(k, BACKGROUND)
    count = np.zeros(k, dtype=int)
    seen_bound = set()
    for p in pods:
        if (p.spec.node_name in idx
                and p.status.phase not in ("Succeeded", "Failed")):
            c, m = pod_requests(p)
            i = idx[p.spec.node_name]
            cpu[i] += c
            mem[i] += m
            count[i] += 1
            seen_bound.add(p.metadata.name)
    for name, (node, c, m) in assumed.items():
        if name not in seen_bound and node in idx:
            i = idx[node]
            cpu[i] += c
            mem[i] += m
            count[i] += 1
    return cpu, mem, count


# ---------------- preference (slow loop output) ----------------
class PreferenceSource:
    """Re-reads the validated preference file only when its mtime changes."""

    DEFAULT = {"version": 0, "mode": "default", "w": np.full(3, 1 / 3),
               "cap": None, "hard": False}

    def __init__(self):
        self.mtime, self.cached = None, dict(self.DEFAULT)
        self.checked = -1.0

    def get(self):
        now = time.monotonic()
        if now - self.checked < PREF_POLL_S:
            return self.cached
        self.checked = now
        try:
            mt = os.stat(PREF_FILE).st_mtime_ns
        except OSError:
            return dict(self.DEFAULT)
        if mt != self.mtime:
            try:
                with open(PREF_FILE) as f:
                    cfg = json.load(f)
                w = np.array([cfg["weights"]["energy"],
                              cfg["weights"]["latency"],
                              cfg["weights"]["balance"]], dtype=np.float64)
                self.cached = {"version": cfg["version"], "mode": cfg["mode"],
                               "w": w / w.sum(),
                               "cap": cfg.get("max_node_utilization"),
                               "hard": cfg.get("rule_strength") == "hard"}
                self.mtime = mt
            except (OSError, KeyError, ValueError):
                pass          # keep last valid preference
        return self.cached
    MODE_DEFAULT_CAP = {"energy_priority": 0.75, "balanced": 0.75,
                    "latency_priority": 0.60}


MODE_DEFAULT_CAP = {"energy_priority": 0.75, "balanced": 0.75,
                    "latency_priority": 0.60}


def mode_default_cap(pref):
    """Cap used when the validated intent gives none (PPO only).
    0.75 = SLO-derived (1 - 1/4); 0.60 = latency setting from the cap sweep.
    'custom' follows its dominant weight."""
    mode = pref["mode"]
    if mode == "custom":
        mode = ("latency_priority" if pref["w"][1] > pref["w"][0]
                else "energy_priority")
    return MODE_DEFAULT_CAP.get(mode, 0.75)

# ---------------- cluster state providers ----------------
class ApiState:
    """Legacy: 2 LIST calls per decision."""

    def __init__(self, v1, ns):
        self.v1, self.ns = v1, ns

    def workers(self):
        nodes = self.v1.list_node(label_selector=f"!{CP_LABEL}").items
        nodes.sort(key=lambda n: n.metadata.name)
        return nodes[:LIMIT["n"]]

    def state(self, workers):
        return accumulate(self.v1.list_namespaced_pod(self.ns).items,
                          workers, {})

    def pending(self):
        sel = f"spec.schedulerName={SCHEDULER_NAME},spec.nodeName="
        return [p for p in self.v1.list_namespaced_pod(
            self.ns, field_selector=sel).items if is_schedulable_pending(p)]

    def assume(self, name, node, c, m):
        pass


class CacheState:
    """Informer-style cache: LIST once, then WATCH; relist on errors."""

    def __init__(self, v1, ns):
        self.v1, self.ns = v1, ns
        self.lock = threading.Lock()
        self.nodes, self.pods, self.assumed = {}, {}, {}
        self.synced = {"nodes": threading.Event(), "pods": threading.Event()}
        for kind in ("nodes", "pods"):
            threading.Thread(target=self._loop, args=(kind,),
                             daemon=True).start()
        for e in self.synced.values():
            e.wait(timeout=30)

    def _list(self, kind, **kw):
        if kind == "nodes":
            return self.v1.list_node(**kw)
        return self.v1.list_namespaced_pod(self.ns, **kw)

    def _loop(self, kind):
        while True:
            try:
                lst = self._list(kind)
                with self.lock:
                    store = {o.metadata.name: o for o in lst.items}
                    if kind == "nodes":
                        self.nodes = store
                    else:
                        self.pods = store
                self.synced[kind].set()
                w = watch.Watch()
                fn = (self.v1.list_node if kind == "nodes"
                      else self.v1.list_namespaced_pod)
                args = () if kind == "nodes" else (self.ns,)
                for ev in w.stream(fn, *args,
                                   resource_version=lst.metadata.resource_version,
                                   timeout_seconds=300):
                    if ev["type"] == "ERROR":
                        break                       # e.g. 410 Gone -> relist
                    obj = ev["object"]
                    name = obj.metadata.name
                    with self.lock:
                        store = self.nodes if kind == "nodes" else self.pods
                        if ev["type"] == "DELETED":
                            store.pop(name, None)
                            self.assumed.pop(name, None)
                        else:
                            store[name] = obj
                            if kind == "pods" and obj.spec.node_name:
                                self.assumed.pop(name, None)
            except Exception as e:   # noqa: BLE001  (keep cache alive)
                print(f"[cache] {kind} watch restart: {type(e).__name__}: {e}")
                time.sleep(0.5)

    def workers(self):
        with self.lock:
            nodes = [n for n in self.nodes.values()
                     if CP_LABEL not in (n.metadata.labels or {})]
        nodes.sort(key=lambda n: n.metadata.name)
        return nodes[:LIMIT["n"]]

    def state(self, workers):
        with self.lock:
            pods = list(self.pods.values())
            assumed = dict(self.assumed)
        return accumulate(pods, workers, assumed)

    def pending(self):
        with self.lock:
            return [p for p in self.pods.values()
                    if is_schedulable_pending(p)
                    and p.metadata.name not in self.assumed]

    def assume(self, name, node, c, m):
        with self.lock:
            self.assumed[name] = (node, c, m)


# ---------------- scheduler ----------------
class IntentScheduler:
    def __init__(self, ns, policy, model_path, log_path, state_mode,
                 infer_mode):
        config.load_kube_config()
        self.v1 = client.CoreV1Api()
        self.ns, self.policy, self.log_path = ns, policy, log_path
        self.state_mode, self.infer_mode = state_mode, infer_mode
        self.prefs = PreferenceSource()
        self.model = None
        if policy == "ppo":
            import torch as th
            th.set_num_threads(1)
            from sb3_contrib import MaskablePPO
            self.th = th
            self.model = MaskablePPO.load(model_path, device="cpu")
            self.model.policy.set_training_mode(False)
            if infer_mode == "direct":
                self._self_check()
        if policy == "scorer":
            import sys as _sys
            import torch as th
            th.set_num_threads(1)
            _sys.path.insert(0, os.path.join(os.path.dirname(
                os.path.abspath(__file__)), "..", "..", "scripts"))
            import scalable_policy as _sp
            self.sp = _sp
            self.scorer = _sp.load(model_path)
            LIMIT["n"] = 10_000
        if policy != "ppo":
            LIMIT["n"] = 10_000   # only the 5-node PPO keeps the limit
        self.state = (CacheState(self.v1, ns) if state_mode == "cache"
                      else ApiState(self.v1, ns))
        self.deferred = set()
        self.last_version = None
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self.new_log = not os.path.exists(log_path)

    # ----- inference -----
    def _direct(self, obs, mask):
        with self.th.inference_mode():
            o = self.th.as_tensor(obs).unsqueeze(0)
            dist = self.model.policy.get_distribution(
                o, action_masks=mask[None, :])
            return int(self.th.argmax(dist.distribution.logits,
                                      dim=1).item())

    def _self_check(self, n=300):
        rng = np.random.default_rng(0)
        agree = 0
        for _ in range(n):
            obs = rng.random(21).astype(np.float32)
            mask = rng.random(NUM_MODEL_NODES) < 0.6
            if not mask.any():
                mask[rng.integers(NUM_MODEL_NODES)] = True
            a, _ = self.model.predict(obs, action_masks=mask,
                                      deterministic=True)
            agree += int(int(a) == self._direct(obs, mask))
        print(f"[self-check] direct inference == model.predict on "
              f"{agree}/{n} random states")
        if agree != n:
            print("[self-check] MISMATCH -> falling back to model.predict")
            self.infer_mode = "predict"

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
            return None, pc, pm, relaxed, 0.0

        t_pol = time.perf_counter()
        if self.policy == "least_loaded":
            cand = np.where(allowed)[0]
            load = 0.7 * cpu + 0.3 * mem
            a = int(cand[np.argmin(load[cand])])
        elif self.policy == "best_fit":
            cand = np.where(allowed)[0]
            slack = (1 - cpu[cand] - pc) + (1 - mem[cand] - pm)
            a = int(cand[np.argmin(slack)])
        elif self.policy == "scorer":
            feats = []
            for i in range(k):
                feats += [cpu[i], mem[i], float(count[i] > 0)]
            feats += [pc, pm, min(dur / 100.0, 1.0)] + pref["w"].tolist()
            obs = np.clip(np.asarray(feats, dtype=np.float32), 0.0, 1.0)
            a = self.sp.choose(self.scorer, obs, allowed.astype(bool), k)
        else:
            # same 21-feature layout as IntentSchedEnvV2._get_obs()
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
            if self.infer_mode == "direct":
                a = self._direct(obs, mask)
            else:
                a, _ = self.model.predict(obs, action_masks=mask,
                                          deterministic=True)
                a = int(a)
        return a, pc, pm, relaxed, (time.perf_counter() - t_pol) * 1000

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
        pref = self.prefs.get()
        if self.policy in ("ppo", "scorer"):
            pref = dict(pref)
            default_cap = mode_default_cap(pref)
            if pref["cap"] is None:
                pref["cap"], pref["cap_src"] = default_cap, "mode-default"
            elif pref["cap"] > default_cap + EPS:
                if pref["version"] != self.last_version: print(f"[guardrail] intent cap {pref['cap']} > "
                      f"{default_cap} for {pref['mode']} -> clamped")
                pref["cap"], pref["cap_src"] = default_cap, "clamped"
        t_pref = (time.perf_counter() - t0) * 1000
        if pref["version"] != self.last_version:
            print(f"\n>>> PREFERENCE v{pref['version']} ({pref['mode']}) "
                  f"w={np.round(pref['w'], 3).tolist()} cap={pref['cap']} "
                  f"{'hard' if pref['hard'] else 'soft'}\n")
            self.last_version = pref["version"]
        t1 = time.perf_counter()
        workers = self.state.workers()
        cpu, mem, count = self.state.state(workers)
        t_state = (time.perf_counter() - t1) * 1000
        action, pc, pm, relaxed, t_policy = self.choose(
            pod, workers, cpu, mem, count, pref)
        decision_ms = (time.perf_counter() - t0) * 1000
        name = pod.metadata.name
        if action is None:
            if name not in self.deferred:
                print(f"DEFERRED {name}: no allowed node")
                self.deferred.add(name)
            return
        node = workers[action].metadata.name
        t2 = time.perf_counter()
        try:
            self.bind(pod, node, pref)
        except ApiException as e:
            print(f"bind failed for {name}: {e.status} {e.reason}")
            return
        bind_ms = (time.perf_counter() - t2) * 1000
        self.state.assume(name, node, pc, pm)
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
              f"| decide {decision_ms:.1f} ms, bind {bind_ms:.0f} ms"
              f"{' | cap relaxed' if relaxed else ''}")
        self.log({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pod": name, "node": node, "policy": self.policy,
            "pref_version": pref["version"], "pref_mode": pref["mode"],
            "w_energy": round(pref["w"][0], 3),
            "w_latency": round(pref["w"][1], 3),
            "cap": pref["cap"], "cap_relaxed": int(relaxed),
            "cap_src": pref.get("cap_src", "intent"),
            "decision_ms": round(decision_ms, 3),
            "bind_ms": round(bind_ms, 2),
            "t_pref_ms": round(t_pref, 3),
            "t_state_ms": round(t_state, 3),
            "t_policy_ms": round(t_policy, 3),
            "state_mode": self.state_mode, "infer_mode": self.infer_mode,
            "pending_s": round(pending_s, 2),
            "awake_nodes": int(awake.sum()),
            "modelled_power": round(power, 4),
            "latency_factor": round(1.0 / (1.0 - rho), 3),
            **{f"cpu_{i}": round(float(c), 3) for i, c in enumerate(cpu)},
        })

    def run(self):
        print(f"IntentSched scheduler started: policy={self.policy}, "
              f"state={self.state_mode}, infer={self.infer_mode}, "
              f"namespace={self.ns}, log={self.log_path}")
        while True:
            pods = self.state.pending()
            pods.sort(key=lambda p: p.metadata.creation_timestamp)
            for pod in pods:
                self.schedule_one(pod)
            idle = not pods or all(p.metadata.name in self.deferred
                                   for p in pods)
            if self.state_mode == "api":
                time.sleep(0.2 if not pods else 0.05)   # legacy polling
            else:
                time.sleep(0.05 if idle else 0.005)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ppo", "scorer", "least_loaded", "best_fit"],
                    default="ppo")
    ap.add_argument("--namespace", default="intentsched-demo")
    ap.add_argument("--model", default="rl/models/intentsched_ppo_v24_bc.zip")
    ap.add_argument("--log", default="results/k8s_schedule_log.csv")
    ap.add_argument("--state", choices=["cache", "api"], default="cache")
    ap.add_argument("--infer", choices=["direct", "predict"],
                    default="direct")
    args = ap.parse_args()
    try:
        IntentScheduler(args.namespace, args.policy, args.model, args.log,
                        args.state, args.infer).run()
    except KeyboardInterrupt:
        print("\nScheduler stopped.")


if __name__ == "__main__":
    main()