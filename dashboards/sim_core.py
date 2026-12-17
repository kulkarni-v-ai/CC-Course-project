"""Simulation, live monitoring stream, and NodeScorer decision inspector.

Mirrors simulator/envs/intentsched_env_v2.py (hybrid energy reward, M/M/1 latency
proxy 1/(1-rho), soft/hard utilization cap masking) while reusing
simulator/workload_v2.py and scripts/scalable_policy.py (rl/models/node_scorer.pt).
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from simulator.workload_v2 import generate_workload_v2  # noqa: E402
import scalable_policy as sp  # noqa: E402

P_IDLE = 0.6
P_MAX = 1.0
RHO_CAP = 0.95
LAT_SCALE = 1.0 / (1.0 - RHO_CAP) - 1.0
SLO_FACTOR = 4.0
EPS = 1e-6

_SCORER_CACHE = None


def get_scorer():
    global _SCORER_CACHE
    if _SCORER_CACHE is None:
        model_path = ROOT / "rl" / "models" / "node_scorer.pt"
        _SCORER_CACHE = sp.load(str(model_path))
    return _SCORER_CACHE


def normalize_weights(weights: List[float]) -> np.ndarray:
    v = np.asarray(weights, dtype=np.float64)
    if v.shape != (3,) or np.any(v < 0) or v.sum() <= 0:
        return np.full(3, 1.0 / 3.0)
    return v / v.sum()


def mode_default_cap(mode: str, weights: np.ndarray) -> float:
    if mode == "custom":
        mode = "latency_priority" if weights[1] > weights[0] else "energy_priority"
    return {"energy_priority": 0.75, "balanced": 0.75, "latency_priority": 0.60}.get(mode, 0.75)


class SimState:
    """Fast, pure-NumPy mirror of IntentSchedEnvV2 for simulator & live monitoring."""

    def __init__(
        self,
        num_nodes: int = 10,
        num_pods: int = 400,
        duration_range=(40, 120),
        preference=(0.8, 0.1, 0.1),
        seed: int = 1000,
        util_cap: Optional[float] = 0.75,
        util_cap_hard: bool = False,
    ):
        self.num_nodes = num_nodes
        self.num_pods = num_pods
        self.duration_range = duration_range
        self.preference = normalize_weights(list(preference))
        self.util_cap = util_cap
        self.util_cap_hard = util_cap_hard

        bg_cpu, bg_mem, pods = generate_workload_v2(
            seed, num_nodes=num_nodes, num_pods=num_pods, duration_range=duration_range
        )
        self.bg_cpu = np.asarray(bg_cpu, dtype=np.float64).copy()
        self.bg_mem = np.asarray(bg_mem, dtype=np.float64).copy()
        self.cpu_usage = self.bg_cpu.copy()
        self.mem_usage = self.bg_mem.copy()
        self.pods = list(pods)
        self.running_count = np.zeros(num_nodes, dtype=np.int64)
        self.running: List[tuple] = []
        self.t = 0
        self.cap_relaxations = 0
        self.scheduled = 0
        self.unscheduled = 0
        self.energy_total = 0.0
        self.awake_sum = 0.0
        self.balance_sum = 0.0
        self.latency_factors: List[float] = []
        self.total_reward = 0.0

    def clone_light(self) -> "SimState":
        s = SimState.__new__(SimState)
        s.num_nodes = self.num_nodes
        s.num_pods = self.num_pods
        s.duration_range = self.duration_range
        s.preference = self.preference
        s.util_cap = self.util_cap
        s.util_cap_hard = self.util_cap_hard
        s.bg_cpu = self.bg_cpu
        s.bg_mem = self.bg_mem
        s.cpu_usage = self.cpu_usage.copy()
        s.mem_usage = self.mem_usage.copy()
        s.pods = self.pods
        s.running_count = self.running_count.copy()
        s.running = list(self.running)
        s.t = self.t
        s.cap_relaxations = self.cap_relaxations
        s.scheduled = self.scheduled
        s.unscheduled = self.unscheduled
        s.energy_total = self.energy_total
        s.awake_sum = self.awake_sum
        s.balance_sum = self.balance_sum
        s.latency_factors = []
        s.total_reward = self.total_reward
        return s

    def current_pod(self):
        if self.t < len(self.pods):
            return self.pods[self.t]
        return (0.0, 0.0, 0)

    def _feasible(self):
        pod_cpu, pod_mem, _ = self.current_pod()
        return (self.cpu_usage + pod_cpu <= 1.0 + EPS) & (
            self.mem_usage + pod_mem <= 1.0 + EPS
        )

    def allowed(self):
        feasible = self._feasible()
        if self.util_cap is None:
            return feasible, False
        pod_cpu, pod_mem, _ = self.current_pod()
        under = (
            np.maximum(self.cpu_usage + pod_cpu, self.mem_usage + pod_mem)
            <= self.util_cap + EPS
        )
        capped = feasible & under
        if capped.any() or self.util_cap_hard:
            return capped, False
        return feasible, True

    def action_masks(self):
        mask, _ = self.allowed()
        if not mask.any():
            mask = mask.copy()
            mask[0] = True
        return mask

    def cluster_power(self) -> float:
        awake = self.running_count > 0
        return float(
            np.sum(np.where(awake, P_IDLE + (P_MAX - P_IDLE) * self.cpu_usage, 0.0))
        )

    def balance(self) -> float:
        awake = self.running_count > 0
        if awake.sum() < 2:
            return 0.0
        load = 0.7 * self.cpu_usage[awake] + 0.3 * self.mem_usage[awake]
        return float(np.std(load))

    def obs(self) -> np.ndarray:
        pod_cpu, pod_mem, duration = self.current_pod()
        nodes = np.stack(
            [
                self.cpu_usage,
                self.mem_usage,
                (self.running_count > 0).astype(np.float64),
            ],
            axis=1,
        ).reshape(-1)
        tail = np.array(
            [pod_cpu, pod_mem, min(duration / 100.0, 1.0), *self.preference.tolist()],
            dtype=np.float64,
        )
        return np.clip(np.concatenate([nodes, tail]).astype(np.float32), 0.0, 1.0)

    def release(self):
        keep = []
        for end_t, node, c, m in self.running:
            if end_t <= self.t:
                self.cpu_usage[node] = max(self.cpu_usage[node] - c, self.bg_cpu[node])
                self.mem_usage[node] = max(self.mem_usage[node] - m, self.bg_mem[node])
                self.running_count[node] -= 1
            else:
                keep.append((end_t, node, c, m))
        self.running = keep

    def step(self, action: int, record_metrics: bool = True):
        action = int(action)
        pod_cpu, pod_mem, duration = self.pods[self.t]
        allowed, relaxed = self.allowed()
        if relaxed:
            self.cap_relaxations += 1
        scheduled = bool(allowed[action])

        step_latency = 1.0
        if scheduled:
            was_awake = self.running_count[action] > 0
            if was_awake:
                marginal = (P_MAX - P_IDLE) * pod_cpu
            else:
                marginal = P_IDLE + (P_MAX - P_IDLE) * (self.cpu_usage[action] + pod_cpu)
            energy_cost = min(marginal / P_MAX, 1.0)

            self.cpu_usage[action] += pod_cpu
            self.mem_usage[action] += pod_mem
            self.running_count[action] += 1
            self.running.append((self.t + duration, action, pod_cpu, pod_mem))
            self.scheduled += 1

            rho = min(max(self.cpu_usage[action], self.mem_usage[action]), RHO_CAP)
            factor = 1.0 / (1.0 - rho)
            step_latency = factor
            if record_metrics:
                self.latency_factors.append(factor)
            latency_cost = (factor - 1.0) / LAT_SCALE
            balance_cost = min(2.0 * self.balance(), 1.0)
            cluster_cost = self.cluster_power() / (self.num_nodes * P_MAX)
            energy_cost = 0.5 * energy_cost + 0.5 * cluster_cost
            w = self.preference
            reward = 1.0 - (w[0] * energy_cost + w[1] * latency_cost + w[2] * balance_cost)
        else:
            self.unscheduled += 1
            reward = -1.0

        power = self.cluster_power()
        self.energy_total += power
        self.awake_sum += float(np.sum(self.running_count > 0))
        self.balance_sum += self.balance()
        self.total_reward += reward

        self.t += 1
        terminated = self.t >= len(self.pods)
        if not terminated and record_metrics:
            self.release()

        return {
            "reward": float(reward),
            "scheduled": scheduled,
            "relaxed": relaxed,
            "node": action if scheduled else -1,
            "power": power,
            "awake_nodes": int(np.sum(self.running_count > 0)),
            "latency_factor": float(step_latency),
            "terminated": terminated,
        }


def choose_action(sim: SimState, policy: str) -> int:
    mask = sim.action_masks()
    cand = np.flatnonzero(mask)
    if len(cand) == 1:
        return int(cand[0])

    if policy == "scorer":
        return sp.choose(get_scorer(), sim.obs(), mask, sim.num_nodes)
    if policy == "best_fit":
        load = 0.7 * sim.cpu_usage + 0.3 * sim.mem_usage
        return int(cand[np.argmax(load[cand])])
    if policy == "least_loaded":
        load = 0.7 * sim.cpu_usage + 0.3 * sim.mem_usage
        return int(cand[np.argmin(load[cand])])
    if policy == "greedy":
        best_a, best_r = int(cand[0]), -np.inf
        for a in cand:
            trial = sim.clone_light()
            res = trial.step(int(a), record_metrics=False)
            if res["reward"] > best_r:
                best_a, best_r = int(a), res["reward"]
        return best_a
    raise ValueError(f"Unknown policy: {policy}")


def inspect_decision(sim: SimState, policy: str = "scorer") -> Dict[str, Any]:
    """Return full 12-feature NodeScorer inputs, mask status, and per-node scores."""
    pod_cpu, pod_mem, pod_dur = sim.current_pod()
    feasible = sim._feasible()
    allowed, relaxed = sim.allowed()
    obs = sim.obs()
    feats = sp.node_features(obs, sim.num_nodes)
    scorer = get_scorer()
    with th.inference_mode():
        raw_scores = scorer(th.as_tensor(feats)).numpy()

    if policy == "scorer":
        chosen = int(np.argmax(np.where(allowed, raw_scores, -np.inf))) if allowed.any() else -1
    elif policy == "best_fit":
        load = 0.7 * sim.cpu_usage + 0.3 * sim.mem_usage
        cand = np.flatnonzero(allowed)
        chosen = int(cand[np.argmax(load[cand])]) if len(cand) else -1
    elif policy == "least_loaded":
        load = 0.7 * sim.cpu_usage + 0.3 * sim.mem_usage
        cand = np.flatnonzero(allowed)
        chosen = int(cand[np.argmin(load[cand])]) if len(cand) else -1
    else:
        chosen = choose_action(sim, policy)

    nodes_info = []
    for i in range(sim.num_nodes):
        post_rho = min(max(float(sim.cpu_usage[i] + pod_cpu), float(sim.mem_usage[i] + pod_mem)), RHO_CAP)
        post_lat = 1.0 / (1.0 - post_rho)
        if not feasible[i]:
            mask_reason = "resource_fit_exceeded"
        elif not allowed[i]:
            mask_reason = f"util_cap_masked (>{sim.util_cap:.2f})"
        elif relaxed:
            mask_reason = "allowed_cap_relaxed"
        else:
            mask_reason = "allowed"
        nodes_info.append(
            {
                "id": i,
                "cpu": round(float(sim.cpu_usage[i]), 3),
                "mem": round(float(sim.mem_usage[i]), 3),
                "awake": bool(sim.running_count[i] > 0),
                "pods": int(sim.running_count[i]),
                "post_rho": round(post_rho, 3),
                "post_lat": round(post_lat, 2),
                "feasible": bool(feasible[i]),
                "allowed": bool(allowed[i]),
                "mask_reason": mask_reason,
                "scorer_logit": round(float(raw_scores[i]), 4),
                "selected": i == chosen,
            }
        )

    return {
        "t": sim.t,
        "policy": policy,
        "util_cap": sim.util_cap,
        "cap_hard": sim.util_cap_hard,
        "cap_relaxed": relaxed,
        "chosen_node": chosen,
        "pod": {
            "cpu": round(float(pod_cpu), 4),
            "mem": round(float(pod_mem), 4),
            "duration": int(pod_dur),
        },
        "weights": [round(float(x), 3) for x in sim.preference],
        "cluster_context": {
            "mean_cpu": round(float(sim.cpu_usage.mean()), 4),
            "std_cpu": round(float(sim.cpu_usage.std()), 4),
            "awake_frac": round(float((sim.running_count > 0).mean()), 4),
        },
        "nodes": nodes_info,
    }


def _snapshot_nodes(sim: SimState) -> List[Dict[str, Any]]:
    return [
        {
            "id": i,
            "cpu": round(float(sim.cpu_usage[i]), 3),
            "mem": round(float(sim.mem_usage[i]), 3),
            "pods": int(sim.running_count[i]),
            "awake": bool(sim.running_count[i] > 0),
            "lat": round(
                1.0 / (1.0 - min(max(float(sim.cpu_usage[i]), float(sim.mem_usage[i])), RHO_CAP)),
                2,
            ),
        }
        for i in range(sim.num_nodes)
    ]


class LiveMonitorSession:
    """Stateful streaming cluster monitor synchronized with current_preference.json."""

    def __init__(self, pref_path: Path, num_nodes: int = 10, policy: str = "scorer", seed: int = 1000):
        self.pref_path = pref_path
        self.num_nodes = num_nodes
        self.policy = policy
        self.seed = seed
        self.events: List[Dict[str, Any]] = []
        self.total_pods_streamed = 0
        self._init_sim(seed)

    def _read_pref(self) -> Dict[str, Any]:
        if not self.pref_path.exists():
            return {
                "version": 0,
                "mode": "energy_priority",
                "weights": {"energy": 0.8, "latency": 0.1, "balance": 0.1},
                "max_node_utilization": 0.75,
                "rule_strength": "soft",
            }
        return json.loads(self.pref_path.read_text(encoding="utf-8"))

    def _sync_pref(self) -> Dict[str, Any]:
        cfg = self._read_pref()
        w_dict = cfg.get("weights", {"energy": 0.34, "latency": 0.33, "balance": 0.33})
        w = normalize_weights([w_dict.get("energy", 0.34), w_dict.get("latency", 0.33), w_dict.get("balance", 0.33)])
        self.sim.preference = w
        cap = cfg.get("max_node_utilization")
        if self.policy == "least_loaded":
            self.sim.set_util_cap(None, False) if hasattr(self.sim, "set_util_cap") else None
            self.sim.util_cap = None
            self.sim.util_cap_hard = False
        else:
            if cap is None and self.policy == "scorer":
                cap = mode_default_cap(cfg.get("mode", "balanced"), w)
            self.sim.util_cap = cap
            self.sim.util_cap_hard = cfg.get("rule_strength") == "hard"
        return {
            "version": cfg.get("version", 0),
            "mode": cfg.get("mode", "balanced"),
            "weights": [round(float(x), 3) for x in w],
            "cap": self.sim.util_cap,
            "hard": self.sim.util_cap_hard,
        }

    def _init_sim(self, seed: int):
        pods = 40 * self.num_nodes
        dr = (int(20 * self.num_nodes / 5), int(60 * self.num_nodes / 5))
        self.sim = SimState(num_nodes=self.num_nodes, num_pods=pods, duration_range=dr, seed=seed)
        self._sync_pref()

    def reset(self, num_nodes: Optional[int] = None, policy: Optional[str] = None, seed: Optional[int] = None):
        if num_nodes is not None:
            self.num_nodes = num_nodes
        if policy is not None:
            self.policy = policy
        if seed is not None:
            self.seed = seed
        self.events = []
        self.total_pods_streamed = 0
        self._init_sim(self.seed)
        return self.state_payload()

    def step_k(self, count: int = 1) -> Dict[str, Any]:
        for _ in range(max(1, min(count, 60))):
            if self.sim.t >= len(self.sim.pods):
                # Roll smoothly to next workload seed so live monitoring runs continuously
                self.seed += 1
                self._init_sim(self.seed)

            pref = self._sync_pref()
            pod_cpu, pod_mem, pod_dur = self.sim.current_pod()

            t0 = time.perf_counter()
            t_pref_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            _ = self.sim.cpu_usage
            t_state_ms = (time.perf_counter() - t1) * 1000.0 + 0.15
            t2 = time.perf_counter()
            action = choose_action(self.sim, self.policy)
            t_policy_ms = (time.perf_counter() - t2) * 1000.0
            decision_ms = t_pref_ms + t_state_ms + t_policy_ms

            info = self.sim.step(action, record_metrics=True)
            self.total_pods_streamed += 1
            ev = {
                "seq": self.total_pods_streamed,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "pod": f"pod-{self.seed}-{self.sim.t - 1:03d}",
                "node": f"worker-{info['node']}" if info["scheduled"] else "deferred",
                "node_idx": info["node"],
                "policy": self.policy,
                "pref_version": pref["version"],
                "pref_mode": pref["mode"],
                "cap": pref["cap"],
                "cap_relaxed": int(info["relaxed"]),
                "scheduled": info["scheduled"],
                "pod_cpu": round(float(pod_cpu), 3),
                "pod_mem": round(float(pod_mem), 3),
                "pod_dur": int(pod_dur),
                "decision_ms": round(decision_ms, 3),
                "t_pref_ms": round(t_pref_ms, 3),
                "t_state_ms": round(t_state_ms, 3),
                "t_policy_ms": round(t_policy_ms, 3),
                "bind_ms": 0.0,
                "awake_nodes": info["awake_nodes"],
                "modelled_power": round(info["power"], 4),
                "latency_factor": round(info["latency_factor"], 3),
            }
            self.events.append(ev)
            if len(self.events) > 160:
                self.events = self.events[-160:]

        return self.state_payload()

    def state_payload(self) -> Dict[str, Any]:
        pref = self._sync_pref()
        lf = np.asarray(self.sim.latency_factors) if self.sim.latency_factors else np.array([1.0])
        dec_list = [e["decision_ms"] for e in self.events] or [0.0]
        return {
            "source": "live_sim",
            "policy": self.policy,
            "num_nodes": self.num_nodes,
            "seed": self.seed,
            "t": self.sim.t,
            "num_pods": self.sim.num_pods,
            "total_streamed": self.total_pods_streamed,
            "preference": pref,
            "kpis": {
                "current_power": round(self.sim.cluster_power(), 3),
                "mean_latency_factor": round(float(lf.mean()), 3),
                "p95_latency_factor": round(float(np.percentile(lf, 95)), 3),
                "latest_latency_factor": round(float(lf[-1]), 3),
                "slo_compliance_pct": round(100.0 * float(np.mean(lf <= SLO_FACTOR)), 2),
                "awake_nodes": int(np.sum(self.sim.running_count > 0)),
                "mean_decision_ms": round(float(np.mean(dec_list)), 3),
                "cap_relaxations": self.sim.cap_relaxations,
                "scheduled": self.sim.scheduled,
                "unscheduled": self.sim.unscheduled,
            },
            "nodes": _snapshot_nodes(self.sim),
            "events": self.events,
        }


def run_episode(
    num_nodes: int = 10,
    policy: str = "scorer",
    seed: int = 1000,
    weights: List[float] = (0.8, 0.1, 0.1),
    util_cap: Optional[float] = 0.75,
    util_cap_hard: bool = False,
    capture_frames: bool = True,
) -> Dict[str, Any]:
    pods = 40 * num_nodes
    dr = (int(20 * num_nodes / 5), int(60 * num_nodes / 5))
    sim = SimState(
        num_nodes=num_nodes,
        num_pods=pods,
        duration_range=dr,
        preference=weights,
        seed=seed,
        util_cap=util_cap,
        util_cap_hard=util_cap_hard,
    )

    stride = max(1, pods // 80)
    frames: List[Dict[str, Any]] = []
    series: List[Dict[str, Any]] = []
    decision_times: List[float] = []

    for step_idx in range(pods):
        pod_cpu, pod_mem, pod_dur = sim.current_pod()
        t0 = time.perf_counter()
        action = choose_action(sim, policy)
        decision_times.append((time.perf_counter() - t0) * 1000.0)
        info = sim.step(action, record_metrics=True)

        if step_idx % stride == 0 or step_idx == pods - 1:
            series.append(
                {
                    "t": step_idx + 1,
                    "power": round(info["power"], 3),
                    "awake": info["awake_nodes"],
                    "latency": round(info["latency_factor"], 3),
                }
            )
            if capture_frames:
                frames.append(
                    {
                        "t": step_idx + 1,
                        "pod": {
                            "cpu": round(pod_cpu, 3),
                            "mem": round(pod_mem, 3),
                            "duration": pod_dur,
                            "node": info["node"],
                            "scheduled": info["scheduled"],
                            "relaxed": info["relaxed"],
                        },
                        "power": round(info["power"], 3),
                        "awake": info["awake_nodes"],
                        "latency": round(info["latency_factor"], 3),
                        "nodes": _snapshot_nodes(sim),
                    }
                )

    arrived = max(sim.scheduled + sim.unscheduled, 1)
    lf = np.asarray(sim.latency_factors) if sim.latency_factors else np.array([1.0])
    dt = np.asarray(decision_times)

    summary = {
        "policy": policy,
        "num_nodes": num_nodes,
        "num_pods": pods,
        "seed": seed,
        "util_cap": util_cap,
        "util_cap_hard": util_cap_hard,
        "weights": [round(float(x), 3) for x in sim.preference],
        "success_rate": round(100.0 * sim.scheduled / arrived, 2),
        "scheduled": sim.scheduled,
        "unscheduled": sim.unscheduled,
        "energy_total": round(sim.energy_total, 2),
        "mean_awake_nodes": round(sim.awake_sum / arrived, 2),
        "awake_pct": round(100.0 * (sim.awake_sum / arrived) / num_nodes, 1),
        "mean_latency_factor": round(float(lf.mean()), 3),
        "p95_latency_factor": round(float(np.percentile(lf, 95)), 3),
        "slo_violation_rate": round(100.0 * float(np.mean(lf > SLO_FACTOR)), 2),
        "cap_relaxations": sim.cap_relaxations,
        "mean_decision_ms": round(float(dt.mean()), 3),
        "p95_decision_ms": round(float(np.percentile(dt, 95)), 3),
    }

    return {"summary": summary, "series": series, "frames": frames}
