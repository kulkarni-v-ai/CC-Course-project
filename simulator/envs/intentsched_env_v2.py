"""
IntentSched simulator v2.

- Active-node power model: a node with no running pods sleeps (0 power);
  an awake node draws P_IDLE + (P_MAX - P_IDLE) * cpu_utilization.
  This is a MODELLED energy proxy (normalized units), not measured power.
- Pods depart after a sampled duration, freeing resources.
- Latency proxy: M/M/1 slowdown factor 1/(1 - rho) of the chosen node,
  rho = max(cpu, mem) after placement. A simulator proxy, not app latency.
- Preference-conditioned observation; preference can be changed at
  runtime with set_preference() (used later by the intent engine).
- Action masking from CPU/memory feasibility. If no node fits, action 0
  is exposed only as a rejection sentinel; step() rejects the pod.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from simulator.workload_v2 import sample_background, sample_pods

P_IDLE = 0.6
P_MAX = 1.0
RHO_CAP = 0.95
LAT_SCALE = 1.0 / (1.0 - RHO_CAP) - 1.0   # maps factor 1..20 -> cost 0..1
SLO_FACTOR = 4.0                           # slowdown > 4x (rho > 0.75) = SLO miss
EPS = 1e-6


def normalize_preference(pref):
    if isinstance(pref, dict):
        v = np.array([pref["energy"], pref["latency"], pref["balance"]],
                     dtype=np.float64)
    else:
        v = np.asarray(pref, dtype=np.float64)
    if v.shape != (3,) or np.any(v < 0) or v.sum() <= 0:
        raise ValueError("preference must be 3 non-negative weights, sum > 0")
    return v / v.sum()


class IntentSchedEnvV2(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_nodes=5, num_pods=200, preference=None,
                 duration_range=(20, 60), render_mode=None,
                 energy_reward="marginal"):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_pods = num_pods
        self.duration_range = duration_range
        self.render_mode = render_mode
        if energy_reward not in ("marginal", "cluster", "hybrid"):
            raise ValueError("energy_reward must be marginal|cluster|hybrid")
        self.energy_reward = energy_reward
        self.fixed_preference = (
            None if preference is None else normalize_preference(preference)
        )
        self.preference = (
            self.fixed_preference if self.fixed_preference is not None
            else np.full(3, 1 / 3)
        )
        self.action_space = spaces.Discrete(num_nodes)
        # per node: cpu, mem, awake flag | pod: cpu, mem, duration | pref x3
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=(num_nodes * 3 + 6,), dtype=np.float32
        )

    # ---------- public helpers ----------
    def set_preference(self, pref):
        """Runtime steering hook (slow loop / intent engine)."""
        self.preference = normalize_preference(pref)

    def set_util_cap(self, cap, hard=False):
        """Operator/controller utilization cap (mask rule)."""
        self.util_cap = cap
        self.util_cap_hard = hard

    def action_masks(self):
        mask, _ = self._allowed()
        if not mask.any():
            mask = mask.copy()
            mask[0] = True   # rejection sentinel, NOT a feasible placement
        return mask

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if "preference" in options:
            self.preference = normalize_preference(options["preference"])
        elif self.fixed_preference is not None:
            self.preference = self.fixed_preference.copy()
        else:
            self.preference = self.np_random.dirichlet(np.ones(3))

        workload = options.get("workload")
        if workload is None:
            bg_cpu, bg_mem = sample_background(self.np_random, self.num_nodes)
            pods = sample_pods(self.np_random, self.num_pods,
                               self.duration_range)
        else:
            bg_cpu, bg_mem, pods = workload
            if len(bg_cpu) != self.num_nodes:
                raise ValueError("workload node count != env num_nodes")

        self.bg_cpu = np.asarray(bg_cpu, dtype=np.float64).copy()
        self.bg_mem = np.asarray(bg_mem, dtype=np.float64).copy()
        self.cpu_usage = self.bg_cpu.copy()
        self.mem_usage = self.bg_mem.copy()
        self.pods = list(pods)
        self.running_count = np.zeros(self.num_nodes, dtype=np.int64)
        self.running = []          # (end_time, node, cpu, mem)
        self.t = 0
        self.util_cap = None
        self.util_cap_hard = False
        self.cap_relaxations = 0

        self.scheduled = 0
        self.unscheduled = 0
        self.energy_total = 0.0
        self.awake_sum = 0.0
        self.balance_sum = 0.0
        self.latency_factors = []
        self.total_reward = 0.0
        self.placements = []

        self._release()
        return self._get_obs(), self._get_info()

    def step(self, action):
        action = int(action)
        pod_cpu, pod_mem, duration = self.pods[self.t]
        allowed, relaxed = self._allowed()
        if relaxed:
            self.cap_relaxations += 1
        scheduled = bool(allowed[action])

        if scheduled:
            was_awake = self.running_count[action] > 0
            if was_awake:
                marginal = (P_MAX - P_IDLE) * pod_cpu
            else:
                marginal = P_IDLE + (P_MAX - P_IDLE) * (
                    self.cpu_usage[action] + pod_cpu)
            energy_cost = min(marginal / P_MAX, 1.0)

            self.cpu_usage[action] += pod_cpu
            self.mem_usage[action] += pod_mem
            self.running_count[action] += 1
            self.running.append(
                (self.t + duration, action, pod_cpu, pod_mem))
            self.scheduled += 1
            self.placements.append(action)

            rho = min(max(self.cpu_usage[action], self.mem_usage[action]),
                      RHO_CAP)
            factor = 1.0 / (1.0 - rho)
            self.latency_factors.append(factor)
            latency_cost = (factor - 1.0) / LAT_SCALE

            balance_cost = min(2.0 * self._balance(), 1.0)

            cluster_cost = self._cluster_power() / (
                self.num_nodes * P_MAX)
            if self.energy_reward == "cluster":
                # Aligned with the energy_total metric.
                energy_cost = cluster_cost
            elif self.energy_reward == "hybrid":
                # Action-attributable wake cost + long-term cluster power.
                energy_cost = 0.5 * energy_cost + 0.5 * cluster_cost
            w = self.preference
            reward = 1.0 - (w[0] * energy_cost + w[1] * latency_cost
                            + w[2] * balance_cost)
        else:
            self.unscheduled += 1
            self.placements.append(-1)
            reward = -1.0

        self.energy_total += self._cluster_power()
        self.awake_sum += float(np.sum(self.running_count > 0))
        self.balance_sum += self._balance()
        self.total_reward += reward

        self.t += 1
        terminated = self.t >= len(self.pods)
        if not terminated:
            self._release()

        return self._get_obs(), float(reward), terminated, False, \
            self._get_info()

    # ---------- internals ----------
    def _release(self):
        keep = []
        for end_t, node, c, m in self.running:
            if end_t <= self.t:
                self.cpu_usage[node] = max(self.cpu_usage[node] - c,
                                           self.bg_cpu[node])
                self.mem_usage[node] = max(self.mem_usage[node] - m,
                                           self.bg_mem[node])
                self.running_count[node] -= 1
            else:
                keep.append((end_t, node, c, m))
        self.running = keep

    def _current_pod(self):
        if self.t < len(self.pods):
            return self.pods[self.t]
        return (0.0, 0.0, 0)

    def _allowed(self):
        """Eq. (11): live feasibility, then cap. Hard cap never
        relaxed; soft cap relaxed only if it leaves no node."""
        feasible = self._feasible()
        if self.util_cap is None:
            return feasible, False
        pod_cpu, pod_mem, _ = self._current_pod()
        under = (np.maximum(self.cpu_usage + pod_cpu,
                            self.mem_usage + pod_mem)
                 <= self.util_cap + EPS)
        capped = feasible & under
        if capped.any() or self.util_cap_hard:
            return capped, False
        return feasible, True

    def _feasible(self):
        pod_cpu, pod_mem, _ = self._current_pod()
        return ((self.cpu_usage + pod_cpu <= 1.0 + EPS)
                & (self.mem_usage + pod_mem <= 1.0 + EPS))

    def _cluster_power(self):
        awake = self.running_count > 0
        power = np.where(
            awake, P_IDLE + (P_MAX - P_IDLE) * self.cpu_usage, 0.0)
        return float(np.sum(power))

    def _balance(self):
        awake = self.running_count > 0
        if awake.sum() < 2:
            return 0.0
        load = 0.7 * self.cpu_usage[awake] + 0.3 * self.mem_usage[awake]
        return float(np.std(load))

    def _get_obs(self):
        pod_cpu, pod_mem, duration = self._current_pod()
        feats = []
        for i in range(self.num_nodes):
            feats.extend([self.cpu_usage[i], self.mem_usage[i],
                          float(self.running_count[i] > 0)])
        feats.extend([pod_cpu, pod_mem, min(duration / 100.0, 1.0)])
        feats.extend(self.preference.tolist())
        return np.clip(np.asarray(feats, dtype=np.float32), 0.0, 1.0)

    def _get_info(self):
        arrived = self.scheduled + self.unscheduled
        steps = max(arrived, 1)
        lf = np.asarray(self.latency_factors) if self.latency_factors \
            else np.array([1.0])
        return {
            "arrived": arrived,
            "scheduled": self.scheduled,
            "unscheduled": self.unscheduled,
            "success_rate": 100.0 * self.scheduled / steps,
            "energy_total": self.energy_total,
            "mean_awake_nodes": self.awake_sum / steps,
            "mean_latency_factor": float(lf.mean()),
            "p95_latency_factor": float(np.percentile(lf, 95)),
            "slo_violation_rate": 100.0 * float(np.mean(lf > SLO_FACTOR)),
            "mean_balance": self.balance_sum / steps,
            "total_reward": self.total_reward,
            "cap_relaxations": self.cap_relaxations,
            "preference": self.preference.copy(),
        }

    def render(self):
        print("t", self.t, "cpu", np.round(self.cpu_usage, 3),
              "awake", self.running_count > 0)
