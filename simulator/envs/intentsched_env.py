import gymnasium as gym
import numpy as np
from gymnasium import spaces

class IntentSchedEnv(gym.Env):
    """
    IntentSched preference-conditioned, action-masked scheduling simulator.

    CPU and memory capacities are normalized to 1.0 per node.
    Energy is an illustrative utilization proxy, not measured power.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_nodes=3,
        max_pods=100,
        preference=None,
        workload_profile=(0.60, 0.30, 0.10),
        render_mode=None,
    ):
        super().__init__()

        if num_nodes < 1 or max_pods < 1:
            raise ValueError("num_nodes and max_pods must be positive")

        self.num_nodes = num_nodes
        self.max_pods = max_pods
        self.render_mode = render_mode

        self.preference = self._normalize_preference(
            preference or {
                "energy": 0.5,
                "latency": 0.3,
                "balance": 0.2,
            }
     )

        self.randomize_preference = preference is None
        self.workload_profile = np.asarray(
            workload_profile, dtype=np.float32
        )

        if (
            self.workload_profile.shape != (3,)
            or np.any(self.workload_profile < 0)
            or not np.isclose(self.workload_profile.sum(), 1.0)
        ):
            raise ValueError(
                "workload_profile must contain 3 non-negative "
                "probabilities summing to 1"
            )

        self.action_space = spaces.Discrete(self.num_nodes)

        # Per node: CPU, memory, pod count
        # Incoming pod: CPU and memory requirements
        # Preferences: energy, latency, balance
        obs_size = self.num_nodes * 3 + 5

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_size,),
            dtype=np.float32,
        )

        self.reset()

    @staticmethod
    def _normalize_preference(preference):
        values = np.asarray(
            [
                preference["energy"],
                preference["latency"],
                preference["balance"],
            ],
            dtype=np.float32,
        )

        if np.any(values < 0) or values.sum() <= 0:
            raise ValueError(
                "Preference weights must be non-negative "
                "and have a positive sum"
            )

        values /= values.sum()

        return {
            "energy": float(values[0]),
            "latency": float(values[1]),
            "balance": float(values[2]),
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.randomize_preference:
            choices = [
                {"energy": 0.7, "latency": 0.2, "balance": 0.1},
                {"energy": 0.1, "latency": 0.7, "balance": 0.2},
                {"energy": 0.33, "latency": 0.33, "balance": 0.34},
            ]

            selected = self.np_random.integers(0, len(choices))
            self.preference = self._normalize_preference(
                choices[selected]
            )

        self.cpu_capacity = np.ones(
            self.num_nodes, dtype=np.float32
        )
        self.mem_capacity = np.ones(
            self.num_nodes, dtype=np.float32
        )

        # Simulated background utilization
        self.cpu_usage = self.np_random.uniform(
            0.05, 0.15, self.num_nodes
        ).astype(np.float32)

        self.mem_usage = self.np_random.uniform(
            0.05, 0.15, self.num_nodes
        ).astype(np.float32)

        self.pod_count = np.zeros(
            self.num_nodes, dtype=np.float32
        )

        self.pods_arrived = 0
        self.pods_scheduled = 0
        self.pods_unscheduled = 0

        self.total_reward = 0.0
        self.total_energy_proxy = 0.0
        self.total_latency_proxy = 0.0
        self.total_balance_penalty = 0.0

        self._generate_pod()

        return self._get_obs(), self._get_info()

    def _generate_pod(self):
        profile = self.np_random.choice(
            ["small", "medium", "large"],
            p=self.workload_profile,
        )

        ranges = {
            "small": (0.015, 0.04),
            "medium": (0.03, 0.07),
            "large": (0.05, 0.12),
        }

        low, high = ranges[profile]

        self.pod_cpu = float(
            self.np_random.uniform(low, high)
        )
        self.pod_mem = float(
            self.np_random.uniform(low, high)
        )
        self.pod_profile = profile

    def _get_obs(self):
        node_features = []

        for i in range(self.num_nodes):
            node_features.extend(
                [
                    self.cpu_usage[i],
                    self.mem_usage[i],
                    min(self.pod_count[i] / self.max_pods, 1.0),
                ]
            )

        obs = node_features + [
            self.pod_cpu,
            self.pod_mem,
            self.preference["energy"],
            self.preference["latency"],
            self.preference["balance"],
        ]

        return np.asarray(obs, dtype=np.float32)

    def _feasibility_mask(self):
        cpu_ok = (
            self.cpu_usage + self.pod_cpu
            <= self.cpu_capacity + 1e-6
        )
        mem_ok = (
            self.mem_usage + self.pod_mem
            <= self.mem_capacity + 1e-6
        )
        return cpu_ok & mem_ok

    def action_masks(self):
        """
        True indicates a feasible node.

        MaskablePPO requires at least one valid action.
        When no node can fit the pod, action 0 acts as a
        rejection sentinel; step() does not place the pod.
        """
        mask = self._feasibility_mask()

        if not mask.any():
            mask[0] = True

        return mask

    def step(self, action):
        self.pods_arrived += 1

        feasible = self._feasibility_mask()
        scheduled = bool(feasible[action])

        if scheduled:
            self.cpu_usage[action] += self.pod_cpu
            self.mem_usage[action] += self.pod_mem
            self.pod_count[action] += 1
            self.pods_scheduled += 1

        else:
            self.pods_unscheduled += 1

        # Combined normalized utilization across nodes.
        combined_load = (
            0.7 * self.cpu_usage + 0.3 * self.mem_usage
        )

        energy_proxy = float(np.mean(combined_load))
        latency_proxy = float(
            np.max(np.maximum(self.cpu_usage, self.mem_usage))
        )
        balance_penalty = float(np.std(combined_load))

        # Positive reward for successful placement.
        # Placement quality costs depend on operator preferences.
        if scheduled:
            reward = 1.0 - (
                self.preference["energy"] * energy_proxy
                + self.preference["latency"] * latency_proxy
                + self.preference["balance"] * balance_penalty
            )
        else:
            reward = -1.0

        self.total_reward += reward
        self.total_energy_proxy += energy_proxy
        self.total_latency_proxy += latency_proxy
        self.total_balance_penalty += balance_penalty

        terminated = self.pods_arrived >= self.max_pods

        if not terminated:
            self._generate_pod()

        return (
            self._get_obs(),
            float(reward),
            terminated,
            False,
            self._get_info(),
        )

    def _get_info(self):
        return {
            "pods_arrived": self.pods_arrived,
            "pods_scheduled": self.pods_scheduled,
            "pods_unscheduled": self.pods_unscheduled,
            "success_rate": (
                self.pods_scheduled / max(self.pods_arrived, 1)
            ),
            "cpu_usage": self.cpu_usage.copy(),
            "mem_usage": self.mem_usage.copy(),
            "pod_count": self.pod_count.copy(),
            "energy_proxy": self.total_energy_proxy,
            "latency_proxy": self.total_latency_proxy,
            "balance_penalty": self.total_balance_penalty,
            "total_reward": self.total_reward,
            "preference": self.preference.copy(),
        }

    def render(self):
        print("CPU utilization:", self.cpu_usage)
        print("Memory utilization:", self.mem_usage)
        print("Scheduled:", self.pods_scheduled)
        print("Unscheduled:", self.pods_unscheduled)
