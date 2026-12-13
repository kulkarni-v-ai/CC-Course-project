from pathlib import Path

p = Path("simulator/envs/intentsched_env_v2.py")
s = p.read_text()

old = "        self.t = 0\n"
assert s.count(old) == 1, "reset anchor"
s = s.replace(old, old +
    "        self.util_cap = None\n"
    "        self.util_cap_hard = False\n"
    "        self.cap_relaxations = 0\n", 1)

old = ("    def action_masks(self):\n"
       "        mask = self._feasible()\n")
assert old in s, "action_masks anchor"
s = s.replace(old,
    "    def set_util_cap(self, cap, hard=False):\n"
    "        \"\"\"Operator/controller utilization cap (mask rule).\"\"\"\n"
    "        self.util_cap = cap\n"
    "        self.util_cap_hard = hard\n\n"
    "    def action_masks(self):\n"
    "        mask, _ = self._allowed()\n", 1)

old = ("        feasible = self._feasible()\n"
       "        scheduled = bool(feasible[action])\n")
assert old in s, "step anchor"
s = s.replace(old,
    "        allowed, relaxed = self._allowed()\n"
    "        if relaxed:\n"
    "            self.cap_relaxations += 1\n"
    "        scheduled = bool(allowed[action])\n", 1)

old = "    def _feasible(self):\n"
assert old in s, "_feasible anchor"
s = s.replace(old,
    "    def _allowed(self):\n"
    "        \"\"\"Eq. (11): live feasibility, then cap. Hard cap never\n"
    "        relaxed; soft cap relaxed only if it leaves no node.\"\"\"\n"
    "        feasible = self._feasible()\n"
    "        if self.util_cap is None:\n"
    "            return feasible, False\n"
    "        pod_cpu, pod_mem, _ = self._current_pod()\n"
    "        under = (np.maximum(self.cpu_usage + pod_cpu,\n"
    "                            self.mem_usage + pod_mem)\n"
    "                 <= self.util_cap + EPS)\n"
    "        capped = feasible & under\n"
    "        if capped.any() or self.util_cap_hard:\n"
    "            return capped, False\n"
    "        return feasible, True\n\n" + old, 1)

old = '            "total_reward": self.total_reward,\n'
assert old in s, "info anchor"
s = s.replace(old, old +
    '            "cap_relaxations": self.cap_relaxations,\n', 1)

p.write_text(s)
print("Cap patch OK")
