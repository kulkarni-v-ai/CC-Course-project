from pathlib import Path

env = Path("simulator/envs/intentsched_env_v2.py")
s = env.read_text()
old_check = 'if energy_reward not in ("marginal", "cluster"):'
assert old_check in s, "validation line not found"
s = s.replace(old_check,
    'if energy_reward not in ("marginal", "cluster", "hybrid"):', 1)
s = s.replace('"energy_reward must be marginal|cluster"',
              '"energy_reward must be marginal|cluster|hybrid"', 1)
old_block = (
    '            if self.energy_reward == "cluster":\n'
    '                # Aligned with the energy_total metric: power of the\n'
    '                # whole cluster after this decision, normalized to [0,1].\n'
    '                energy_cost = self._cluster_power() / (\n'
    '                    self.num_nodes * P_MAX)\n')
assert old_block in s, "cluster block not found"
new_block = (
    '            cluster_cost = self._cluster_power() / (\n'
    '                self.num_nodes * P_MAX)\n'
    '            if self.energy_reward == "cluster":\n'
    '                # Aligned with the energy_total metric.\n'
    '                energy_cost = cluster_cost\n'
    '            elif self.energy_reward == "hybrid":\n'
    '                # Action-attributable wake cost + long-term cluster power.\n'
    '                energy_cost = 0.5 * energy_cost + 0.5 * cluster_cost\n')
s = s.replace(old_block, new_block, 1)
env.write_text(s)

tr = Path("simulator/train_v2.py")
t = tr.read_text()
assert "ent_coef=0.01" in t, "ent_coef not found"
t = t.replace("ent_coef=0.01",
              'ent_coef=float(os.environ.get("ENT_COEF", "0.01"))', 1)
tr.write_text(t)
print("Patched v2.2 OK")
