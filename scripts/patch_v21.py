from pathlib import Path

env = Path("simulator/envs/intentsched_env_v2.py")
s = env.read_text()
old_sig = "duration_range=(20, 60), render_mode=None):"
assert old_sig in s, "signature not found"
s = s.replace(old_sig,
    "duration_range=(20, 60), render_mode=None,\n"
    "                 energy_reward=\"marginal\"):", 1)
old_rm = "        self.render_mode = render_mode\n"
assert old_rm in s
s = s.replace(old_rm, old_rm +
    "        if energy_reward not in (\"marginal\", \"cluster\"):\n"
    "            raise ValueError(\"energy_reward must be marginal|cluster\")\n"
    "        self.energy_reward = energy_reward\n", 1)
old_w = "            w = self.preference\n"
assert old_w in s
s = s.replace(old_w,
    "            if self.energy_reward == \"cluster\":\n"
    "                # Aligned with the energy_total metric: power of the\n"
    "                # whole cluster after this decision, normalized to [0,1].\n"
    "                energy_cost = self._cluster_power() / (\n"
    "                    self.num_nodes * P_MAX)\n" + old_w, 1)
env.write_text(s)

tr = Path("simulator/train_v2.py")
t = tr.read_text()
old_env = "env = make_vec_env(lambda: IntentSchedEnvV2(), n_envs=N_ENVS, seed=0)"
assert old_env in t
t = t.replace(old_env,
    "ENERGY_REWARD = os.environ.get(\"ENERGY_REWARD\", \"marginal\")\n"
    "env = make_vec_env(\n"
    "    lambda: IntentSchedEnvV2(energy_reward=ENERGY_REWARD),\n"
    "    n_envs=N_ENVS, seed=0)\n"
    "print(\"Energy reward mode:\", ENERGY_REWARD)", 1)
old_mp = "MODEL_PATH = \"rl/models/intentsched_ppo_v2\""
assert old_mp in t
t = t.replace(old_mp,
    "MODEL_PATH = \"rl/models/\" + os.environ.get(\n"
    "    \"MODEL_NAME\", \"intentsched_ppo_v2\")", 1)
tr.write_text(t)

ev = Path("scripts/evaluate_v2.py")
e = ev.read_text()
old_csv = "OUT_CSV = \"results/v2_eval.csv\""
assert old_csv in e
e = e.replace(old_csv,
    "OUT_CSV = \"results/v2_eval_\" + os.path.basename(\n"
    "    MODEL_PATH).replace(\".zip\", \"\") + \".csv\"", 1)
ev.write_text(e)
print("Patched env, train and evaluate scripts OK")
