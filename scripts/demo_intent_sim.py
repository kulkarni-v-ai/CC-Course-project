"""Run PPO v2.2 in the simulator with the CURRENT validated preference."""
import json

import numpy as np
from sb3_contrib import MaskablePPO

from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2
from simulator.workload_v2 import generate_workload_v2

cfg = json.load(open("intent-engine/state/current_preference.json"))
w = [cfg["weights"]["energy"], cfg["weights"]["latency"],
     cfg["weights"]["balance"]]
model = MaskablePPO.load("rl/models/intentsched_ppo_v22.zip", device="cpu")
env = IntentSchedEnvV2()

res = []
for seed in range(1000, 1005):
    obs, info = env.reset(options={"workload": generate_workload_v2(seed),
                                   "preference": w})
    done = False
    while not done:
        a, _ = model.predict(obs, action_masks=env.action_masks(),
                             deterministic=True)
        obs, _, done, _, info = env.step(int(a))
    res.append(info)

print(f"Preference v{cfg['version']} ({cfg['mode']}): {w}")
for k in ["energy_total", "mean_awake_nodes", "mean_latency_factor",
          "slo_violation_rate"]:
    v = np.array([r[k] for r in res])
    print(f"  {k:<22} {v.mean():8.2f} ± {v.std(ddof=1):.2f}")