import numpy as np
from gymnasium.utils.env_checker import check_env
from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2
from simulator.workload_v2 import generate_workload_v2

env = IntentSchedEnvV2()
check_env(env, skip_render_check=True)
print("Gymnasium check: OK")

wl = generate_workload_v2(42)
for name, rule in [("spread", "least"), ("pack", "best")]:
    obs, info = env.reset(options={"workload": wl,
                                   "preference": [1/3, 1/3, 1/3]})
    done = False
    while not done:
        mask = env.action_masks()
        load = 0.7 * env.cpu_usage + 0.3 * env.mem_usage
        cand = np.where(mask)[0]
        if rule == "least":
            a = cand[np.argmin(load[cand])]
        else:
            a = cand[np.argmax(load[cand])]
        obs, r, done, _, info = env.step(a)
        assert obs.shape == (21,)
    print(f"{name:6s} success={info['success_rate']:.1f}%  "
          f"energy={info['energy_total']:.1f}  "
          f"awake={info['mean_awake_nodes']:.2f}  "
          f"latency={info['mean_latency_factor']:.2f}  "
          f"slo_viol={info['slo_violation_rate']:.1f}%")
