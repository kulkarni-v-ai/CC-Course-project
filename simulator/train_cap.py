"""v2.3: cap-aware training. Identical to v2.2 settings except that a
fraction P_CAP of episodes run with the SLO-derived soft cap (0.75) active
in the action mask. Observation space unchanged (21 features).
"""
import os
import sys
import time

from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2

CAP = 0.75
P_CAP = float(os.environ.get("P_CAP", "0.5"))
TOTAL_TIMESTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
MODEL_PATH = "rl/models/" + os.environ.get("MODEL_NAME",
                                           "intentsched_ppo_v23")
ENERGY_REWARD = os.environ.get("ENERGY_REWARD", "hybrid")
os.makedirs("rl/models", exist_ok=True)


class CapTrainEnv(IntentSchedEnvV2):
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.set_util_cap(CAP if self.np_random.random() < P_CAP else None,
                          False)
        return obs, info


env = make_vec_env(lambda: CapTrainEnv(energy_reward=ENERGY_REWARD),
                   n_envs=8, seed=0)
print(f"Energy reward: {ENERGY_REWARD} | P_CAP={P_CAP} | cap={CAP}")
model = MaskablePPO(
    "MlpPolicy", env,
    learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=float(os.environ.get("ENT_COEF", "0.0")),
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1, device="cpu", seed=0, tensorboard_log="rl/logs",
)
start = time.time()
model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True,
            tb_log_name="ppo_v23_cap")
model.save(MODEL_PATH)
print(f"Saved {MODEL_PATH}.zip in {(time.time() - start) / 60:.1f} min")
env.close()