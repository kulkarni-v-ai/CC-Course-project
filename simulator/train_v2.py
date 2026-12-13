import os
import sys
import time

from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2

TOTAL_TIMESTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
N_ENVS = 8
MODEL_PATH = "rl/models/" + os.environ.get(
    "MODEL_NAME", "intentsched_ppo_v2")
os.makedirs("rl/models", exist_ok=True)

ENERGY_REWARD = os.environ.get("ENERGY_REWARD", "marginal")
env = make_vec_env(
    lambda: IntentSchedEnvV2(energy_reward=ENERGY_REWARD),
    n_envs=N_ENVS, seed=0)
print("Energy reward mode:", ENERGY_REWARD)

model = MaskablePPO(
    "MlpPolicy", env,
    learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=float(os.environ.get("ENT_COEF", "0.01")),
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1, device="cpu", seed=0, tensorboard_log="rl/logs",
)

start = time.time()
model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True,
            tb_log_name="ppo_v2")
model.save(MODEL_PATH)
print(f"Saved {MODEL_PATH}.zip in {(time.time() - start) / 60:.1f} min")
env.close()
