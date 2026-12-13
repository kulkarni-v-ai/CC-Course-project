import os
import torch

from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from simulator.envs.intentsched_env import IntentSchedEnv


# ================= CONFIG =================
TOTAL_TIMESTEPS = 100_000
NUM_NODES = 3
MAX_PODS = 100

MODEL_DIR = "rl/models"
MODEL_PATH = f"{MODEL_DIR}/intentsched_ppo"

os.makedirs(MODEL_DIR, exist_ok=True)


# ================= ENVIRONMENT =================
def create_env():
    return IntentSchedEnv(
        num_nodes=NUM_NODES,
        max_pods=MAX_PODS,
        preference=None,
    )


env = make_vec_env(create_env, n_envs=1)


# ================= PPO TRAINING =================
device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("IntentSched PPO Training")
print("=" * 60)
print("Device:", device)
print("Nodes:", NUM_NODES)
print("Pods per episode:", MAX_PODS)
print("Timesteps:", TOTAL_TIMESTEPS)


model = MaskablePPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    verbose=1,
    device=device,
    tensorboard_log="rl/logs",
)

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    progress_bar=True,
)

model.save(MODEL_PATH)

print("=" * 60)
print("Training completed.")
print("Saved model:", MODEL_PATH)
print("=" * 60)

env.close()
