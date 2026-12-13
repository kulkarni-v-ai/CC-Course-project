"""v2.4: greedy-initialised PPO.
1) Collect (obs, mask, action, reward) from the one-step greedy on TRAINING
   workloads (seeds 10000+; held-out 1000-1009 never used), Dirichlet
   preferences, soft cap 0.75 in 50% of episodes.
2) Behaviour cloning: actor <- greedy actions (masked log-likelihood),
   critic <- discounted Monte-Carlo returns (gamma 0.99).
3) PPO fine-tuning from that init (lr 1e-4, clip 0.1, ent 0).
Saves rl/models/intentsched_ppo_v24_bc.zip and intentsched_ppo_v24.zip
Usage: PYTHONPATH="$PWD" python scripts/train_bc_ppo.py [N_EP] [FT_STEPS]
"""
import os
import sys
import time

import numpy as np
import torch as th
import torch.nn.functional as F
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402
from greedy_ablation import greedy_factory  # noqa: E402

CAP, P_CAP, GAMMA = 0.75, 0.5, 0.99
SEED_BASE = 10_000                       # far from held-out 1000-1009
N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
FT_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
BC_EPOCHS, BC_BATCH = 15, 512


class CapTrainEnv(IntentSchedEnvV2):
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.set_util_cap(CAP if self.np_random.random() < P_CAP else None,
                          False)
        return obs, info


def collect():
    rng = np.random.default_rng(0)
    greedy = greedy_factory(0)
    O, M, A, R = [], [], [], []
    t0 = time.time()
    for ep in range(N_EP):
        wl = generate_workload_v2(SEED_BASE + ep)
        pref = rng.dirichlet([1.0, 1.0, 1.0]).astype(np.float32)
        env = IntentSchedEnvV2(energy_reward="hybrid")
        obs, _ = env.reset(options={"workload": wl, "preference": pref})
        env.set_util_cap(CAP if rng.random() < P_CAP else None, False)
        rews, done = [], False
        while not done:
            mask = env.action_masks().copy()
            a = greedy(env, obs)
            O.append(np.array(obs, dtype=np.float32))
            M.append(mask)
            A.append(a)
            obs, r, term, trunc, _ = env.step(a)
            rews.append(float(r))
            done = term or trunc
        g, rets = 0.0, []
        for r in reversed(rews):
            g = r + GAMMA * g
            rets.append(g)
        R.extend(reversed(rets))
        if (ep + 1) % 20 == 0:
            print(f"  collected {ep + 1}/{N_EP} episodes "
                  f"({len(A)} samples, {time.time() - t0:.0f}s)")
    return (np.stack(O), np.stack(M).astype(bool), np.array(A),
            np.array(R, dtype=np.float32))


def behaviour_clone(model, O, M, A, R):
    pol = model.policy
    pol.set_training_mode(True)
    opt = th.optim.Adam(pol.parameters(), lr=1e-3)
    obs_t, mask_t = th.as_tensor(O), th.as_tensor(M)
    act_t, ret_t = th.as_tensor(A), th.as_tensor(R)
    n = len(A)
    for epoch in range(BC_EPOCHS):
        perm = th.randperm(n)
        tot_bc = tot_v = correct = 0.0
        for i in range(0, n, BC_BATCH):
            idx = perm[i:i + BC_BATCH]
            dist = pol.get_distribution(obs_t[idx],
                                        action_masks=mask_t[idx])
            logp = dist.log_prob(act_t[idx])
            values = pol.predict_values(obs_t[idx]).flatten()
            bc_loss = -logp.mean()
            v_loss = F.mse_loss(values, ret_t[idx])
            loss = bc_loss + 0.5 * v_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            with th.no_grad():
                pred = dist.distribution.probs.argmax(dim=1)
                correct += (pred == act_t[idx]).sum().item()
            tot_bc += bc_loss.item() * len(idx)
            tot_v += v_loss.item() * len(idx)
        print(f"  BC epoch {epoch + 1:2d}: nll={tot_bc / n:.4f} "
              f"v_mse={tot_v / n:.2f} imitation_acc={100 * correct / n:.1f}%")
    pol.set_training_mode(False)


def main():
    os.makedirs("rl/models", exist_ok=True)
    print(f"[1/3] collecting greedy demonstrations ({N_EP} episodes)")
    O, M, A, R = collect()

    env = make_vec_env(lambda: CapTrainEnv(energy_reward="hybrid"),
                       n_envs=8, seed=0)
    model = MaskablePPO(
        "MlpPolicy", env,
        learning_rate=1e-4, n_steps=512, batch_size=256, n_epochs=10,
        gamma=GAMMA, gae_lambda=0.95, clip_range=0.1, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1, device="cpu", seed=0, tensorboard_log="rl/logs",
    )
    print(f"[2/3] behaviour cloning on {len(A)} samples")
    behaviour_clone(model, O, M, A, R)
    model.save("rl/models/intentsched_ppo_v24_bc")
    print("Saved rl/models/intentsched_ppo_v24_bc.zip")

    print(f"[3/3] PPO fine-tuning for {FT_STEPS} steps")
    t0 = time.time()
    model.learn(total_timesteps=FT_STEPS, progress_bar=True,
                tb_log_name="ppo_v24_ft")
    model.save("rl/models/intentsched_ppo_v24")
    print(f"Saved rl/models/intentsched_ppo_v24.zip "
          f"(fine-tune {(time.time() - t0) / 60:.1f} min)")
    env.close()


if __name__ == "__main__":
    main()