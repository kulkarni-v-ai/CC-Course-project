"""Train the size-independent node scorer by behaviour cloning from greedy,
on several cluster sizes. TRAINING seeds only (10000+); evaluation seeds
1000-1004 are never used here.

Load is kept per node: a cluster of N nodes gets 40*N pods and pod
durations scaled by N/5, so utilisation per node is similar at every size.

Usage (from the project folder):
  PYTHONPATH="$PWD" python -u scripts/train_scalable.py
Output: rl/models/node_scorer.pt
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch as th
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator.envs.intentsched_env_v2 import IntentSchedEnvV2  # noqa: E402
from simulator.workload_v2 import generate_workload_v2  # noqa: E402
from greedy_ablation import greedy_factory  # noqa: E402
from scalable_policy import NodeScorer, node_features  # noqa: E402

SIZES = {5: 40, 10: 24, 20: 12, 30: 6}     # cluster size -> episodes
CAP, P_CAP = 0.75, 0.5
SEED_BASE = 10_000
EPOCHS, BATCH, LR = 15, 512, 1e-3
OUT = "rl/models/node_scorer.pt"
th.set_num_threads(4)


def make(n, seed):
    pods = 40 * n
    dr = (int(20 * n / 5), int(60 * n / 5))
    wl = generate_workload_v2(seed, num_nodes=n, num_pods=pods,
                              duration_range=dr)
    env = IntentSchedEnvV2(num_nodes=n, num_pods=pods, duration_range=dr,
                           energy_reward="hybrid")
    return env, wl


def collect():
    rng = np.random.default_rng(0)
    greedy = greedy_factory(0)
    data = defaultdict(lambda: {"x": [], "m": [], "a": []})
    ep = 0
    t0 = time.time()
    for n, episodes in SIZES.items():
        for _ in range(episodes):
            env, wl = make(n, SEED_BASE + ep)
            ep += 1
            pref = rng.dirichlet([1.0, 1.0, 1.0]).astype(np.float32)
            obs, _ = env.reset(options={"workload": wl, "preference": pref})
            env.set_util_cap(CAP if rng.random() < P_CAP else None, False)
            done = False
            while not done:
                mask = env.action_masks().copy()
                a = greedy(env, obs)
                if mask.sum() > 1:                 # informative decisions
                    data[n]["x"].append(node_features(obs, n))
                    data[n]["m"].append(mask)
                    data[n]["a"].append(a)
                obs, _, term, trunc, _ = env.step(a)
                done = term or trunc
        print(f"  n={n:3d}: {episodes} episodes, {len(data[n]['a'])} "
              f"decisions ({time.time() - t0:.0f}s)", flush=True)
    return {n: (th.as_tensor(np.stack(d["x"])),
                th.as_tensor(np.stack(d["m"]).astype(bool)),
                th.as_tensor(np.array(d["a"])))
            for n, d in data.items()}


def split(tensors, frac=0.1, seed=0):
    x, m, a = tensors
    g = th.Generator().manual_seed(seed)
    idx = th.randperm(len(a), generator=g)
    k = int(len(a) * frac)
    va, tr = idx[:k], idx[k:]
    return (x[tr], m[tr], a[tr]), (x[va], m[va], a[va])


def accuracy(model, sets):
    out = {}
    with th.no_grad():
        for n, (x, m, a) in sets.items():
            logits = model(x).masked_fill(~m, -1e9)
            out[n] = (logits.argmax(1) == a).float().mean().item()
    return out


def main():
    os.makedirs("rl/models", exist_ok=True)
    print("[1/2] collecting greedy demonstrations")
    data = collect()
    train, val = {}, {}
    for n, t in data.items():
        train[n], val[n] = split(t)

    print("[2/2] behaviour cloning")
    model = NodeScorer()
    opt = th.optim.Adam(model.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        model.train()
        batches = []
        for n, (x, m, a) in train.items():
            perm = th.randperm(len(a))
            for i in range(0, len(a), BATCH):
                batches.append((n, perm[i:i + BATCH]))
        np.random.default_rng(epoch).shuffle(batches)
        total, count = 0.0, 0
        for n, idx in batches:
            x, m, a = train[n]
            logits = model(x[idx]).masked_fill(~m[idx], -1e9)
            loss = F.cross_entropy(logits, a[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            count += len(idx)
        model.eval()
        acc = accuracy(model, val)
        print(f"  epoch {epoch + 1:2d}: loss={total / count:.4f}  "
              "val imitation acc " +
              "  ".join(f"n={n}:{100 * v:.1f}%" for n, v in acc.items()),
              flush=True)
    th.save(model.state_dict(), OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
