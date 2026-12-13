"""Size-independent scheduling policy (Deep Sets style node scorer).

The SAME small MLP scores every node from
  [node cpu, node mem, node awake,
   pod cpu, pod mem, pod duration,
   w_E, w_L, w_B,
   cluster mean cpu, cluster cpu std, fraction of nodes awake]
and the policy picks the highest-scoring ALLOWED node (action mask).
Because the network sees one node at a time plus cluster summaries,
it works for any number of nodes.

Observation layout (IntentSchedEnvV2, N nodes): 3N node values, then pod
(cpu, mem, duration), then the 3 preference weights -> length 3N + 6.
Put this file in scripts/.
"""
import numpy as np
import torch as th
import torch.nn as nn

FEAT = 12


def node_features(obs, n):
    """obs (3n+6,) -> per-node feature matrix (n, FEAT)."""
    obs = np.asarray(obs, dtype=np.float32)
    nodes = obs[:3 * n].reshape(n, 3)
    pod = obs[3 * n:3 * n + 3]
    w = obs[3 * n + 3:3 * n + 6]
    glob = np.array([nodes[:, 0].mean(), nodes[:, 0].std(), nodes[:, 2].mean()],
                    dtype=np.float32)
    rest = np.concatenate([pod, w, glob])
    return np.concatenate([nodes, np.repeat(rest[None, :], n, axis=0)], axis=1)


class NodeScorer(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):            # (..., n, FEAT) -> (..., n)
        return self.net(x).squeeze(-1)


def load(path="rl/models/node_scorer.pt"):
    m = NodeScorer()
    m.load_state_dict(th.load(path, map_location="cpu"))
    m.eval()
    return m


def choose(model, obs, mask, n):
    """Highest-scoring allowed node. If nothing is allowed the env's mask
    holds only the rejection sentinel (index 0), which is returned."""
    x = th.as_tensor(node_features(obs, n))
    with th.inference_mode():
        s = model(x).numpy()
    s = np.where(mask, s, -np.inf)
    return int(np.argmax(s))
