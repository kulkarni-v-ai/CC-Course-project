# IntentSched

### Intent-Driven, SLO-Constrained Kubernetes Pod Scheduling

IntentSched is a Cloud Computing course project and research prototype exploring how high-level operator scheduling preferences can be translated into bounded configuration and enforced by a fast, deterministic Kubernetes scheduling loop.

Operators express goals such as energy efficiency, low latency, or workload balance in natural language or structured JSON. An intent engine translates and validates those preferences against strict schema bounds, writing versioned preference state atomically with an audit trail. A separate out-of-cluster Kubernetes scheduler plugin reads that preference state, applies Kubernetes feasibility predicates and an explicit utilization-cap action mask, ranks eligible worker nodes with a size-independent learned scorer (or baseline heuristics), and binds Pods via the Kubernetes API.

> **Research prototype, not a production-ready Kubernetes scheduler.** Energy and latency values in the simulator and Kind logs are model-based proxies, not measurements of physical server power or end-to-end application latency. Kubernetes integration tests ran in local Kind clusters whose worker nodes share a single host machine.

---

## Key Design Idea: Decoupled Slow & Fast Loops

Kubernetes scheduling places Pods on feasible nodes under tight latency budgets. IntentSched separates **policy translation** from **per-Pod placement**:

- **Slow path (Intent / Configuration):** Translates operator intent (via rule-based parser, Groq API, or local Ollama), enforces strict schema and bound validation (`MIN_W = 0.05`, `MAX_W = 0.90`, `max_node_utilization` in `[0.50, 0.95]`, `extra="forbid"`), and updates preference state atomically with an audit log.
- **Fast path (Pod Scheduling):** Evaluates live Pod/node predicates (`Ready`, taints/tolerations, `nodeSelector`, virtual resource fit), applies an explicit utilization-cap action mask, scores allowed candidate nodes, and binds the Pod while tracking assumed placements locally to avoid watch-cache race conditions.

The LLM is **never** in the per-Pod scheduling loop and cannot nominate specific nodes or bypass feasibility constraints.

---

## Architecture

```text
Operator intent (NL / JSON)
      │
      ▼
Intent engine (intent-engine/intent_cli.py + llm_adapter.py)
      │  [rule | groq | ollama]
      ▼
Schema & policy validation (intent-engine/schema.py)
      │  bounds, weight normalization, reject unknown fields
      ▼
Atomic state + audit log (intent-engine/state/)
      │
      │  (asynchronous config read via mtime polling)
      ▼
Kubernetes scheduler plugin (kubernetes/scheduler-plugin/intentsched_scheduler.py)
      ├─► Informer watch cache + local assumed-pod tracking
      ├─► Kubernetes feasibility predicates & virtual resource fit
      ├─► Explicit utilization-cap action mask (L <= 1 / (1 - rho))
      └─► Candidate node scoring (NodeScorer / PPO / Best-Fit / Least-Loaded)
      │
      ▼
Select highest-scoring allowed node & bind Pod via Kubernetes API
```

For deeper architectural details, see [docs/architecture.md](docs/architecture.md) and [docs/scheduling_algorithm.md](docs/scheduling_algorithm.md).

---

## Scheduling Algorithm & Utilization Cap

For each pending Pod with `spec.schedulerName: intentsched`, the scheduler:

1. Filters worker nodes using Kubernetes predicates (`Ready`, `unschedulable`, taints/tolerations, `nodeSelector`) and virtual capacity fit (`2000m` CPU, `4096Mi` memory per Kind worker).
2. Enforces the utilization cap $\rho_{\max}$ (from validated operator intent) as an action mask. Using the simulator's M/M/1-style congestion proxy:

$$L = \frac{1}{1 - \rho}$$

a target modeled slowdown bound of $L \le 4$ corresponds to:

$$\frac{1}{1 - \rho} \le 4 \quad \Longrightarrow \quad \rho \le 0.75$$

Under `soft` rule strength, if no feasible node satisfies the cap, the mask relaxes gracefully to the base feasibility cap (`0.95`) rather than leaving Pods indefinitely pending; under `hard` strength, the Pod stays pending until capacity frees up.

3. Scores each remaining candidate node using the shared size-independent `NodeScorer` MLP (`scripts/scalable_policy.py`, checkpoint `rl/models/node_scorer.pt`) over **12 per-candidate features**:
   - **Node state (3):** CPU utilization, memory utilization, awake/active indicator
   - **Incoming Pod (3):** CPU request, memory request, duration
   - **Operator preferences (3):** energy weight $w_E$, latency weight $w_L$, balance weight $w_B$
   - **Cluster context (3):** mean CPU utilization, CPU utilization std. dev., fraction of nodes awake
4. Selects the highest-scoring allowed node and issues a Kubernetes `Binding` object.

Because `NodeScorer` evaluates each candidate independently with cluster-level summary statistics, the same trained weights generalize across arbitrary cluster sizes without retraining.

---

## Experimental Results

### 1. 50-Node Simulator Scalability (Unseen Cluster Size)

`NodeScorer` was trained on simulator cluster sizes of 5, 10, 20, and 30 nodes (training seeds `10000+`) and evaluated on held-out seeds `1000–1004` across 5, 10, 20, and an unseen size of **50 nodes** (energy intent `(0.8, 0.1, 0.1)`, soft utilization cap `0.75` for all policies except Least-Loaded; source: [`results/scalable_eval_50.csv`](results/scalable_eval_50.csv)):

| Policy | Mean Energy Proxy | Mean Latency Factor | Success | Mean Decision Time |
|---|---:|---:|---:|---:|
| **IntentSched Scorer (`node_scorer.pt`)** | 39,982 | 2.673 | 100% | **0.165 ms** |
| Greedy (same immediate reward) | 39,854 | 2.657 | 100% | 196.86 ms |
| Best-Fit (cap 0.75) | 38,641 | 3.401 | 100% | 0.021 ms |
| Least-Loaded (no cap) | 72,057 | 1.518 | 100% | 0.013 ms |

- The learned scorer tracks the Greedy reward closely while cutting per-decision CPU inference latency from **196.86 ms** to **0.165 ms** (~1,192× faster in this single-threaded benchmark).
- Best-Fit achieves slightly lower modeled energy, while Least-Loaded achieves the lowest modeled latency factor by spreading Pods across ~49.4 of 50 nodes. IntentSched provides a configurable, fast trade-off rather than dominating every individual axis.

### 2. Kind Kubernetes Cluster Validation (5-Worker & 10-Worker)

All Kubernetes integration benchmarks ran against local Kind clusters using `intentsched_scheduler.py` with watch-cache state (`--state cache`) and direct PyTorch inference (`--infer direct`).

**5-worker Kind cluster** (120 Pods/run, seeds `1000–1004`; source: [`results/k8s_final/summary.csv`](results/k8s_final/summary.csv)):

| Configuration | Mean Awake Nodes | Modeled Power | Mean Latency Factor | >4× Violations | Mean Decision / Bind |
|---|---:|---:|---:|---:|---:|
| `ppo_energy` (v2.4-BC, cap 0.75) | 2.61 | 2.143 | 2.236 | **0.0%** | 7.74 ms / 23.58 ms |
| `ppo_latency` (v2.4-BC, cap 0.60) | 3.20 | 2.505 | 1.784 | **0.0%** | 7.42 ms / 23.41 ms |
| `bestfit_cap` (cap 0.75) | 2.51 | 2.086 | 2.761 | **0.0%** | 6.33 ms / 23.25 ms |
| `bestfit` (no cap) | 1.98 | 1.761 | 10.178 | 65.5% | 6.61 ms / 23.36 ms |
| `least_loaded` (no cap) | 4.92 | 3.558 | 1.503 | **0.0%** | 6.52 ms / 24.07 ms |
| `ppo_v22_energy` (v2.2, no cap) | 2.45 | 2.046 | 5.761 | 36.5% | 7.62 ms / 23.08 ms |

**10-worker Kind cluster** (240 Pods/run, seeds `1000–1002`; source: [`results/k8s_scale10/summary.csv`](results/k8s_scale10/summary.csv)):

| Configuration | Mean Awake Nodes | Modeled Power | Mean Latency Factor | >4× Violations | Mean Decision / Bind |
|---|---:|---:|---:|---:|---:|
| `scorer_energy` (`node_scorer.pt`, cap 0.75) | 4.73 | 3.984 | 2.380 | **0.0%** | 5.57 ms / 19.95 ms |
| `scorer_latency` (`node_scorer.pt`, cap 0.60) | 7.82 | 5.874 | 1.526 | **0.0%** | 5.40 ms / 19.65 ms |
| `bestfit_cap` (cap 0.75) | 4.66 | 3.944 | 2.968 | **0.0%** | 4.32 ms / 20.16 ms |
| `least_loaded` (no cap) | 9.81 | 7.095 | 1.491 | **0.0%** | 5.24 ms / 20.54 ms |

On the 10-worker cluster, `scorer_energy` reduced modeled power by **~43.9%** compared to `least_loaded` (`3.984` vs `7.095`) while maintaining **0.0%** violations above the 4× latency proxy bound.

<p align="center">
  <img src="results/k8s_final/k8s_final.png" alt="5-worker Kind benchmark results" width="48%" />
  <img src="results/k8s_scale10/k8s_final.png" alt="10-worker Kind benchmark results" width="48%" />
</p>

### 3. Scheduler Decision-Latency Optimization

Replacing per-decision Kubernetes API `LIST` calls (`--state api`) with a watch-based informer cache + local assumed-pod tracking (`--state cache`) reduced mean state-fetch time from **71.12 ms** to **0.20 ms** in the A/B benchmark (`results/latency_ab/`), lowering total scheduling decision time from **76.46 ms** (`legacy`) to **7.37–9.55 ms**.

---

## Research Evolution Summary

IntentSched evolved through six documented iterations (detailed in [docs/research_evolution.md](docs/research_evolution.md)):

1. **Preference-conditioned PPO (v2.2):** Trained a single MaskablePPO policy across random preference vectors; preference steering was inconsistent.
2. **Greedy ablation:** One-step greedy evaluation on the same immediate reward outperformed PPO v2.2 on energy across tested weights, pinpointing an optimization gap.
3. **PPO with utilization-cap episodes (v2.3):** Training with cap episodes still showed inverted/unreliable preference steering.
4. **Behavior cloning (v2.4-BC):** Cloning 40,000 greedy decisions matched greedy performance, but revealed that the expert decisions themselves varied only weakly with preference weights.
5. **Explicit utilization-cap steering:** Moved latency protection from soft preference weights into an explicit, schema-validated utilization cap derived from $L = 1/(1 - \rho)$.
6. **Size-independent shared `NodeScorer`:** Replaced fixed-width cluster observations (`3N + 6`) with a candidate-wise 12-feature MLP trained on 5–30 nodes and evaluated up to 50 nodes in simulation and 10 workers in Kind.

---

## Quick Start & Usage

### Prerequisites

- Python 3.10+ with `numpy`, `torch`, `pydantic`, `requests`, `gymnasium`, `stable-baselines3`, `sb3-contrib`, `kubernetes`, `matplotlib`
- For Kubernetes tests: `docker`, `kubectl`, and `kind` (tested in WSL Ubuntu with Docker Desktop)
- Optional for LLM intent translation: `GROQ_API_KEY` (for `--provider groq`) or local [Ollama](https://ollama.com/) (`--provider ollama`)

Run all commands from the repository root with `PYTHONPATH=.` (or `export PYTHONPATH="$PWD"`).

### 1. Verify Simulator Environment

```bash
PYTHONPATH=. python tests/test_env_v2.py
```

### 2. Translate & Validate Operator Intent

```bash
# Offline keyword baseline (no API key needed)
python intent-engine/intent_cli.py --provider rule "Save energy overnight."

# Groq LLM provider (requires GROQ_API_KEY in environment or .env)
python intent-engine/intent_cli.py --provider groq \
  "Keep 95% of requests under 200 ms and never overload any node."

# Direct schema/policy validation test
python intent-engine/intent_cli.py --raw-json \
  '{"mode":"energy_priority","weights":{"energy":0.8,"latency":0.1,"balance":0.1},"max_node_utilization":0.75}'
```

Validated preferences are written atomically to `intent-engine/state/current_preference.json` and logged to `intent-engine/state/audit_log.jsonl`.

### 3. Train & Evaluate the Scalable Node Scorer (Simulator)

```bash
# Train size-independent NodeScorer on cluster sizes 5, 10, 20, 30 -> rl/models/node_scorer.pt
PYTHONPATH=. python -u scripts/train_scalable.py

# Evaluate across cluster sizes 5, 10, 20, 50 on held-out seeds 1000-1004 -> results/scalable_eval.csv
PYTHONPATH=. python -u scripts/eval_scalable.py
```

### 4. Run on a Local Kind Kubernetes Cluster

```bash
# Create a 5-worker or 10-worker Kind cluster
kind create cluster --config kubernetes/kind/kind-5workers.yaml
# or: kind create cluster --config kubernetes/kind/kind-10workers.yaml

# Start the IntentSched out-of-cluster scheduler
PYTHONPATH=. python -u kubernetes/scheduler-plugin/intentsched_scheduler.py \
  --policy scorer --model rl/models/node_scorer.pt --state cache --infer direct

# In another terminal, submit a reproducible workload (namespace: intentsched-demo)
PYTHONPATH=. python kubernetes/workloads/submit_workload.py --seed 1000 --pods 120 --rate 1
```

End-to-end automated benchmark scripts:

```bash
bash scripts/run_k8s_final.sh   # 5-worker benchmark (120 Pods/run, seeds 1000-1004)
bash scripts/run_k8s_scale.sh   # 10-worker benchmark (240 Pods/run, seeds 1000-1002)
bash scripts/run_demo.sh        # Live demo switching from energy -> latency intent mid-run
bash scripts/latency_ab.sh      # Decision latency A/B comparison (api vs cache vs direct)
```

> **Safety note:** Do not run these manifests or workload scripts against a shared or production Kubernetes cluster. Always use a disposable local Kind cluster. See [docs/setup_and_deployment.md](docs/setup_and_deployment.md).

### 5. Launch the IntentSched Cloud Console (Web GUI)

A light-themed web console (`dashboards/`) provides an interactive control plane over the simulator, `node_scorer.pt`, intent translator/validator, benchmark explorer, and Kind cluster status:

```bash
# Requires: fastapi, uvicorn, python-dotenv, torch, numpy, pydantic, requests
python -m uvicorn dashboards.app:app --host 127.0.0.1 --port 8501
# Then open http://127.0.0.1:8501
```

Capabilities:
- **Live Monitoring:** Real-time Pod placement stream (`node_scorer.pt` + active `current_preference.json`) and Kind log replay (`results/k8s_demo.csv`, `k8s_scale10`, `k8s_final`), with 6 sparkline KPIs, interactive hover-crosshair time-series charts, per-node circular CPU gauges, decision-latency breakdown, and live Pod event log.
- **How It Works:** Interactive 7-stage pipeline walkthrough, live 12-feature `NodeScorer` decision inspector showing mask rejections and per-node logits, interactive $L = 1/(1-\rho)$ cap curve, and live kubeconfig cluster check.
- **Simulator Lab:** Run 5–50 node episodes (`scorer`, `best_fit`, `least_loaded`, `greedy`), scrub node placements, and compare policies with an interactive Pareto trade-off scatter plot.
- **Benchmarks & Analytics:** Interactive 5→50 node scaling charts, 5/10-worker Kind summaries, scheduler latency A/B breakdown, Groq vs. Rule intent benchmark table, and saved figures.
- **Groq AI Cloud Copilot:** Docked chatbot backed by Groq (`GROQ_API_KEY` / `GROQ_MODEL`) for monitoring Q&A, architecture explanations, and natural-language policy updates with Pydantic schema validation and live cluster sync.

---

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Decoupled slow/fast paths, components, and runtime boundaries |
| [docs/scheduling_algorithm.md](docs/scheduling_algorithm.md) | Feasibility filtering, utilization-cap mask, and 12-feature candidate scoring |
| [docs/research_evolution.md](docs/research_evolution.md) | Progression from PPO v2.2 through greedy ablation, BC, caps, and `NodeScorer` |
| [docs/experimental_methodology.md](docs/experimental_methodology.md) | Simulator vs. Kind tracks, metric definitions, and reproducibility checklist |
| [docs/setup_and_deployment.md](docs/setup_and_deployment.md) | Environment notes, Kind setup guidance, and cluster safety |
| [docs/limitations.md](docs/limitations.md) | Modeling assumptions, proxy caveats, and responsible claim boundaries |

---

## Repository Layout

| Path | Purpose |
|---|---|
| [`intent-engine/`](intent-engine/) | Pydantic schema (`schema.py`), CLI (`intent_cli.py`), LLM/rule adapters (`llm_adapter.py`), preference state & audit log |
| [`dashboards/`](dashboards/) | Light cloud-themed FastAPI + web console (`app.py`, `sim_core.py`, `static/`) |
| [`kubernetes/scheduler-plugin/`](kubernetes/scheduler-plugin/) | Out-of-cluster Python scheduler (`intentsched_scheduler.py`) with watch cache & direct inference |
| [`kubernetes/kind/`](kubernetes/kind/) | Kind cluster configs (`kind-cluster.yaml`, `kind-5workers.yaml`, `kind-10workers.yaml`) |
| [`kubernetes/workloads/`](kubernetes/workloads/) | Reproducible Pod workload submitter (`submit_workload.py`) |
| [`simulator/`](simulator/) | Gymnasium environments (`intentsched_env.py`, `intentsched_env_v2.py`) and workload generators |
| [`rl/models/`](rl/models/) | Saved checkpoints (`node_scorer.pt`, `intentsched_ppo_v2.zip`–`v24_bc.zip`) |
| [`scripts/`](scripts/) | Training, scalability evaluation, Kind benchmark runners, and plotting/analysis scripts |
| [`results/`](results/) | CSV summaries, scheduler logs, and PNG plots from simulator and Kind runs |
| [`tests/`](tests/) | Environment sanity check (`test_env_v2.py`) |
| [`docs/`](docs/) | Architecture, methodology, evolution, setup, and limitations documentation |

---

## Limitations

- **Proxy metrics:** Energy and latency values are simulator/model proxies (`P_idle + (P_max - P_idle) * cpu` and `1 / (1 - rho)`), not physical watt-meter readings or real application tail latencies.
- **Single-host Kind cluster:** All Kind worker containers share one physical host; Kind experiments validate Kubernetes scheduling integration and relative placement behavior rather than physical multi-node power savings.
- **Baseline trade-offs:** Best-Fit achieves lower modeled energy on some workloads (at higher modeled congestion without a cap), and Least-Loaded achieves lower modeled latency by keeping nearly all nodes active.
- **Prototype scope:** Requires security hardening, leader election/HA, real cluster telemetry, and physical-cluster evaluation before any production use.

---

## License

No license is currently declared in this repository. Add an explicit license file (e.g., MIT or Apache-2.0) before distributing or presenting this project as open source.
