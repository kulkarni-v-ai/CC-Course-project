# IntentSched
### Intent-Driven, SLO-Constrained Kubernetes Pod Scheduling

IntentSched is a research and course-project prototype exploring how high-level scheduling preferences can be translated into bounded configuration and applied by a fast Kubernetes scheduling component.

The operator expresses preferences such as energy efficiency, latency, and workload balance. An intent-processing layer converts those preferences into a validated configuration. The scheduler then applies Kubernetes feasibility checks and policy constraints before ranking eligible nodes and binding a Pod.

> **Research prototype, not a production-ready Kubernetes scheduler.** Energy and latency values in the simulator are model-based proxies, not measurements of physical power consumption or application response time. Kubernetes integration tests ran in Kind, whose worker nodes share the underlying host.

## Why IntentSched?

Kubernetes scheduling is primarily concerned with placing Pods on feasible nodes. IntentSched investigates a complementary question:

**Can an operator express operational goals at a higher level, while keeping actual Pod placement in a deterministic, bounded, and fast scheduling path?**

The design separates two responsibilities:

- **Intent/configuration path (slower):** parse or translate operator intent into structured preferences; validate bounds; record changes.
- **Scheduling path (fast):** evaluate live Pod/node feasibility, apply constraints, score eligible nodes, and bind the Pod.

The LLM is not responsible for selecting a node for an individual Pod.

## Research questions and design goals

- Can energy, latency, and balance preferences be represented as bounded scheduler configuration?
- How well do preference-conditioned PPO policies compare with simple greedy scheduling?
- Does behavior cloning preserve preference steering when the expert policy's decisions are weakly preference-sensitive?
- Can an explicit utilization constraint provide predictable latency-oriented steering?
- Can a shared candidate-node scorer scale to cluster sizes not seen during training?

## Architecture

```text
Operator intent
      |
      v
Intent engine / optional LLM adapter
      |
      v
Schema validation + bounded preferences
      |
      v
Atomic preference state + audit log
      |
      | (configuration; outside per-Pod critical path)
      v
Kubernetes scheduler plugin
      |
      +--> Pod/node feasibility checks
      |
      +--> Utilization-cap action mask
      |
      +--> Candidate node scoring
      |       |
      |       +--> Scalable learned scorer / comparison policies
      |
      v
Select eligible node
      |
      v
Bind Pod through Kubernetes API
```

## Scheduling approach

For a pending Pod, the scheduler:

1. Identifies candidate nodes.
2. Applies Kubernetes feasibility requirements and resource constraints.
3. Computes the utilization-based cap and masks candidates that would violate it, when enabled.
4. Scores remaining candidates using the selected scheduling policy.
5. Selects the highest-scoring allowed node.
6. Binds the Pod and updates its local/watch-cache state to account for scheduling delays.

The final scalable scorer evaluates each candidate node independently using a shared feature-based model. This avoids a fixed-size observation tied to one cluster width.

### Scalable scorer inputs

The implementation uses 12 features:

1. Node CPU utilization
2. Node memory utilization
3. Node awake/active indicator
4. Incoming Pod CPU request
5. Incoming Pod memory request
6. Pod duration
7. Energy preference weight
8. Latency preference weight
9. Balance preference weight
10. Cluster mean CPU utilization
11. Cluster CPU-utilization standard deviation
12. Fraction of nodes awake

The scorer ranks candidates; it does not override feasibility or the utilization cap.

## Research evolution

The project evolved through several approaches:

1. **Preference-conditioned PPO (v2.2):** one policy was trained across varying preference weights with a hybrid reward.
2. **Greedy baseline:** candidate nodes were evaluated using the same immediate reward. Greedy outperformed the PPO implementation in energy across tested preference settings and captured more of the PPO reward. This exposed an optimization/performance gap in the PPO approach; it does not establish that reinforcement learning is inherently unsuitable.
3. **PPO with utilization-cap episodes (v2.3):** adding cap episodes did not produce reliable preference steering; the steering behavior was inverted.
4. **Behavior cloning (v2.4-BC):** the policy was trained on 40,000 greedy decisions. It matched the expert behavior but preference sensitivity largely disappeared because the expert's choices were themselves weakly affected by the preference weights.
5. **Utilization-cap steering:** a transparent constraint was introduced to provide predictable latency-oriented control independent of learned policy preference sensitivity.
6. **Shared scalable node scorer:** a candidate-wise neural scorer was trained over smaller cluster sizes and evaluated at larger, unseen sizes, including 50 nodes.

The project’s research value is in the measured comparisons, design lessons, and final hybrid architecture—not in claiming PPO beats greedy.

## Utilization cap and modeled latency

The simulator uses an M/M/1-style slowdown proxy:

\[
L = \frac{1}{1-\rho}
\]

where \(\rho\) represents utilization and \(L\) is a modeled latency/slowdown factor.

For a modeled bound of \(L \leq 4\):

\[
\frac{1}{1-\rho} \leq 4 \quad \Rightarrow \quad \rho \leq 0.75
\]

The cap is enforced as a candidate action mask. It can spread workload and reduce modeled congestion, but may activate additional nodes and increase energy use. This is a simulator-derived modeling constraint, not a real application latency guarantee.

## Selected 50-node simulator results

Mean results across seeds 1000–1004:

| Policy | Mean energy proxy | Mean latency factor | Success | Mean decision time |
|---|---:|---:|---:|---:|
| IntentSched scorer | 39,981 | 2.673 | 100% | 0.165 ms |
| Greedy | 39,854 | 2.657 | 100% | 196.86 ms |
| Best-Fit | 38,641 | 3.401 | 100% | 0.022 ms |
| Least-Loaded | 72,057 | 1.517 | 100% | 0.013 ms |

Interpretation:

- The learned scorer is close to greedy on the reported energy and latency proxies, with much lower decision time in this benchmark.
- Best-Fit has a lower energy proxy in this table.
- Least-Loaded has the lowest latency factor in this table.
- IntentSched should be described as a compromise/learned scoring approach, not as universally superior to every baseline.
- All listed policies report 100% success for this evaluation; success alone does not distinguish them.

Reported scorer decision time is approximately 1,190× lower than greedy in this 50-node evaluation. This comparison is benchmark-specific and should be reproduced under the same environment before generalizing.

## Kubernetes validation

The project includes Kind-based tests with 5-worker and 10-worker clusters and workloads of 120 Pods per benchmark run. Reported runs achieved all 120 placements, with around 40% lower modeled power than Least-Loaded in the referenced test and no placements beyond the configured modeled 4× latency bound when the cap was active.

Kind workers share the physical host. These tests validate integration behavior and scheduling flow; they are not a physical multi-server energy or latency evaluation.

## Repository areas

| Path | Purpose |
|---|---|
| `intent-engine/` | Intent schema, CLI, optional LLM adapter, preference state and audit |
| `kubernetes/scheduler-plugin/` | Kubernetes scheduling plugin and policy integration |
| `kubernetes/kind/` | Kind cluster configurations |
| `kubernetes/workloads/` | Test workload manifests |
| `simulator/` | Scheduling environment and workload simulation |
| `rl/models/` | Saved learned policy/scorer models |
| `scripts/` | Training, evaluation, experiments, and demo scripts |
| `results/` | Experiment outputs, benchmark tables, plots, and logs |
| `tests/` | Automated tests |

File names and commands may vary between experimental and final implementations. Consult the actual scripts and configuration files before running a command.

## Reproducibility

For reproducible evaluation, record:

- Git commit and model checkpoint
- Python and package versions
- Kubernetes/Kind versions and cluster configuration
- Workload generator settings and seed
- Scheduling policy and preference weights
- Whether the utilization cap is enabled and its threshold
- Metrics definitions and whether reported times include API/network overhead

The repository contains experiments and artifacts from multiple development iterations. Results should be tied to the corresponding script, model, configuration, and commit—not treated as one interchangeable benchmark.

## Limitations

- Energy is a simulator proxy; no physical server power measurements are reported here.
- Latency is modeled using a utilization-based slowdown approximation, not measured application latency.
- Kind worker nodes share one physical machine.
- PPO preference steering was not consistently successful in the tested versions.
- Greedy and heuristic baselines can outperform the scorer on individual metrics.
- The shared scorer's generalization is demonstrated by the reported simulator experiments; broader cluster and workload validation remains future work.
- The project is a research/course prototype and is not ready for production deployment without hardening, reliability testing, and operational evaluation.

## Course project

IntentSched is also submitted as a Kubernetes/cloud-computing course project. The repository includes implementation, simulator, integration experiments, and research documentation to support technical review and viva preparation.

## Citation

If referencing this work, please cite the project repository and its associated paper draft/presentation. Add complete author, institution, date, and publication metadata once finalized. A citation file should not be published with invented or incomplete bibliographic details.

## License

No license is declared in this documentation bundle. Choose and add a license explicitly before presenting the repository as open source.
