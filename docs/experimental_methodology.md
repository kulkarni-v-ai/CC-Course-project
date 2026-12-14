# Experimental Methodology

## Evaluation tracks

The project has two distinct evaluation tracks:

1. **Simulator experiments:** compare policies under a controlled model, with repeatable workloads and seeds.
2. **Kind integration experiments:** verify scheduler-plugin integration, Pod placement, and operational flow in a local Kubernetes cluster.

These tracks answer different questions and should not be conflated.

## Simulator metrics

- **Success rate:** fraction of workload placements completed successfully.
- **Energy proxy:** normalized modeled energy measure based on active-node behavior and CPU utilization; not physical wattage.
- **Latency factor/proxy:** utilization-derived slowdown, including the M/M/1-style relationship \(L=1/(1-\rho)\).
- **Balance penalty:** dispersion in weighted CPU/memory utilization.
- **Decision time:** policy evaluation time under the benchmark's measurement setup; do not assume it includes Kubernetes API or network time.

## 50-node evaluation

Reported mean across seeds 1000–1004:

| Policy | Energy proxy | Latency factor | Success | Decision time |
|---|---:|---:|---:|---:|
| Scorer | 39,981 | 2.673 | 100% | 0.165 ms |
| Greedy | 39,854 | 2.657 | 100% | 196.86 ms |
| Best-Fit | 38,641 | 3.401 | 100% | 0.022 ms |
| Least-Loaded | 72,057 | 1.517 | 100% | 0.013 ms |

The scorer is close to greedy in the reported energy and latency proxies, while much faster than greedy in decision time. Best-Fit and Least-Loaded each lead on a different metric, so the scorer is a compromise rather than a universal winner.

## Kind integration

Reported tests used 5-worker and 10-worker Kind clusters, with benchmark workloads of 120 Pods. Reported runs placed all 120 Pods successfully. The final cap-enabled configuration avoided placements beyond its modeled latency bound.

Kind nodes share one host. This is integration validation, not a multi-server physical energy experiment.

## Reproducibility checklist

Report:
- commit hash
- model checkpoint
- seed and workload configuration
- simulator and dependency versions
- cluster configuration and Kind version
- policy name and preference weights
- utilization-cap state and value
- metric definitions
- timing scope and measurement hardware
