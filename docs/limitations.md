# Limitations and Responsible Claims

- Energy values are proxies from a simulator model, not measured server power.
- Latency is a utilization-derived slowdown proxy, not end-to-end application latency.
- Kind worker nodes share the same physical host; the integration tests do not establish real multi-node energy behavior.
- PPO preference steering was unreliable in the tested versions.
- Behavior cloning matched greedy decisions but did not retain strong preference sensitivity.
- Baselines lead on individual metrics: Best-Fit has lower reported energy and Least-Loaded has lower reported latency than the scorer in the cited 50-node results.
- A utilization cap can reduce modeled congestion but may increase energy by activating or spreading work across more nodes.
- Generalization to 50 simulator nodes is evidence from the reported experiment, not a guarantee for arbitrary cluster sizes, workload distributions, or hardware.
- The prototype requires further reliability, security, operational, and physical-cluster testing before production use.

Recommended wording:
- “lower modeled energy proxy” rather than “uses less electricity”
- “modeled latency factor” rather than “application latency”
- “Kind integration test” rather than “production Kubernetes deployment”
- “scorer offers a trade-off” rather than “scorer beats all baselines”
