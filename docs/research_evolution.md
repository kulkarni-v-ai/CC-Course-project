# Research Evolution and Design Lessons

## Iteration 1 — Preference-conditioned PPO

A single PPO policy was trained across different preference weights, aiming to learn a preference-conditioned trade-off between energy, latency, and balance.

**Observed issue:** the policy did not consistently respond to preference changes as intended.

## Iteration 2 — Greedy comparison

A one-step greedy baseline scored feasible candidates under the same immediate reward and selected the best one.

**Finding:** greedy outperformed the PPO implementation in energy across the tested preference settings and captured more of its reward.

**Interpretation:** this showed that the PPO training/configuration was underperforming the simple baseline. It is not evidence that all RL schedulers are inferior.

## Iteration 3 — PPO with utilization cap

The v2.3 approach included utilization-cap conditions in some training episodes.

**Observed issue:** preference steering was inverted or unreliable, so this approach was not retained as the final steering mechanism.

## Iteration 4 — Behavior cloning

The v2.4-BC model was trained from approximately 40,000 greedy decisions.

**Finding:** it matched greedy behavior, but preference sensitivity largely disappeared.

**Reasoning:** behavior cloning reproduces its expert labels. If the expert's decisions change little with preference weights, the cloned policy has little preference response to learn.

## Iteration 5 — Explicit utilization-cap steering

Instead of expecting a learned policy to discover a reliable latency constraint, the project derived a cap from the simulator's utilization/latency relationship and enforced it through an action mask.

This gives predictable control, but the energy trade-off remains: a cap can distribute work across more nodes, reducing modeled congestion while increasing active-node energy proxy.

## Iteration 6 — Shared scalable scorer

The final scorer evaluates each candidate node using a shared feature representation. It was trained in simulator cluster sizes from 5 to 30 nodes and evaluated at an unseen size of 50 nodes.

The approach avoids a fixed-width cluster observation and reduces decision time relative to full greedy evaluation in the reported 50-node benchmark.

## Research framing

The defensible story is:

- empirical evaluation of preference-conditioned PPO against greedy;
- a behavior-cloning result that exposes weak preference sensitivity in expert decisions;
- explicit SLO-derived constraint steering;
- candidate-wise learned scoring intended to scale across cluster widths;
- separation of slow natural-language configuration from the fast scheduling loop.

Do not frame the project as “PPO beats greedy” or “the learned policy is best on every metric.”
