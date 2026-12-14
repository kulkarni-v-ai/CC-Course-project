# Scheduling Algorithm

## Candidate feasibility

The scheduler first constructs candidate nodes and checks whether the incoming Pod can be placed according to Kubernetes and project resource constraints. Policy ranking only occurs among eligible candidates.

## Utilization-cap action mask

When enabled, the cap excludes candidate placements that would push modeled utilization beyond the configured threshold. It is an explicit constraint, not a learned preference.

The simulator uses:

\[
L = \frac{1}{1-\rho}
\]

For a target modeled slowdown \(L \leq 4\), the derived threshold is \(\rho \leq 0.75\).

This derivation depends on the simulator's queueing-style approximation. It must not be presented as a guaranteed real-world application SLO.

## Candidate scoring

For each allowed node, the shared scorer receives 12 features:

- node CPU utilization
- node memory utilization
- awake/active indicator
- incoming Pod CPU request
- incoming Pod memory request
- Pod duration
- energy preference
- latency preference
- balance preference
- cluster mean CPU utilization
- cluster CPU utilization standard deviation
- fraction of nodes awake

The model returns a score per candidate. The scheduler selects the allowed node with the highest score.

## Role of intent

Preference weights condition the score/ranking objective. The intent engine validates and stores those weights. The LLM adapter can translate high-level wording into this bounded representation, but it cannot nominate a node or bypass feasibility.

## Runtime boundary

The per-Pod scheduling path uses scheduler state, feasibility, mask, scorer, and binding. Natural-language processing is kept outside that critical path.
