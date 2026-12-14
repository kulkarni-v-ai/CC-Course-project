# IntentSched Architecture

## Separation of intent and placement

IntentSched divides operation into two paths:

- **Intent/configuration path:** operator intent is parsed or optionally translated by an LLM adapter, checked against a schema and bounds, then written to preference state with audit information.
- **Pod scheduling path:** the Kubernetes scheduler plugin evaluates the pending Pod and candidate nodes, enforces feasibility and policy constraints, ranks allowed nodes, and binds the Pod.

The LLM does not choose a node for a particular Pod. Its output is bounded configuration, not direct scheduler actions.

## Components

### Intent engine
- Defines supported preferences and schema constraints.
- Accepts operator configuration through the CLI and optional LLM adapter.
- Validates values before applying them.
- Writes preference state atomically.
- Records changes in an audit log.

### Kubernetes scheduler plugin
- Watches or retrieves pending Pods and node state.
- Evaluates Kubernetes scheduling feasibility.
- Applies utilization cap as a candidate mask.
- Ranks feasible candidates using the selected policy.
- Binds the Pod through Kubernetes API.
- Accounts for watch-cache/update delay with local assumed placements.

### Simulator
Models Pod arrivals, resource requests, durations, placement feasibility, resource release, and scheduling policy outcomes. Energy and latency metrics are proxies and must be described as such.

### Learned scorer
Uses a shared candidate-node network. Each candidate is represented by node, Pod, preference, and cluster-context features. The scorer produces a score for each candidate; the highest-scoring allowed candidate is selected.

## Scheduling sequence

1. Receive a pending Pod.
2. Read scheduler state and current bounded preferences.
3. Build candidate nodes.
4. Apply resource and Kubernetes feasibility checks.
5. Apply utilization-cap mask if enabled.
6. Score allowed candidates.
7. Choose the best allowed node.
8. Bind the Pod.
9. Update local scheduling assumptions/state while waiting for watch-cache confirmation.

## Design boundary

The intent/LLM path is not in the per-Pod decision loop. The scheduler remains responsible for feasibility and binding. Intent can influence ranking and constraints but cannot bypass the allowed-node mask.
