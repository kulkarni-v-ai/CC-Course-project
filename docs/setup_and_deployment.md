# Setup and Deployment Notes

This repository contains several experimental iterations, model checkpoints, simulator code, Kubernetes plugin code, manifests, and benchmark outputs. The exact command sequence can differ between experiments.

## Environment

The development/evaluation environment previously used:
- WSL Ubuntu
- Python virtual environment
- Docker Desktop with WSL integration
- Kind and kubectl for local Kubernetes integration
- PyTorch for learned policies/scorer

Versions and exact dependencies should be captured from the current repository before claiming a fully reproducible setup.

## Before running

1. Clone the repository.
2. Inspect the current branch and README/docs.
3. Review the relevant script and configuration for the experiment you intend to run.
4. Create and activate a Python virtual environment.
5. Install dependencies from the repository's dependency files, if present.
6. Confirm Docker, kubectl, and Kind are installed for Kubernetes integration tests.
7. Select the correct model checkpoint, workload, policy, and preference configuration.

## Simulator versus Kind

Run simulator experiments separately from Kind integration tests. Simulator results measure behavior under the project's model; Kind tests validate plugin integration and placement flow.

Do not interpret a successful Kind run as a physical power or application latency measurement.

## Safety

Do not apply manifests to a shared or production Kubernetes cluster without reviewing their namespace, scheduler configuration, permissions, resource requests, and cleanup behavior. Use a local disposable Kind cluster for development.
