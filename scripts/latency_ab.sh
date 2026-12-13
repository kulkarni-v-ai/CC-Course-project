#!/usr/bin/env bash
# A/B test of scheduler decision latency on kind (same model, same pref).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
NS=intentsched-demo
PODS=${PODS:-40}
mkdir -p results/latency_ab

run_cfg () {
  local name=$1 state=$2 infer=$3
  local log=results/latency_ab/${name}.csv
  echo "=== $name (state=$state infer=$infer) ==="
  kubectl delete pods --all -n "$NS" --wait=true >/dev/null 2>&1
  rm -f "$log"
  python -u kubernetes/scheduler-plugin/intentsched_scheduler.py \
      --policy ppo --state "$state" --infer "$infer" --log "$log" \
      > "results/latency_ab/${name}_stdout.txt" 2>&1 &
  local pid=$!
  for _ in $(seq 1 60); do
    grep -q "scheduler started" "results/latency_ab/${name}_stdout.txt" \
      2>/dev/null && break
    sleep 1
  done
  grep "self-check" "results/latency_ab/${name}_stdout.txt" || true
  python kubernetes/workloads/submit_workload.py --seed 1000 \
      --pods "$PODS" --scheduler intentsched --namespace "$NS" \
      --prefix "${name//_/-}" >/dev/null
  for _ in $(seq 1 300); do
    n=0; [ -f "$log" ] && n=$(( $(wc -l < "$log") - 1 ))
    [ "$n" -ge "$PODS" ] && break
    sleep 1
  done
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  echo "placed $n/$PODS"
}

run_cfg legacy     api   predict
run_cfg cache_only cache predict
run_cfg optimized  cache direct
kubectl delete pods --all -n "$NS" --wait=false >/dev/null 2>&1

python - <<'EOF'
import csv, numpy as np
print("\nDECISION LATENCY A/B (kind, ppo v24_bc, ms)")
print(f"{'config':<12}{'n':>4}{'mean':>9}{'p50':>9}{'p95':>9}{'max':>9}"
      f"{'state':>9}{'policy':>9}{'bind':>9}")
for name in ("legacy", "cache_only", "optimized"):
    r = list(csv.DictReader(open(f"results/latency_ab/{name}.csv")))
    d = np.array([float(x["decision_ms"]) for x in r])
    s = np.array([float(x["t_state_ms"]) for x in r])
    p = np.array([float(x["t_policy_ms"]) for x in r])
    b = np.array([float(x["bind_ms"]) for x in r])
    print(f"{name:<12}{len(r):>4}{d.mean():>9.2f}{np.percentile(d,50):>9.2f}"
          f"{np.percentile(d,95):>9.2f}{d.max():>9.2f}{s.mean():>9.2f}"
          f"{p.mean():>9.2f}{b.mean():>9.1f}")
EOF