#!/usr/bin/env bash
# Controlled Kubernetes benchmark on kind: same workload per seed,
# four scheduler configurations, one run each. No LLM (raw preferences).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD"
NS=intentsched-demo
PODS=${PODS:-120}
SEEDS=${SEEDS:-"1000 1001"}
OUTDIR=results/k8s_bench
mkdir -p "$OUTDIR"

ENERGY='{"mode":"energy_priority","weights":{"energy":0.9,"latency":0.05,"balance":0.05},"rationale":"benchmark"}'
LATENCY='{"mode":"latency_priority","weights":{"energy":0.05,"latency":0.9,"balance":0.05},"rationale":"benchmark"}'
BALANCED='{"mode":"balanced","weights":{"energy":0.34,"latency":0.33,"balance":0.33},"rationale":"benchmark"}'

placed() { [ -f "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }

run_one() {   # name policy pref_json seed
  local name=$1 policy=$2 pref=$3 seed=$4
  local log=$OUTDIR/${name}_s${seed}.csv out=$OUTDIR/${name}_s${seed}.out
  echo "== $name | seed $seed | $(date +%H:%M:%S)"
  kubectl delete pods -n "$NS" --all --grace-period=0 --force >/dev/null 2>&1
  kubectl wait --for=delete pod --all -n "$NS" --timeout=90s >/dev/null 2>&1
  rm -f "$log" "$out"
  python intent-engine/intent_cli.py --raw-json "$pref" | tail -1
  python -u kubernetes/scheduler-plugin/intentsched_scheduler.py \
    --policy "$policy" --log "$log" > "$out" 2>&1 &
  local sp=$!
  for i in $(seq 1 180); do
    grep -q "scheduler started" "$out" 2>/dev/null && break; sleep 1
  done
  python kubernetes/workloads/submit_workload.py --seed "$seed" \
    --pods "$PODS" --rate 1 --prefix b > /dev/null 2>&1
  for i in $(seq 1 120); do
    [ "$(placed "$log")" -ge "$PODS" ] && break; sleep 1
  done
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  echo "   placed $(placed "$log")/$PODS"
}

pkill -f intentsched_scheduler.py 2>/dev/null
for seed in $SEEDS; do
  run_one ppo_energy   ppo          "$ENERGY"   "$seed"
  run_one ppo_latency  ppo          "$LATENCY"  "$seed"
  run_one least_loaded least_loaded "$BALANCED" "$seed"
  run_one best_fit     best_fit     "$BALANCED" "$seed"
done
python scripts/analyze_k8s_bench.py