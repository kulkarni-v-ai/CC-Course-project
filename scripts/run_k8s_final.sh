#!/usr/bin/env bash
# FINAL controlled Kubernetes benchmark on kind (optimised scheduler:
# watch cache + direct inference). Same workload per seed for every config.
# Steering of the final policy (v24_bc) is through the validated cap.
# No LLM in the loop (raw validated preferences) -> isolates scheduling.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD"
NS=intentsched-demo
PODS=${PODS:-120}
SEEDS=${SEEDS:-"1000 1001 1002 1003 1004"}
OUTDIR=results/k8s_final
V24=rl/models/intentsched_ppo_v24_bc.zip
V22=rl/models/intentsched_ppo_v22.zip
mkdir -p "$OUTDIR"

E_CAP='{"mode":"energy_priority","weights":{"energy":0.9,"latency":0.05,"balance":0.05},"max_node_utilization":0.75,"rule_strength":"soft","rationale":"final benchmark: energy intent"}'
L_CAP='{"mode":"latency_priority","weights":{"energy":0.05,"latency":0.9,"balance":0.05},"max_node_utilization":0.60,"rule_strength":"soft","rationale":"final benchmark: latency intent"}'
B_CAP='{"mode":"balanced","weights":{"energy":0.34,"latency":0.33,"balance":0.33},"max_node_utilization":0.75,"rule_strength":"soft","rationale":"final benchmark: heuristic with cap"}'
B_NOCAP='{"mode":"balanced","weights":{"energy":0.34,"latency":0.33,"balance":0.33},"rationale":"final benchmark: heuristic"}'
E_NOCAP='{"mode":"energy_priority","weights":{"energy":0.9,"latency":0.05,"balance":0.05},"rationale":"final benchmark: original v22"}'

placed() { [ -f "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }

run_one() {   # name policy model pref_json seed
  local name=$1 policy=$2 model=$3 pref=$4 seed=$5
  local log=$OUTDIR/${name}_s${seed}.csv out=$OUTDIR/${name}_s${seed}.out
  echo "== $name | seed $seed | $(date +%H:%M:%S)"
  kubectl delete pods -n "$NS" --all --grace-period=0 --force >/dev/null 2>&1
  kubectl wait --for=delete pod --all -n "$NS" --timeout=90s >/dev/null 2>&1
  rm -f "$log" "$out"
  local res
  res=$(python intent-engine/intent_cli.py --raw-json "$pref" | tail -1)
  echo "   $res"
  if ! echo "$res" | grep -q "ACCEPTED"; then
    echo "   !! preference not accepted -> skipping $name seed $seed"
    return
  fi
  python -u kubernetes/scheduler-plugin/intentsched_scheduler.py \
    --policy "$policy" --model "$model" --state cache --infer direct \
    --log "$log" > "$out" 2>&1 &
  local sp=$!
  for i in $(seq 1 180); do
    grep -q "scheduler started" "$out" 2>/dev/null && break; sleep 1
  done
  python kubernetes/workloads/submit_workload.py --seed "$seed" \
    --pods "$PODS" --rate 1 --prefix b > /dev/null 2>&1
  for i in $(seq 1 240); do
    [ "$(placed "$log")" -ge "$PODS" ] && break; sleep 1
  done
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  echo "   placed $(placed "$log")/$PODS"
}

pkill -f intentsched_scheduler.py 2>/dev/null
START=$(date +%s)
for seed in $SEEDS; do
  run_one ppo_energy     ppo          "$V24" "$E_CAP"   "$seed"
  run_one ppo_latency    ppo          "$V24" "$L_CAP"   "$seed"
  run_one bestfit_cap    best_fit     "$V24" "$B_CAP"   "$seed"
  run_one bestfit        best_fit     "$V24" "$B_NOCAP" "$seed"
  run_one least_loaded   least_loaded "$V24" "$B_NOCAP" "$seed"
  run_one ppo_v22_energy ppo          "$V22" "$E_NOCAP" "$seed"
done
kubectl delete pods -n "$NS" --all --wait=false >/dev/null 2>&1
echo "Total time: $(( ($(date +%s) - START) / 60 )) min"
python scripts/analyze_k8s_final.py