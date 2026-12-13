#!/usr/bin/env bash
# Larger-cluster validation on kind (10 workers on one laptop).
# Load per worker is kept like the 5-worker runs: twice the arrival rate and
# twice the pod run time -> about twice as many pods running at once.
# Policies: size-independent scorer (cap 0.75 and 0.60), Best-Fit with
# cap 0.75, Least-Loaded. Same workloads for every configuration.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD"
NS=intentsched-demo
PODS=${PODS:-240}
RATE=${RATE:-2}
DURSCALE=${DURSCALE:-2}
SEEDS=${SEEDS:-"1000 1001 1002"}
OUTDIR=results/k8s_scale10
SCORER=rl/models/node_scorer.pt
mkdir -p "$OUTDIR"

E_CAP='{"mode":"energy_priority","weights":{"energy":0.9,"latency":0.05,"balance":0.05},"max_node_utilization":0.75,"rule_strength":"soft","rationale":"scale benchmark: energy intent"}'
L_CAP='{"mode":"latency_priority","weights":{"energy":0.05,"latency":0.9,"balance":0.05},"max_node_utilization":0.60,"rule_strength":"soft","rationale":"scale benchmark: latency intent"}'
B_CAP='{"mode":"balanced","weights":{"energy":0.34,"latency":0.33,"balance":0.33},"max_node_utilization":0.75,"rule_strength":"soft","rationale":"scale benchmark: heuristic with cap"}'
B_NOCAP='{"mode":"balanced","weights":{"energy":0.34,"latency":0.33,"balance":0.33},"rationale":"scale benchmark: heuristic"}'

placed() { [ -f "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }

run_one() {   # name policy pref_json seed
  local name=$1 policy=$2 pref=$3 seed=$4
  local log=$OUTDIR/${name}_s${seed}.csv out=$OUTDIR/${name}_s${seed}.out
  echo "== $name | seed $seed | $(date +%H:%M:%S)"
  kubectl delete pods -n "$NS" --all --grace-period=0 --force >/dev/null 2>&1
  kubectl wait --for=delete pod --all -n "$NS" --timeout=120s >/dev/null 2>&1
  rm -f "$log" "$out"
  local res
  res=$(python intent-engine/intent_cli.py --raw-json "$pref" | tail -1)
  echo "   $res"
  if ! echo "$res" | grep -q "ACCEPTED"; then
    echo "   !! preference not accepted -> skipping"; return
  fi
  python -u kubernetes/scheduler-plugin/intentsched_scheduler.py \
    --policy "$policy" --model "$SCORER" --state cache --infer direct \
    --log "$log" > "$out" 2>&1 &
  local sp=$!
  for i in $(seq 1 180); do
    grep -q "scheduler started" "$out" 2>/dev/null && break; sleep 1
  done
  python kubernetes/workloads/submit_workload.py --seed "$seed" \
    --pods "$PODS" --rate "$RATE" --dur-scale "$DURSCALE" --prefix s \
    > /dev/null 2>&1
  for i in $(seq 1 300); do
    [ "$(placed "$log")" -ge "$PODS" ] && break; sleep 1
  done
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  echo "   placed $(placed "$log")/$PODS"
}

pkill -f intentsched_scheduler.py 2>/dev/null
echo "workers: $(kubectl get nodes --no-headers | grep -vc control-plane)"
START=$(date +%s)
for seed in $SEEDS; do
  run_one scorer_energy  scorer       "$E_CAP"   "$seed"
  run_one scorer_latency scorer       "$L_CAP"   "$seed"
  run_one bestfit_cap    best_fit     "$B_CAP"   "$seed"
  run_one least_loaded   least_loaded "$B_NOCAP" "$seed"
done
kubectl delete pods -n "$NS" --all --wait=false >/dev/null 2>&1
echo "Total time: $(( ($(date +%s) - START) / 60 )) min"
K8S_DIR=$OUTDIR python scripts/analyze_k8s_final.py
