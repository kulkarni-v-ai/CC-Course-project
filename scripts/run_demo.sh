#!/usr/bin/env bash
# One-command IntentSched live demo: energy intent -> switch to latency
# intent after SWITCH_AT placements -> analysis.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
set -a; [ -f .env ] && source .env; set +a
export PYTHONPATH="$PWD"

NS=intentsched-demo
LOG=results/k8s_demo.csv
OUT=results/k8s_demo_scheduler.txt
PODS=${PODS:-120}
SWITCH_AT=${SWITCH_AT:-60}
PROVIDER=${PROVIDER:-groq}
PREF=intent-engine/state/current_preference.json

current_mode() { python -c "import json;print(json.load(open('$PREF'))['mode'])"; }
placed() { [ -f "$LOG" ] && echo $(( $(wc -l < "$LOG") - 1 )) || echo 0; }

echo "== 1. Cleaning namespace $NS"
kubectl delete pods -n "$NS" --all --grace-period=0 --force >/dev/null 2>&1
kubectl wait --for=delete pod --all -n "$NS" --timeout=90s >/dev/null 2>&1
echo "   pods remaining: $(kubectl get pods -n "$NS" --no-headers 2>/dev/null | wc -l)"
rm -f "$LOG" results/k8s_demo.png "$OUT"

echo "== 2. Energy intent ($PROVIDER)"
python intent-engine/intent_cli.py --provider "$PROVIDER" \
  "Night shift, traffic is low. Minimise power consumption." | tail -1
MODE=$(current_mode)
if [ "$MODE" != "energy_priority" ]; then
  echo "ABORT: current mode is '$MODE', expected energy_priority"; exit 1
fi

echo "== 3. Starting scheduler (waiting for model to load)"
python -u kubernetes/scheduler-plugin/intentsched_scheduler.py \
  --policy ppo --log "$LOG" > "$OUT" 2>&1 &
SCHED_PID=$!
touch "$OUT"; tail -n +1 -F "$OUT" 2>/dev/null &
TAIL_PID=$!
trap 'kill $SCHED_PID $TAIL_PID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  grep -q "scheduler started" "$OUT" 2>/dev/null && break
  sleep 1
done
grep -q "scheduler started" "$OUT" || { echo "ABORT: scheduler did not start"; exit 1; }

echo "== 4. Submitting $PODS pods at 1/s"
python kubernetes/workloads/submit_workload.py --seed 1000 --pods "$PODS" \
  --rate 1 --prefix demo > results/k8s_demo_submit.txt 2>&1 &
SUB_PID=$!

echo "== 5. Waiting for $SWITCH_AT placements under the energy intent"
until [ "$(placed)" -ge "$SWITCH_AT" ]; do sleep 1; done

echo "== 6. Switching to latency intent ($PROVIDER)"
python intent-engine/intent_cli.py --provider "$PROVIDER" \
  "Flash sale just started! Keep 95% of requests under 200 ms and never overload any node." | tail -1
echo "   mode now: $(current_mode)"

wait $SUB_PID
echo "== 7. All pods submitted; waiting for the remaining placements"
for i in $(seq 1 120); do
  [ "$(placed)" -ge "$PODS" ] && break
  sleep 1
done
sleep 2
kill $SCHED_PID $TAIL_PID 2>/dev/null
trap - EXIT

echo "== 8. Analysis"
python scripts/analyze_k8s.py "$LOG"