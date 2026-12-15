#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
OUT=results/T3_respond_drift
mkdir -p $OUT

echo "== T3 drift run, switch by hand with scripts/T3/switch.sh when the alert fires"

echo "== Configuring tesseract-fast-runs to 2 replicas, 1 core"
python3 scripts/scale_ocr.py -v tesseract-fast-runs -r 2 -c 1 -m 1

echo "== Ensuring we are on deployed variant"
kubectl set env deployment/ocr ENHANCEMENT-
kubectl rollout status deployment/ocr

echo "== Start (UTC): $(date -u '+%Y-%m-%d %H:%M:%S')"
(sleep $((10 + 600)); echo; echo ">>> Switching to L3 degradation, watch for the alert"; echo) &
reminder=$!

if [ "$1" = "timed" ]; then
    (sleep $((10 + 600 + 100)); bash scripts/T3/switch.sh | tee $OUT/switch_times.txt) &
fi

docker exec icp bash -c "cd /icp-milestone-3 && PYTHONPATH=.:service python3 loadgenerator/load_generator.py --rate 1 --steady --duration 1200 --drift-after 600 --name t3_switch --out-dir $OUT" | tee $OUT/t3_switch_summary.json

kill $reminder 2>/dev/null || true
echo "== End (UTC): $(date -u '+%Y-%m-%d %H:%M:%S')"

echo "== Scoring"
docker exec -w /icp-milestone-3 -e PYTHONPATH=. icp python3 scripts/T3/score_run.py t3_switch $(date -d "$(grep finished $OUT/switch_times.txt | awk '{print $3}')" +%s)

echo "== Done"