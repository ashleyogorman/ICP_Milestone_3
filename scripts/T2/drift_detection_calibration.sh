#!/bin/bash

set -e
cd "$(dirname "$0")/../.."

echo "== T2 20 min live drift detection, calibration run"

echo "== Configuring tesseract-fast-runs to 2 replicas, 1 core"
python3 scripts/scale_ocr.py -v tesseract-fast-runs -r 2 -c 1 -m 1

echo "== (Central): $(TZ=America/Chicago date '+%Y-%m-%d %H:%M:%S') -- Running load generator at steady 1 card/s (no Poisson distribution)"

(sleep $((10 + 600)); echo; echo ">>> (Central): $(TZ=America/Chicago date '+%Y-%m-%d %H:%M:%S') -- Switching to L3 degradation"; echo) &
reminder=$!

docker exec icp bash -c "cd /icp-milestone-3 && PYTHONPATH=.:service python3 loadgenerator/load_generator.py --rate 1 --steady --duration 1200 --drift-after 600 --name 10_clean_10_degrade_calibration" | tee results/T2_drift_detection/10_clean_10_degrade_calibration_summary.json

kill $reminder 2>/dev/null || true

echo "== End (Central): $(TZ=America/Chicago date '+%Y-%m-%d %H:%M:%S')"

echo "== Scoring"
docker exec -w /icp-milestone-3 -e PYTHONPATH=. icp python3 scripts/T2/score_run.py 10_clean_10_degrade_calibration

echo "== Done"