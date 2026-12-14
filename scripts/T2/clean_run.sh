#!/bin/bash

set -e
cd "$(dirname "$0")/../.."

echo "== T2 20 min clean run"

echo "== Configuring tesseract-fast-runs to 2 replicas, 1 core"
python3 scripts/scale_ocr.py -v tesseract-fast-runs -r 2 -c 1 -m 1

echo "== (Central): $(TZ=America/Chicago date '+%Y-%m-%d %H:%M:%S') -- Running load generator at steady 1 card/s (no Poisson distribution)"

docker exec icp bash -c "cd /icp-milestone-3 && PYTHONPATH=.:service python3 loadgenerator/load_generator.py --rate 1 --steady --duration 1200 --name clean_run" | tee results/T2_drift_detection/clean_run_summary.json

echo "== End (Central): $(TZ=America/Chicago date '+%Y-%m-%d %H:%M:%S')"

echo "== Scoring"
docker exec -w /icp-milestone-3 -e PYTHONPATH=. icp python3 scripts/T2/score_run.py clean_run
 
echo "== Done"