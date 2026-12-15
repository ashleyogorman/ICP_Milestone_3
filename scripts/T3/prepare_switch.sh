#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
bash scripts/rebuild_service.sh
kubectl delete job upload-variants --ignore-not-found
kubectl apply -f k8s/upload-variants-job.yaml
kubectl wait --for=condition=complete job/upload-variants --timeout=600s
kubectl logs job/upload-variants | tail -3
