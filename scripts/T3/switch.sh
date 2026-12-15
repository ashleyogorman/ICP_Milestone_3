#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
date -u +"switch started %Y-%m-%dT%H:%M:%SZ"
kubectl set env deployment/ocr VARIANT=tesseract-fast-runs-corrected ENHANCEMENT=flatten-denoise
kubectl rollout status deployment/ocr
date -u +"switch finished %Y-%m-%dT%H:%M:%SZ"
