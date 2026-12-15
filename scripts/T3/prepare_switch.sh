#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
bash scripts/rebuild_service.sh
