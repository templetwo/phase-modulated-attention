#!/bin/bash
# Smoke test: 100 steps on synthetic data with tiny model
# Verifies the full pipeline: model init, forward, backward, checkpointing

set -e

cd "$(dirname "$0")/.."

echo "=== PMA Smoke Test ==="
echo "Running 100 training steps on synthetic data..."
echo ""

python training/train.py --smoke-test

echo ""
echo "=== Smoke test passed ==="
