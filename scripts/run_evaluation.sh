#!/usr/bin/env bash
# =============================================================================
# run_evaluation.sh
# Runs system-level evaluation and the Stage-1 threshold sweep.
#
# Usage:
#   bash scripts/run_evaluation.sh
#   bash scripts/run_evaluation.sh --sweep          # threshold sweep only
#   bash scripts/run_evaluation.sh --threshold 0.4  # custom threshold
# =============================================================================

set -e

# Parse args for overrides
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threshold) EXTRA_ARGS="$EXTRA_ARGS --threshold $2"; shift 2 ;;
    --stage1)    EXTRA_ARGS="$EXTRA_ARGS --stage1 $2"; shift 2 ;;
    --stage2)    EXTRA_ARGS="$EXTRA_ARGS --stage2 $2"; shift 2 ;;
    --sweep)     EXTRA_ARGS="$EXTRA_ARGS --sweep"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   Text Moderation — Evaluation                   ║"
echo "╚══════════════════════════════════════════════════╝"
echo "Running evaluate.py (pulling defaults from config.yaml)"

python3 src/evaluate.py $EXTRA_ARGS
