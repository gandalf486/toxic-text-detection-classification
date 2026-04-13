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

STAGE1_MODEL="models/tier1_minilm_logic.joblib"
# STAGE2_MODEL="results/checkpoint-6693"
STAGE2_MODEL="models/rejected_models/only_toxic_dataset_distilRoberta/checkpoint-5841"
THRESHOLD=0.3
SWEEP=false

# Parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    --threshold) THRESHOLD="$2"; shift 2 ;;
    --stage2)    STAGE2_MODEL="$2"; shift 2 ;;
    --sweep)     SWEEP=true; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   Text Moderation — Evaluation                   ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
echo "  Stage-1: $STAGE1_MODEL"
echo "  Stage-2: $STAGE2_MODEL"
echo "  Threshold: $THRESHOLD"
echo ""

if [ "$SWEEP" = true ]; then
  echo "━━━  Threshold Sweep  ━━━"
  python src/evaluate.py \
    --stage1_model "$STAGE1_MODEL" \
    --stage2_model "$STAGE2_MODEL" \
    --sweep
else
  echo "━━━  Single Threshold Evaluation  ━━━"
  python src/evaluate.py \
    --stage1_model  "$STAGE1_MODEL" \
    --stage2_model  "$STAGE2_MODEL" \
    --threshold     "$THRESHOLD"
fi
