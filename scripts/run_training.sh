#!/usr/bin/env bash
# =============================================================================
# run_training.sh
# End-to-end training pipeline for the Text Moderation System.
#
# Prerequisites:
#   pip install -r requirements.txt
#   Raw data CSVs must exist in the project root (or adjust DATA_DIR below).
#
# Usage:
#   bash scripts/run_training.sh
#   bash scripts/run_training.sh --skip_data   # skip data build, CSVs already exist
# =============================================================================

set -e  # Exit on first error

SKIP_DATA=false
for arg in "$@"; do
  [[ "$arg" == "--skip_data" ]] && SKIP_DATA=true
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   Text Moderation — Full Training Pipeline       ║"
echo "╚══════════════════════════════════════════════════╝"
echo "Running exactly as dictated by config.yaml"
echo ""

# ── Step 0: Pre-cache HuggingFace base models ────────────────────────────────
echo "━━━  Step 0: Pre-caching HuggingFace models  ━━━"
python3 models/download_models.py
echo ""

# ── Step 1: Build datasets ───────────────────────────────────────────────────
if [ "$SKIP_DATA" = false ]; then
  echo "━━━  Step 1: Building tier1 / tier2 datasets  ━━━"
  python3 src/data_pipeline.py
  echo ""
else
  echo "━━━  Step 1: SKIPPED (--skip_data)  ━━━"
fi

# ── Step 2: Train Stage 1 ────────────────────────────────────────────────────
echo "━━━  Step 2: Training Stage-1 (MiniLM + LogReg)  ━━━"
python3 src/train_stage1.py
echo ""

# ── Step 3: Train Stage 2 ────────────────────────────────────────────────────
echo "━━━  Step 3: Training Stage-2 (DistilRoBERTa)  ━━━"
python3 src/train_stage2.py
echo ""

echo "╔══════════════════════════════════════════════════╗"
echo "║   Training complete!                             ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
echo "Next step — run evaluation:"
echo "  bash scripts/run_evaluation.sh"
