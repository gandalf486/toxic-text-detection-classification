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

# ── Config ───────────────────────────────────────────────────────────────────
DATA_DIR="."
MODEL_DIR="models"
RESULTS_DIR="results"
STAGE1_THRESHOLD=0.3
STAGE2_EPOCHS=3
STAGE2_BATCH=16

SKIP_DATA=false
for arg in "$@"; do
  [[ "$arg" == "--skip_data" ]] && SKIP_DATA=true
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   Text Moderation — Full Training Pipeline       ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── Step 0: Pre-cache HuggingFace base models ────────────────────────────────
echo "━━━  Step 0: Pre-caching HuggingFace models  ━━━"
python models/download_models.py
echo ""

# ── Step 1: Build datasets ───────────────────────────────────────────────────
if [ "$SKIP_DATA" = false ]; then
  echo "━━━  Step 1: Building tier1 / tier2 datasets  ━━━"
  python src/data_pipeline.py \
    --output_dir "$DATA_DIR" \
    --jigsaw_path  "$DATA_DIR/jigsaw_train.csv" \
    --safe_csv     "$DATA_DIR/safe_df.csv" \
    --suicide_path "$DATA_DIR/suicide_data.csv" \
    --unsafe_path  "$DATA_DIR/unsafe_dataset.csv"
  echo ""
else
  echo "━━━  Step 1: SKIPPED (--skip_data)  ━━━"
fi

# ── Step 2: Train Stage 1 ────────────────────────────────────────────────────
echo "━━━  Step 2: Training Stage-1 (MiniLM + LogReg)  ━━━"
mkdir -p "$MODEL_DIR"
python src/train_stage1.py \
  --data_path  "$DATA_DIR/tier1_dataset.csv" \
  --output_dir "$MODEL_DIR" \
  --threshold  "$STAGE1_THRESHOLD"
echo ""

# ── Step 3: Train Stage 2 ────────────────────────────────────────────────────
echo "━━━  Step 3: Training Stage-2 (DistilRoBERTa)  ━━━"
mkdir -p "$RESULTS_DIR"
python src/train_stage2.py \
  --data_path  "$DATA_DIR/tier2_dataset.csv" \
  --output_dir "$RESULTS_DIR" \
  --epochs     "$STAGE2_EPOCHS" \
  --batch_size "$STAGE2_BATCH"
echo ""

echo "╔══════════════════════════════════════════════════╗"
echo "║   Training complete!                             ║"
echo "║   Stage-1 model : models/tier1_minilm_logic.joblib  ║"
echo "║   Stage-2 model : models/only_toxic_dataset_distilRoberta.tar.gz-<best>     ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
echo "Next step — run evaluation:"
echo "  bash scripts/run_evaluation.sh"
