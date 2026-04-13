"""
download_models.py
------------------
Downloads and validates the pre-trained model weights needed to run inference
WITHOUT retraining from scratch.

What this fetches:
  1. sentence-transformers/all-MiniLM-L6-v2   (Stage-1 encoder — HuggingFace Hub)
  2. distilroberta-base                        (Stage-2 base weights — HuggingFace Hub)

The fine-tuned Stage-2 checkpoint (models/only_toxic_dataset_distilRoberta.tar.gz) and the Stage-1
logistic regression head (models/tier1_minilm_logic.joblib) must be included
in the submission archive or downloaded separately as documented in the README.

Run:
    python models/download_models.py
"""

import os
import sys


def download_hf_models():
    """Pre-cache both HuggingFace base models to ~/.cache/huggingface/."""
    try:
        from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
    except ImportError:
        print("ERROR: transformers not installed. Run:  pip install -r requirements.txt")
        sys.exit(1)

    models = [
        ("sentence-transformers/all-MiniLM-L6-v2",  AutoTokenizer, AutoModel),
        ("distilroberta-base",                        AutoTokenizer, AutoModelForSequenceClassification),
    ]

    for model_name, tok_cls, model_cls in models:
        print(f"\n📥 Downloading {model_name} …")
        tok_cls.from_pretrained(model_name)
        if model_cls == AutoModelForSequenceClassification:
            model_cls.from_pretrained(model_name, num_labels=4)
        else:
            model_cls.from_pretrained(model_name)
        print(f"   ✅ {model_name} cached.")


def check_local_artifacts():
    """
    Verify that fine-tuned / trained artefacts exist in expected locations.
    These are NOT downloaded automatically — they must come from the submission archive.
    """
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    required = {
        "Stage-1 head (LR)": os.path.join(base, "models", "tier1_minilm_logic.joblib"),
        "Stage-2 checkpoint": os.path.join(base, "results", "checkpoint-6693"),
    }

    all_ok = True
    print("\n🔍 Checking local artefacts …")
    for name, path in required.items():
        exists = os.path.exists(path)
        status = "✅" if exists else "❌ MISSING"
        print(f"  {status}  {name}: {path}")
        if not exists:
            all_ok = False

    if not all_ok:
        print(
            "\n⚠️  Some artefacts are missing. "
            "Copy them from the submission archive or retrain using:\n"
            "    python src/train_stage1.py\n"
            "    python src/train_stage2.py\n"
        )
    else:
        print("\n✅ All artefacts present. You can run inference immediately.")

    return all_ok


if __name__ == "__main__":
    download_hf_models()
    check_local_artifacts()
