"""
train_stage1.py
---------------
Trains the Stage-1 binary gatekeeper: MiniLM-L6-v2 embeddings → Logistic Regression head.
Paths and thresholds are read from config.yaml (overridable via .env).

Run:
    python src/train_stage1.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

from src.config_loader import CFG, resolve, summary as cfg_summary


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def mean_pooling(model_output, attention_mask: torch.Tensor) -> torch.Tensor:
    token_embeddings = model_output[0]
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)


def get_embeddings(text_list: list, tokenizer, model, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i : i + batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model(**encoded)
        embeddings = mean_pooling(output, encoded["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().numpy())
    return np.vstack(all_embeddings)


def train(data_path: str, output_dir: str, threshold: float):
    device = get_device()
    print(f"Device: {device}")

    print(f"\n📂 Loading {data_path} …")
    df = pd.read_csv(data_path, compression="infer" if data_path.endswith(".gz") else None)
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)
    print(f"  Rows: {len(df):,}  |  Label distribution:\n{df['label'].value_counts().to_string()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].tolist(), df["label"].tolist(), test_size=0.2, random_state=42, stratify=df["label"]
    )

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"\n🔧 Loading encoder: {model_name} …")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device)

    print("🔢 Encoding train set …")
    X_train_vec = get_embeddings(X_train, tokenizer, encoder, device)
    print("🔢 Encoding test set …")
    X_test_vec = get_embeddings(X_test, tokenizer, encoder, device)

    print("\n🏋️  Training Logistic Regression head (class_weight=balanced) …")
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_train_vec, y_train)

    y_probs = clf.predict_proba(X_test_vec)[:, 1]
    y_pred_t = (y_probs >= threshold).astype(int)
    print(f"\n📊 Stage-1 Report (threshold={threshold}):")
    print(classification_report(y_test, y_pred_t, target_names=["SAFE", "UNSAFE"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_t))

    os.makedirs(output_dir, exist_ok=True)
    bundle = {"classifier": clf, "model_name": model_name, "threshold": threshold}
    
    # Extract filename from CFG.stage1_model if it has one, otherwise default
    out_path = str(resolve(CFG.stage1_model))
    # if out_path is just a dir, append the file name. Let's make sure it saves to the path in CFG.
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)
    
    joblib.dump(bundle, out_path)
    print(f"\n✅ Stage-1 model saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=None, help="config: data.tier1_csv")
    parser.add_argument("--output_path", default=None, help="config: stage1_model")
    parser.add_argument("--threshold", type=float, default=None, help="config: stage1_threshold")
    args = parser.parse_args()

    print(cfg_summary())
    data_path = str(resolve(args.data_path or CFG.get("data.tier1_csv", "data/tier1_dataset.csv.gz")))
    
    # For output_path, we usually just want to overwrite what is specified in CFG.stage1_model
    output_path = str(resolve(args.output_path or CFG.stage1_model))
    threshold = args.threshold if args.threshold is not None else float(CFG.stage1_threshold)

    train(data_path, os.path.dirname(output_path), threshold)


if __name__ == "__main__":
    main()
