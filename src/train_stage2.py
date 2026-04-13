"""
train_stage2.py
---------------
Fine-tunes DistilRoBERTa as a 4-class text classifier.
Reads all hyperparameters and paths from config.yaml.

Run:
    python src/train_stage2.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.config_loader import CFG, resolve, summary as cfg_summary

STAGE2_LABELS = {0: "FLAG_ONLY", 1: "HOLD_HUMAN_REVIEW", 2: "BLOCK_ESCALATE", 3: "ROUTE_SAFETY"}


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = ((1 - pt) ** self.gamma) * ce_loss
        return loss.mean()


class FocalTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = FocalLoss(weight=class_weights)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average=None, labels=[0, 1, 2, 3])
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": acc,
        "f1_macro": float(f1.mean()),
        "recall_macro": float(recall.mean()),
        "route_recall": float(recall[3]),
    }


def train(data_path: str, output_dir: str, base_model: str, epochs: int, batch_size: int, lr: float):
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device: Apple MPS")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Device: CUDA")
    else:
        device = torch.device("cpu")
        print("Device: CPU")

    print(f"\n📂 Loading {data_path} …")
    df = pd.read_csv(data_path, compression="infer" if data_path.endswith(".gz") else None)
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)
    print(f"  Rows: {len(df):,}\n{df['label'].value_counts().to_string()}")

    train_df, val_df = train_test_split(df, test_size=0.1, stratify=df["label"], random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_dataset = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True))

    train_dataset = train_dataset.map(tokenize, batched=True)
    val_dataset = val_dataset.map(tokenize, batched=True)

    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    class_weights = torch.tensor([1.0, 1.2, 1.5, 3.0], dtype=torch.float32).to(device)

    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=4).to(device)

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="route_recall",
        greater_is_better=True,
        fp16=False,
    )

    trainer = FocalTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )

    print(f"\n🏋️  Training {base_model} for {epochs} epochs …")
    trainer.train()

    preds_output = trainer.predict(val_dataset)
    y_true = preds_output.label_ids
    y_pred = np.argmax(preds_output.predictions, axis=1)
    print("\n📊 Final Classification Report:")
    print(classification_report(y_true, y_pred, target_names=list(STAGE2_LABELS.values())))
    print(f"\n✅ Best checkpoint saved in: {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=None, help="config: data.tier2_csv")
    parser.add_argument("--output_dir", default=None, help="config: training.stage2_output_dir")
    args = parser.parse_args()

    print(cfg_summary())
    data_path = str(resolve(args.data_path or CFG.get("data.tier2_csv", "data/tier2_dataset.csv.gz")))
    output_dir = str(resolve(args.output_dir or CFG.get("training.stage2_output_dir", "results/")))
    base_model = CFG.get("training.stage2_base_model", "distilroberta-base")
    epochs = int(CFG.get("training.stage2_epochs", 3))
    batch_size = int(CFG.get("training.stage2_batch_size", 16))
    lr = float(CFG.get("training.stage2_learning_rate", 2e-5))

    train(data_path, output_dir, base_model, epochs, batch_size, lr)


if __name__ == "__main__":
    main()
