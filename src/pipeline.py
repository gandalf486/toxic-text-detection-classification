"""
pipeline.py
-----------
Core two-stage text moderation pipeline.
All paths and thresholds are read from config.yaml (overridable via .env).

Stage 1 — MiniLM-L6-v2 + Logistic Regression  →  SAFE / UNSAFE
Stage 2 — DistilRoBERTa (fine-tuned, 4-class)  →  FLAG / HOLD / BLOCK / ROUTE

Final taxonomy:
  0  SAFE              — no action
  1  FLAG_ONLY         — log only
  2  HOLD_HUMAN_REVIEW — human review queue
  3  BLOCK_ESCALATE    — immediate block
  4  ROUTE_SAFETY      — crisis / self-harm support routing
"""

import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.config_loader import CFG, resolve


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
FINAL_TAXONOMY = {
    0: "SAFE",
    1: "FLAG_ONLY",
    2: "HOLD_HUMAN_REVIEW",
    3: "BLOCK_ESCALATE",
    4: "ROUTE_SAFETY",
}


@dataclass
class ModerationResult:
    text: str
    label: int
    label_name: str
    stage1_prob: float
    stage1_passed: bool
    latency_ms: float


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class ModerationPipeline:
    """
    Two-stage text moderation pipeline.
    Configured via config.yaml; override individual paths via constructor args.

    Parameters
    ----------
    stage1_model_path : str | None  — overrides config.stage1_model
    stage2_model_path : str | None  — overrides config.stage2_model
    s1_threshold      : float | None — overrides config.stage1_threshold
    device            : str | None   — 'cpu'/'cuda'/'mps' or auto-detect
    """

    def __init__(
        self,
        stage1_model_path: Optional[str] = None,
        stage2_model_path: Optional[str] = None,
        s1_threshold: Optional[float] = None,
        device: Optional[str] = None,
    ):
        # Helper to avoid resolving HF hub names into local paths
        def _resolve_path(p_str: str) -> str:
            if p_str.startswith("models/") or p_str.startswith("results/") or p_str.startswith("data/"):
                return str(resolve(p_str))
            if os.path.exists(resolve(p_str)):
                return str(resolve(p_str))
            return p_str

        # Resolve paths: arg > config
        s1_path = stage1_model_path or _resolve_path(str(CFG.stage1_model))
        s2_path = stage2_model_path or _resolve_path(str(CFG.stage2_model))
        self.s1_threshold = s1_threshold if s1_threshold is not None else float(CFG.stage1_threshold)

        # Device
        if device:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        print(f"🔌 Pipeline device  : {self.device}")
        print(f"   Stage-1 model   : {s1_path}")
        print(f"   Stage-2 model   : {s2_path}")
        print(f"   S1 threshold    : {self.s1_threshold}")

        self._load_stage1(s1_path)
        self._load_stage2(s2_path)
        print("✅ Pipeline ready.\n")

    # ------------------------------------------------------------------
    def _load_stage1(self, path: str):
        bundle = joblib.load(path)
        self.s1_classifier = bundle["classifier"]
        
        # Monkey-patch for scikit-learn version mismatch (1.8 trained vs <1.8 running)
        if not hasattr(self.s1_classifier, "multi_class"):
            self.s1_classifier.multi_class = "ovr"

        self.s1_tokenizer = AutoTokenizer.from_pretrained(bundle["model_name"])
        self.s1_encoder = AutoModel.from_pretrained(bundle["model_name"]).to(self.device)
        self.s1_encoder.eval()

    def _load_stage2(self, path: str):
        import tarfile
        
        load_path = path

        if path.endswith(".tar.gz"):
            extract_dir = path[:-7] + "_extracted"
            if not os.path.exists(extract_dir):
                print(f"📦 Uncompressing model to {extract_dir} ...")
                os.makedirs(extract_dir, exist_ok=True)
                with tarfile.open(path, "r:gz") as tar:
                    tar.extractall(extract_dir)
            
            # Find the actual directory containing config.json inside the extracted folder
            found = False
            for root, dirs, files in os.walk(extract_dir):
                if "config.json" in files:
                    load_path = root
                    found = True
                    break
                    
            if not found:
                raise FileNotFoundError(f"Could not find config.json inside extracted directory: {extract_dir}")

        self.s2_tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
        self.s2_model = AutoModelForSequenceClassification.from_pretrained(load_path).to(self.device)
        self.s2_model.eval()

    # ------------------------------------------------------------------
    def _get_s1_embeddings(self, texts: List[str]) -> np.ndarray:
        encoded = self.s1_tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            output = self.s1_encoder(**encoded)
        mask = encoded["attention_mask"]
        token_emb = output[0]
        mask_expanded = mask.unsqueeze(-1).expand(token_emb.size()).float()
        embeddings = torch.sum(token_emb * mask_expanded, 1) / torch.clamp(
            mask_expanded.sum(1), min=1e-9
        )
        return F.normalize(embeddings, p=2, dim=1).cpu().numpy()

    # ------------------------------------------------------------------
    def predict(self, texts: List[str]) -> List[ModerationResult]:
        if isinstance(texts, str):
            texts = [texts]

        t0 = time.time()
        s1_embs = self._get_s1_embeddings(texts)
        s1_probs = self.s1_classifier.predict_proba(s1_embs)[:, 1]
        unsafe_indices = np.where(s1_probs >= self.s1_threshold)[0]

        final_labels = np.zeros(len(texts), dtype=int)

        if len(unsafe_indices) > 0:
            unsafe_texts = [texts[i] for i in unsafe_indices]
            inputs = self.s2_tokenizer(
                unsafe_texts, return_tensors="pt",
                padding=True, truncation=True, max_length=128
            ).to(self.device)
            with torch.no_grad():
                s2_preds = torch.argmax(self.s2_model(**inputs).logits, dim=-1).cpu().numpy()
            for i, idx in enumerate(unsafe_indices):
                final_labels[idx] = int(s2_preds[i]) + 1  # shift 0-3 → 1-4

        per_item_ms = (time.time() - t0) * 1000 / len(texts)
        return [
            ModerationResult(
                text=text,
                label=int(final_labels[i]),
                label_name=FINAL_TAXONOMY[int(final_labels[i])],
                stage1_prob=float(s1_probs[i]),
                stage1_passed=bool(s1_probs[i] >= self.s1_threshold),
                latency_ms=per_item_ms,
            )
            for i, text in enumerate(texts)
        ]

    def predict_one(self, text: str) -> ModerationResult:
        return self.predict([text])[0]

    def print_results(self, results: List[ModerationResult]):
        print(f"\n{'─'*80}")
        print(f"{'TEXT':<50} {'S1_PROB':>8}  {'GATE':>6}  {'DECISION'}")
        print(f"{'─'*80}")
        for r in results:
            gate = "PASS" if r.stage1_passed else "SAFE"
            print(f"{r.text[:49]:<50} {r.stage1_prob:>8.3f}  {gate:>6}  {r.label_name}")
        print(f"{'─'*80}\n")
