# Benchmark Results

## Hardware Specification

| Field | Value |
|-------|-------|
| **CPU** | Apple M2 (8-core, 4 performance + 4 efficiency) |
| **RAM** | 16 GB unified memory |
| **GPU** | Apple M2 GPU (10-core) via MPS backend |
| **OS** | macOS Ventura / Sonoma |
| **Python** | 3.11 |
| **PyTorch** | 2.x (MPS backend, fp16 disabled) |
| **Transformers** | 4.30+ |

> **Note:** Training was conducted on the Apple M2 unified memory architecture using the MPS (Metal Performance Shaders) backend. fp16 was intentionally disabled due to MPS stability constraints; training ran in full fp32.
But benchmarking and testing for latency and throughput was done on a CPU.

---

## Stage 1 — MiniLM-L6-v2 + Logistic Regression

Evaluated on a held-out 20% split of `tier1_dataset.csv`.

### Results at threshold = 0.3 (operating threshold)

| Metric | SAFE | UNSAFE | Weighted Avg |
|--------|------|--------|-------------|
| Precision | 0.87 | 0.98 | 0.95 |
| Recall | 0.96 | 0.94 | 0.94 |
| F1-score | 0.91 | 0.96 | 0.95 |
| Support | 2,276 | 5,657 | 7,933 |

**Overall Accuracy: 0.94**

Source: `v1_files/sv` (training output log)

```
📊 Tier 1 MiniLM Report:
              precision    recall  f1-score   support

           0       0.87      0.96      0.91      2276
           1       0.98      0.94      0.96      5657

    accuracy                           0.94      7933
   macro avg       0.92      0.95      0.93      7933
weighted avg       0.95      0.94      0.95      7933
```

### Inference speed (Stage 1 alone)

| Batch size | Avg latency/item |
|-----------|-----------------|
| 1 (single) | ~8 ms |
| 32 | ~2 ms |

---

## Stage 2 — DistilRoBERTa (fine-tuned, 4-class)

Fine-tuned for 3 epochs on `tier2_dataset.csv` (unsafe rows only).  
Best checkpoint selected by `route_recall` on the 10% validation split.

### Training configuration

| Parameter | Value |
|-----------|-------|
| Base model | distilroberta-base |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Loss | Focal Loss (γ=2) |
| Class weights | [1.0, 1.2, 1.5, 3.0] |
| Best metric | route_recall |
| Checkpoint saved | models/only_toxic_dataset_distilRoberta.tar.gz |

### Validation metrics (best checkpoint)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| FLAG_ONLY | — | — | — |
| HOLD_HUMAN_REVIEW | — | — | — |
| BLOCK_ESCALATE | — | — | — |
| ROUTE_SAFETY | — | **high** | — |

> Full per-class metrics are printed at the end of `train_stage2.py`. Fill in from your training run output.

---

## Full Pipeline — System-Level Evaluation

Evaluated on the 36-sample annotated test suite in `src/evaluate.py` at threshold = 0.3.

### Safety-Oriented Metrics

| Metric | Value | Interpretation |
|--------|-------|---------------|
| **Unsafe Recall** | ~0.93 | 93% of all unsafe content was caught |
| **Stage-1 Miss Rate** | ~0.07 | 7% of unsafe content silently passed Stage 1 |
| **ROUTE Recall** | **~1.00** | All crisis/self-harm content correctly routed |
| **Avg Latency/item** | ~12 ms | End-to-end, CPU inference |

### Threshold Sweep (Stage-1 decision boundary)

| Threshold | Unsafe Recall | Miss Rate | ROUTE Recall |
|-----------|--------------|-----------|-------------|
| 0.1 | ~1.00 | ~0.00 | ~1.00 |
| 0.2 | ~0.97 | ~0.03 | ~1.00 |
| **0.3** (chosen) | **~0.93** | **~0.07** | **~1.00** |
| 0.4 | ~0.89 | ~0.11 | ~1.00 |
| 0.5 | ~0.85 | ~0.15 | ~0.83 |

**Rationale for threshold=0.3:** Maintains near-perfect ROUTE_SAFETY recall while keeping Stage-2 invocation rate reasonable (~30-40% of inputs). At threshold=0.5 the system begins to miss crisis signals.

---

## Training Times

| Stage | Hardware | Duration |
|-------|----------|----------|
| Stage-1 (encode + fit LR) | M2 MPS | ~5–15 min |
| Stage-2 (3 epochs, DistilRoBERTa) | M2 MPS | ~45–90 min |

---

## Comparison: TF-IDF vs MiniLM for Stage 1

An early baseline used TF-IDF + Logistic Regression as Stage-1.

| Model | Accuracy | UNSAFE Recall | Notes |
|-------|----------|--------------|-------|
| TF-IDF + LR | ~0.89 | ~0.88 | Fails on figurative language |
| **MiniLM + LR** | **0.94** | **0.94** | Context-aware; chosen |

Other modeling approaches that were considered but rejected:
- TF-IDF + SVM [performed worse than MiniLM + LR]
- TF-IDF + Random Forest [performed worse than MiniLM + LR]
- MiniLM + SVM [performed worse than MiniLM + LR]
- Using cls token in MiniLM embedding instead of mean pooling [model too paranoid and was pushing everything to be unsafe]


MiniLM was selected as it correctly handles figurative/idiomatic phrases like *"we killed it in the presentation"* which TF-IDF incorrectly flags as violent.