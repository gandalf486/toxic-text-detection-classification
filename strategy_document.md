# Strategy Document — Two-Stage Text Moderation System

## 1. Problem Framing

The goal is to build a **production-ready text moderation system** that can classify user-generated content into an actionable safety taxonomy. The system must be:

- **High-recall on safety-critical content** — missing a threat or a crisis signal is far more costly than a false alarm.
- **Computationally efficient** — most content in a real platform is benign; an expensive model should only run when needed.
---

## 2. Taxonomy Design

Rather than predicting a raw toxicity score, the system predicts one of five **operationally distinct** categories:

| Label | Name | Intended Action |
|-------|------|----------------|
| 0 | **SAFE** | No action — content is displayed normally [this means our stage 2 model will not be invoked and we save on latency for the batch] |
| 1 | **FLAG_ONLY** | Log for audit; borderline / mild / ambiguous |
| 2 | **HOLD_HUMAN_REVIEW** | Queue for a human moderator before publishing |
| 3 | **BLOCK_ESCALATE** | Immediately blocked; includes hate speech and direct threats |
| 4 | **ROUTE_SAFETY** | Bypasses normal moderation — routed to a mental health/crisis support workflow |

The **ROUTE_SAFETY** class is treated as the highest-priority category. Missing a self-harm signal has real-world human cost, so the entire pipeline is tuned to maximise its recall, even at the expense of occasional false positives.

---

## 3. Architecture — Two-Stage Cascade

```
Input Text
    │
    ▼
┌─────────────────────────────────────┐
│  STAGE 1 — Binary Gatekeeper        │
│  MiniLM-L6-v2  +  Logistic Reg.    │
│  Threshold: 0.3 (recall-biased)     │
└──────────────┬──────────────────────┘
               │
       ┌───────┴────────┐
   prob < 0.3        prob ≥ 0.3
       │                │
       ▼                ▼
    SAFE (0)    ┌───────────────────────────┐
                │  STAGE 2 — Fine-Grained   │
                │  DistilRoBERTa (4-class)  │
                │  Focal Loss + class wts   │
                └───────────┬───────────────┘
                            │
                   ┌────────┴────────┐
               FLAG / HOLD / BLOCK / ROUTE
```

### Why a Cascade?

| Concern | Decision |
|---------|----------|
| Efficiency | Stage-1 is a tiny model (~22M parameters). It pre-filters the 80-90% of content that is clearly safe so Stage-2 is not invoked unnecessarily. |
| Recall | Stage-1 threshold is set to **0.3** (not the default 0.5). This makes Stage-1 paranoid — it would rather send a safe text to Stage-2 than miss a harmful one. |
| Granularity | Stage-2 (DistilRoBERTa, 82M parameters) only sees potentially unsafe content and predicts the fine-grained category. Focusing the transformer on unsafe content improves its precision. |


### 3.1 System Overview: The Two-Staged Approach

#### Stage 1: The Gatekeeper (Binary Classification)
*   **Purpose:** High-throughput, low-latency filter. The vast majority of user-generated content on a platform is safe. Running heavily parameterized deep learning models on every single safe interaction is computationally wasteful and expensive. Stage 1 acts as a highly efficient sieve.
*   **What it does:** It embeds incoming text using an efficient Transformer (`MiniLM-L6-v2`) and passes that embedding into a shallow mathematical model (Logistic Regression). It computes a simple probability: *Is this text likely unsafe?*
*   **Output:** If the probability is below our threshold (0.3), the text is immediately marked `SAFE` and bypassed without further processing. If it breaches the threshold, it is flagged as potentially unsafe and routed to Stage 2.

#### Stage 2: The Fine-Grained Classifier
*   **Purpose:** Deep semantic understanding and granular categorization.
*   **What it does:** Uses a more robust, deeply layered language model (`DistilRoBERTa`) fine-tuned specifically on toxic and unsafe data. It takes only the texts caught by Stage 1, analyzes their specific context, and classifies them into one of four actionable escalation categories (`FLAG_ONLY`, `HOLD_HUMAN_REVIEW`, `BLOCK_ESCALATE`, `ROUTE_SAFETY`).
*   **Why this hierarchy?** This mirrors real-world production systems. It allows the system to remain highly affordable to run (latency is typically $<15$ ms total when Stage 1 passes), while retaining the deep understanding necessary to catch nuanced threats in Stage 2.

---

### 3.2 Dataset Preparation pipeline

Our system is only as good as the data it learns from. We orchestrate datasets from four separate domains to build a comprehensive view of safe and unsafe content.

#### Data Sources
1.  **Jigsaw Toxic Comment Dataset:** Provides a baseline for severe toxicity, insults, and obscenities. (Maps to our `FLAG/HOLD/BLOCK` labels).
2.  **DailyDialog (Safe Corpus):** Neutral and positive everyday conversations to teach the system what benign text looks like. (Maps to `SAFE`).
3.  **Suicide/Self-Harm Data:** A highly specific dataset designed to train the model to recognize crisis scenarios. (Maps exclusively to our critical `ROUTE_SAFETY` label).
4.  **KaggleHub Unsafe Corpus:** Supplementary edge-case data, to include vast variety of toxic texts in the dataset.

#### Preparation & Tiering
Instead of training one massive model to predict all 5 classes simultaneously, we split the master dataset into two separate tiers to support our architecture:
*   **Tier 1 Dataset (Binary):** All "Unsafe" categories are flattened to `1`, and all SAFE categories are `0`. This is the dataset used to train the Stage 1 gatekeeper.
*   **Tier 2 Dataset (Multi-class):** We filter out *all* safe data. This dataset only contains texts labeled 1, 2, 3, or 4. This forces Stage 2 to focus entirely on learning the subtle boundaries *between* different severities of unsafe text, rather than wasting its capacity learning what "safe" looks like.

---

## 4. Stage 1 — Binary Gatekeeper

**Model:** `sentence-transformers/all-MiniLM-L6-v2` (encoder, frozen) → Logistic Regression head

**Why MiniLM over TF-IDF?**

An earlier version used TF-IDF + Logistic Regression and TF-IDF + SVM as Stage-1. MiniLM was chosen instead for three reasons:
1. **Context sensitivity** — TF-IDF misses pragmatic negation and figurative language ("we *killed* it in the presentation" ≠ violent threat). Sentence embeddings capture semantic context.
2. **Embedding reuse** — The same encoder architecture is used in both stages, keeping the cognitive and operational overhead low.
3. **Speed** — MiniLM-L6-v2 is specifically designed to be fast (6 transformer layers, 22M parameters) while retaining strong semantic quality.

**Training setup:**
- `class_weight='balanced'` — compensates for the natural skew toward safe content in the training data.
- Binary label: 0 = SAFE, 1 = UNSAFE (any of FLAG/HOLD/BLOCK/ROUTE)
- Evaluated at threshold 0.3 to maximise recall of unsafe content.

---

## 5. Stage 2 — Fine-Grained Classifier

**Model:** `distilroberta-base` fine-tuned with a 4-class classification head.

**Why DistilRoBERTa?**
- Distilled from RoBERTa-base (82M vs 125M parameters) — 40% faster at inference with ~97% of the quality.
- RoBERTa's dynamic masking and byte-pair encoding make it more robust to obfuscated toxic content (e.g. "f@ck", "b1tch") than BERT variants.
- Available without special licensing — suitable for academic submission.

**Training setup:**

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Base model | distilroberta-base | Speed/quality balance |
| Max sequence length | 128 tokens | Covers >99% of UGC messages |
| Learning rate | 2e-5 | Standard fine-tuning range for RoBERTa |
| Batch size | 16 | Fits comfortably on M-series / mid-range GPU |
| Epochs | 3 | Observed convergence; more causes overfitting on small ROUTE class |
| Loss function | Focal Loss (γ=2) | Down-weights easy examples; essential for class imbalance |
| Class weights | [1.0, 1.2, 1.5, 3.0] | Heavily up-weights ROUTE_SAFETY |
| Best model metric | `route_recall` | Directly optimises for crisis detection |
| fp16 | False | Disabled for MPS stability on Apple Silicon |

**Focal Loss rationale:**
Standard cross-entropy loss on an imbalanced dataset causes the model to optimise for the majority class (FLAG_ONLY, HOLD). Focal Loss applies a `(1-p)^γ` penalty that reduces the weight of confident, easy examples — forcing the model to focus its capacity on the rare, hard-to-classify ROUTE_SAFETY and BLOCK cases.

---

## 6. Dataset Construction

### Sources

| Source | Labels | Volume |
|--------|--------|--------|
| Jigsaw Toxic Comment Classification | toxic/severe_toxic/threat/insult/obscene → mapped to 1/2/3 | ~160K rows |
| KaggleHub hate-speech datasets | Various unsafe classes → mapped to taxonomy | ~40K rows |
| Suicide/self-harm dataset | suicide → ROUTE_SAFETY (4) | ~4K rows |
| DailyDialog (HuggingFace) | Conversational safe text → SAFE (0) | ~15K rows |

### Mapping Logic

```
Jigsaw columns → taxonomy labels
  threat OR severe_toxic  →  BLOCK_ESCALATE (3)
  insult OR obscene       →  HOLD_HUMAN_REVIEW (2)
  toxic (mild only)       →  FLAG_ONLY (1)
  none                    →  SAFE (0)
```

### Two-tier split

- **tier1_dataset.csv** — binary (SAFE vs UNSAFE), used to train Stage-1.
- **tier2_dataset.csv** — unsafe rows only, labels 0-3 (shifted from 1-4), used to train Stage-2.

---

## 7. Key Design Decisions

### Threshold at 0.3

The system is designed for **safety-first deployment**. Setting the Stage-1 threshold to 0.3 means the gate is biased toward flagging content. This leads to more Stage-2 calls (higher compute cost) but dramatically reduces the risk of harmful content slipping through as SAFE. In production, this threshold should be tuned against a business-specific cost matrix (cost of false negative vs. cost of false positive).

### ROUTE_SAFETY is not just another class

Self-harm and crisis content requires a fundamentally different downstream action (routing to trained counsellors, not blocking). The model is trained, evaluated, and the checkpoint selected based on `route_recall` as the primary metric — not overall F1 — to reflect this priority.

## 8. Limitations and Future Work

| Limitation | Proposed Improvement |
|------------|---------------------|
| English-only | Multilingual MiniLM + mDeBERTa as base models |
| Static threshold | Learn per-request threshold from user/context signals |
| Limited model recall on obfuscated text | Add a lexicon-based pre-filter or a spell correction intermediate step for better possibility of demorphing the text |
