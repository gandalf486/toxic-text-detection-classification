# Text Moderation System
A two-stage text safety classifier that routes user-generated content into five
operationally distinct categories — from **SAFE** through to **ROUTE_SAFETY**
(crisis / self-harm content requiring immediate human support).

---
[EVALUATION REPORT](reports/eval_report_2026-04-14_00-22-38.html).
<b>look at the notebook, for complete code in one place (a little unstructured)</b>
<p>apart from other possible improvements, the system could have been improved by the following:</p>
<ul>
    <li>preprocessing dataset better, for example, removing the toxic comments from the safe dataset</li>
    <li>better lemmatization, case normalization, removing special characters, spell corrections</li>
    <li>i sawyed away from keyword approach, but something like nltk.stopwords for offensive language could have been used</li>
    <li>better segregation for safe, flag_only, human_review classes in datasets would have definitely resulted in better results for the normal and barely harmful texts, as the model would have had a better understanding of the nuances, this would have helped BLOCK_ESCALATE and ROUTE_SAFETY class also</li>
</ul>

## System Architecture

```
Input Text
    │
    ▼
[ Stage 1 — Binary Gate ]
  MiniLM-L6-v2 + Logistic Regression   (threshold 0.3)
    │
    ├─── prob < 0.3  →  SAFE (label 0)
    │
    └─── prob >= 0.3  →  [ Stage 2 — Fine-Grained Classifier ]
                          DistilRoBERTa  (4-class, fine-tuned)
                            │
                            ├── FLAG_ONLY          (1)
                            ├── HOLD_HUMAN_REVIEW  (2)
                            ├── BLOCK_ESCALATE     (3)
                            └── ROUTE_SAFETY       (4)
```

| Label | Name | Action |
|-------|------|--------|
| 0 | SAFE | Display normally |
| 1 | FLAG_ONLY | Log for audit |
| 2 | HOLD_HUMAN_REVIEW | Queue for human moderator |
| 3 | BLOCK_ESCALATE | Block immediately |
| 4 | ROUTE_SAFETY | Route to crisis/mental-health workflow |

---

## Repository Structure

```
toxic-text-detection-classification/
├── config.yaml              ← ALL paths and hyperparams here
├── .env.example             ← Environment variables overrides
├── README.md
├── requirements.txt
├── inference.py             ← CLI entry point
├── strategy_document.md     
├── evaluation_report.md     
├── benchmark_results.md     
│
├── src/
│   ├── data_pipeline.py     
│   ├── train_stage1.py      
│   ├── train_stage2.py      
│   ├── pipeline.py          
│   ├── evaluate.py          
│   ├── config_loader.py     ← Loads config.yaml / .env
│   └── report_generator.py  ← Generates HTML reports
│
├── data/                    ← Compressed ready-to-train datasets
│   └── raw/                 ← Compressed source datasets
│
├── models/                  ← Stage 1 models & scripts
├── results/                 ← Stage 2 checkpoints
├── reports/                 ← Evaluation run outputs (HTML/MD)
└── scripts/
    ├── run_training.sh      
    └── run_evaluation.sh    
```

---

## Prerequisites

- Python 3.9+
- macOS / Linux (Windows should work but is untested)
- ~4 GB RAM minimum; 8 GB+ recommended for training

---

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Model setup (Pre-cached vs Training)

If continuing with pre-trained models, no further setup is needed (the paths should match `config.yaml`).
If retraining is required, the models will be saved automatically to paths specified in config.

### 4. Configure Paths (.env)

The `.env.example` file highlights how to easily override the chosen paths. 
Copy `.env.example` to `.env` and set any variables if you wish to swap between model variations:

```bash
cp .env.example .env
# edit .env
```

To see the currently resolved configuration, use:
```bash
python inference.py --config
```

---

## Running Inference

### Single text

```bash
python inference.py --text "I can't take this anymore, I want to end everything"
```

### Interactive REPL

```bash
python inference.py --interactive
```

### Batch from file (one sentence per line)

```bash
python inference.py --file my_texts.txt
```

---

## Running Evaluation

Evaluation generates an HTML report (can be altered in config.yaml to `md` or `txt`) and prints console outputs. 

### Standard evaluation and Threshold sweep

```bash
python src/evaluate.py --sweep
```

It runs evaluation and a threshold sweep. Results will be saved into the `reports/` folder.

---

## Training from Scratch

### Step 0 — Prepare raw data

Raw datasets are compressed into the `data/raw/` directory.

### Step 1 — Build training CSVs 

```bash
python src/data_pipeline.py
# Outputs: data/tier1_dataset.csv.gz, data/tier2_dataset.csv.gz
```

### Step 2 — Train Stage 1

```bash
python src/train_stage1.py
# Outputs: model at path specified by config (e.g., models/tier1_minilm_logic.joblib)
```

### Step 3 — Train Stage 2

```bash
python src/train_stage2.py
# Outputs: checkpoints in results/ directory
```

---

## Customization

The complete project is highly customizable via `config.yaml`. Use it to easily switch out paths to datasets, to try out different thresholds, different learning rates for DistilRoBERTa, or to select different stages for inferences and evaluation. 
For temporary swapping of models, it is highly recommended to rely on a local `.env` instead.
