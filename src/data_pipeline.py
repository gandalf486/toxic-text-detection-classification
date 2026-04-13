"""
data_pipeline.py
----------------
Downloads raw datasets, builds the master toxicity dataset, and produces
two ready-to-train CSVs:
  - tier1_dataset.csv.gz  (binary: 0=SAFE, 1=UNSAFE)
  - tier2_dataset.csv.gz  (multi-class: 0=FLAG, 1=HOLD, 2=BLOCK, 3=ROUTE — 0-indexed for PyTorch)

All paths are configured via config.yaml (project root).

Run:
    python src/data_pipeline.py              # uses config.yaml defaults
    python src/data_pipeline.py --help       # see all options
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from src.config_loader import CFG, resolve, PROJECT_ROOT

# ── Optional: HuggingFace datasets (only needed for fresh DailyDialog pull) ─
try:
    from datasets import load_dataset as hf_load_dataset
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False

# ── Optional: kagglehub ──────────────────────────────────────────────────────
try:
    import kagglehub
    _KAGGLE_AVAILABLE = True
except ImportError:
    _KAGGLE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
TAXONOMY = {0: "SAFE", 1: "FLAG_ONLY", 2: "HOLD_HUMAN_REVIEW", 3: "BLOCK_ESCALATE", 4: "ROUTE_SAFETY"}


# ---------------------------------------------------------------------------
# FinalDataEngine
# ---------------------------------------------------------------------------
class FinalDataEngine:
    """
    Orchestrates the full dataset construction pipeline.
    Paths are read from config.yaml → data.raw section.
    """

    def __init__(self):
        self.taxonomy = TAXONOMY

    # ------------------------------------------------------------------
    # Jigsaw
    # ------------------------------------------------------------------
    @staticmethod
    def load_jigsaw(path: str) -> pd.DataFrame:
        """Map Jigsaw multi-label columns → 5-class taxonomy."""
        df = pd.read_csv(path, compression="infer")
        rows = []
        for _, row in df.iterrows():
            text = str(row.get("comment_text", row.iloc[0]))
            if row.get("threat", 0) or row.get("severe_toxic", 0):
                label = 3
            elif row.get("insult", 0) or row.get("obscene", 0):
                label = 2
            elif row.get("toxic", 0):
                label = 1
            else:
                label = 0
            rows.append({"text": text, "label": label})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Safe corpus — prefer local CSV, fall back to HuggingFace
    # ------------------------------------------------------------------
    @staticmethod
    def load_safe_corpus(path: str = None, n_samples: int = 15_000) -> pd.DataFrame:
        """
        Load safe conversation utterances.
        Prefers local safe_df CSV; only hits HuggingFace if unavailable.
        """
        if path and os.path.exists(path):
            print(f"    Using local safe corpus: {path}")
            df = pd.read_csv(path, compression="infer")
            if "text" not in df.columns:
                df.columns = ["text"] + list(df.columns[1:])
            df["label"] = 0
            return df[["text", "label"]].dropna().sample(
                min(n_samples, len(df)), random_state=42
            )

        if not _HF_AVAILABLE:
            print("  ⚠️  datasets library not installed and no local safe CSV — skipping safe corpus")
            return pd.DataFrame(columns=["text", "label"])

        print("    Pulling DailyDialog from HuggingFace (no local file found) …")
        # Note: trust_remote_code was removed — modern datasets handles this natively
        dataset = hf_load_dataset("daily_dialog")
        rows = []
        for split in ["train", "validation", "test"]:
            for dialogue in dataset[split]["dialog"]:
                for utt in dialogue:
                    utt = utt.strip()
                    if len(utt) > 10:
                        rows.append({"text": utt, "label": 0})
        df = pd.DataFrame(rows)
        return df.sample(min(n_samples, len(df)), random_state=42)

    # ------------------------------------------------------------------
    # Crisis / self-harm corpus → ROUTE_SAFETY (4)
    # ------------------------------------------------------------------
    @staticmethod
    def load_suicide_corpus(path: str) -> pd.DataFrame:
        df = pd.read_csv(path, compression="infer")
        text_col = "text" if "text" in df.columns else df.columns[0]
        label_col = "class" if "class" in df.columns else df.columns[1]
        df = df[[text_col, label_col]].dropna()
        df.columns = ["text", "raw_label"]
        df["label"] = df["raw_label"].apply(
            lambda x: 4 if str(x).lower() in ("suicide", "1") else 0
        )
        return df[["text", "label"]]

    # ------------------------------------------------------------------
    # KaggleHub unsafe corpus
    # ------------------------------------------------------------------
    @staticmethod
    def load_unsafe_corpus(path: str) -> pd.DataFrame:
        df = pd.read_csv(path, compression="infer")
        if "text" not in df.columns or "label" not in df.columns:
            raise ValueError(f"{path} must have 'text' and 'label' columns")
        return df[["text", "label"]].dropna()

    # ------------------------------------------------------------------
    # Build master dataset
    # ------------------------------------------------------------------
    def build(
        self,
        jigsaw_path: str,
        safe_csv: str,
        suicide_path: str,
        unsafe_path: str,
    ) -> pd.DataFrame:
        parts = []

        if os.path.exists(jigsaw_path):
            print("  📥 Loading Jigsaw dataset …")
            parts.append(self.load_jigsaw(jigsaw_path))
        else:
            print(f"  ⚠️  Jigsaw not found at {jigsaw_path} — skipping")

        print("  📥 Loading safe corpus …")
        parts.append(self.load_safe_corpus(safe_csv))

        if os.path.exists(suicide_path):
            print("  📥 Loading suicide / self-harm corpus …")
            parts.append(self.load_suicide_corpus(suicide_path))
        else:
            print(f"  ⚠️  Suicide corpus not found at {suicide_path} — skipping")

        if os.path.exists(unsafe_path):
            print("  📥 Loading supplementary unsafe corpus …")
            parts.append(self.load_unsafe_corpus(unsafe_path))
        else:
            print(f"  ⚠️  Unsafe corpus not found at {unsafe_path} — skipping")

        if not parts:
            raise RuntimeError("No data sources found — check paths in config.yaml → data.raw")

        master_df = pd.concat(parts, ignore_index=True)
        master_df = master_df.dropna(subset=["text"])
        master_df["text"] = master_df["text"].astype(str).str.strip()
        master_df = master_df[master_df["text"] != ""]
        master_df = master_df.drop_duplicates(subset=["text"])
        master_df["label"] = master_df["label"].astype(int)
        return master_df


# ---------------------------------------------------------------------------
# Tier splits
# ---------------------------------------------------------------------------
def build_tier1(master_df: pd.DataFrame) -> pd.DataFrame:
    """Binary: 0=SAFE, 1=UNSAFE"""
    tier1 = master_df.copy()
    tier1["label"] = tier1["label"].apply(lambda x: 0 if x == 0 else 1)
    return tier1


def build_tier2(master_df: pd.DataFrame) -> pd.DataFrame:
    """Multi-class (unsafe only), 0-indexed: 0=FLAG, 1=HOLD, 2=BLOCK, 3=ROUTE"""
    tier2 = master_df[master_df["label"] > 0].copy()
    tier2["label"] = tier2["label"] - 1  # shift to 0-indexed for CrossEntropy
    return tier2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Build tier1/tier2 training CSVs")
    parser.add_argument("--output_dir", default=None,
                        help="Where to save output CSVs (default: from config)")
    parser.add_argument("--jigsaw_path",  default=None)
    parser.add_argument("--safe_csv",     default=None)
    parser.add_argument("--suicide_path", default=None)
    parser.add_argument("--unsafe_path",  default=None)
    parser.add_argument("--compress", action="store_true", default=True,
                        help="Save as .csv.gz (default: True)")
    args = parser.parse_args()

    # Resolve paths from config if not overridden by CLI
    raw = CFG.get("data.raw") or {}
    jigsaw_path  = str(resolve(args.jigsaw_path  or raw.get("jigsaw",   "data/raw/jigsaw_train.csv.gz")))
    safe_csv     = str(resolve(args.safe_csv     or raw.get("safe_csv", "data/raw/safe_df.csv.gz")))
    suicide_path = str(resolve(args.suicide_path or raw.get("suicide",  "data/raw/suicide_data.csv.gz")))
    unsafe_path  = str(resolve(args.unsafe_path  or raw.get("unsafe",   "data/raw/unsafe_dataset.csv.gz")))
    output_dir   = str(resolve(args.output_dir   or "data"))

    print("\n🔧 Building master dataset …")
    print(f"  jigsaw  : {jigsaw_path}")
    print(f"  safe    : {safe_csv}")
    print(f"  suicide : {suicide_path}")
    print(f"  unsafe  : {unsafe_path}")

    engine = FinalDataEngine()
    master_df = engine.build(
        jigsaw_path=jigsaw_path,
        safe_csv=safe_csv,
        suicide_path=suicide_path,
        unsafe_path=unsafe_path,
    )
    print(f"\n  ✅ Master dataset: {len(master_df):,} rows")
    print(master_df["label"].value_counts().to_string())

    tier1_df = build_tier1(master_df)
    tier2_df = build_tier2(master_df)

    os.makedirs(output_dir, exist_ok=True)
    ext = ".csv.gz" if args.compress else ".csv"
    out1 = os.path.join(output_dir, f"tier1_dataset{ext}")
    out2 = os.path.join(output_dir, f"tier2_dataset{ext}")
    out_m = os.path.join(output_dir, f"master_dataset{ext}")

    tier1_df[["text", "label"]].to_csv(out1, index=False, compression="gzip" if args.compress else None)
    tier2_df[["text", "label"]].to_csv(out2, index=False, compression="gzip" if args.compress else None)
    master_df[["text", "label"]].to_csv(out_m, index=False, compression="gzip" if args.compress else None)

    print(f"\n✅ Saved:\n  {out1}\n  {out2}\n  {out_m}")


if __name__ == "__main__":
    main()
