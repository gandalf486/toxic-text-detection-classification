"""
inference.py
------------
CLI entry point for text moderation inference.
All default paths are read from config.yaml.

Usage:
    python inference.py --text "I want to hurt someone"
    python inference.py --interactive

    # Batch from a file (one sentence per line)
    python inference.py --file my_texts.txt

    # Custom model paths / threshold
    python inference.py \\
        --text "you are a dog" \\
        --stage1    models/tier1_minilm_logic.joblib \\
        --stage2    models/only_toxic_dataset_distilRoberta.tar.gz \\
        --threshold 0.3
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config_loader import CFG, resolve, summary as cfg_summary
from src.pipeline import ModerationPipeline


def print_result(result):
    stage = "↑ PASS → Stage-2" if result.stage1_passed else "✓ SAFE (Stage-1 gate)"
    print(f"\n  Input     : {result.text}")
    print(f"  Stage-1 P : {result.stage1_prob:.3f}  [{stage}]")
    print(f"  Decision  : [{result.label}] {result.label_name}")
    print(f"  Latency   : {result.latency_ms:.1f} ms\n")


def main():
    parser = argparse.ArgumentParser(
        description="Text Moderation Inference — two-stage safety classifier"
    )
    parser.add_argument("--text",        type=str, help="Single text to classify")
    parser.add_argument("--file",        type=str, help="File with one text per line")
    parser.add_argument("--interactive", action="store_true", help="Interactive REPL")
    parser.add_argument("--stage1",  default=None, metavar="PATH",
                        help="Override Stage-1 model path (config: stage1_model)")
    parser.add_argument("--stage2",  default=None, metavar="PATH",
                        help="Override Stage-2 model path (config: stage2_model)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override Stage-1 threshold (config: stage1_threshold)")
    parser.add_argument("--config", action="store_true",
                        help="Print active configuration and exit")
    args = parser.parse_args()

    if args.config:
        print(cfg_summary())
        sys.exit(0)

    if not args.text and not args.file and not args.interactive:
        parser.print_help()
        sys.exit(0)

    print("\n🔧 Loading models …")
    print(cfg_summary())
    pipeline = ModerationPipeline(
        stage1_model_path=args.stage1,
        stage2_model_path=args.stage2,
        s1_threshold=args.threshold,
    )

    if args.text:
        print_result(pipeline.predict_one(args.text))

    elif args.file:
        if not os.path.exists(args.file):
            print(f"ERROR: file not found: {args.file}")
            sys.exit(1)
        with open(args.file) as f:
            texts = [line.strip() for line in f if line.strip()]
        print(f"\n📂 Classifying {len(texts)} texts from {args.file} …")
        pipeline.print_results(pipeline.predict(texts))

    elif args.interactive:
        print("\n💬 Interactive mode — type text and press Enter. 'quit' to exit.\n")
        while True:
            try:
                text = input("  > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if text.lower() in ("quit", "exit", "q"):
                break
            if not text:
                continue
            print_result(pipeline.predict_one(text))


if __name__ == "__main__":
    main()
