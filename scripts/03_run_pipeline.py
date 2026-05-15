# ==========================================================
# File: 03_run_pipeline.py
# Purpose:
#   End-to-end runner that:
#     1) Reads Arabic.csv
#     2) Splits data (train/test + small gold + unlabeled)
#     3) Runs Weak Supervision + training + evaluation
#     4) Generates an automatic report package (figures + CSV + PDF + ZIP)
#
# Usage:
#   python 03_run_pipeline.py --csv Arabic.csv --outputs outputs
# ==========================================================

import os
import sys
import argparse
import subprocess


def run(cmd):
    print("\n>>", " ".join(cmd))
    subprocess.check_call(cmd)


def parse_args():
    p = argparse.ArgumentParser(description="Run the Arabic Weak Supervision pipeline end-to-end.")
    p.add_argument("--csv", default="Arabic.csv", help="Path to Arabic.csv")
    p.add_argument("--outputs", default="outputs", help="Output directory (default: outputs/)")
    p.add_argument("--report-dir", default=None, help="Optional report directory; default is <outputs>/report")
    p.add_argument("--report-title", default="Arabic Weak Supervision Experiment Report", help="Title used inside the generated report")
    p.add_argument("--text-col", default="text", help="Text column name (default: text)")
    p.add_argument("--label-col", default="Sentiment", help="Label column name (default: Sentiment)")
    p.add_argument("--test-size", type=float, default=0.20, help="Test fraction (default: 0.20)")
    p.add_argument("--small-gold-size", type=int, default=200, help="Small manual baseline size (default: 200)")
    p.add_argument("--threshold", type=float, default=0.55, help="Weak label confidence threshold (default: 0.55)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--max-features", type=int, default=60000, help="TF-IDF max features (default: 60000)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.outputs, exist_ok=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    run([
        sys.executable,
        os.path.join(script_dir, "01_split_data.py"),
        "--csv", args.csv,
        "--outputs", args.outputs,
        "--text-col", args.text_col,
        "--label-col", args.label_col,
        "--test-size", str(args.test_size),
        "--small-gold-size", str(args.small_gold_size),
        "--seed", str(args.seed),
    ])

    run([
        sys.executable,
        os.path.join(script_dir, "02_weak_supervision_train.py"),
        "--outputs", args.outputs,
        "--text-col", args.text_col,
        "--label-col", args.label_col,
        "--threshold", str(args.threshold),
        "--seed", str(args.seed),
        "--max-features", str(args.max_features),
    ])

    report_cmd = [
        sys.executable,
        os.path.join(script_dir, "04_generate_report.py"),
        "--outputs", args.outputs,
        "--title", args.report_title,
    ]
    if args.report_dir:
        report_cmd.extend(["--report-dir", args.report_dir])
    run(report_cmd)

    print("\nPipeline finished successfully.")
    print(f"Check outputs in: {os.path.abspath(args.outputs)}")
    print("The automatic report is available inside the report directory.")
