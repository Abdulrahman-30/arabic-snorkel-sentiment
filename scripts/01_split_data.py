# ==========================================================
# File: 01_split_data.py
# Purpose:
#   - Read Arabic.csv
#   - Split data automatically into:
#       * outputs/test_set.csv (held-out Ground Truth)
#       * outputs/unlabeled_pool.csv (text only; labels hidden)
#       * outputs/small_gold_train.csv (small gold baseline, default=200)
#   - Save basic dataset summary into outputs/dataset_summary.txt
# ==========================================================

import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split


def ensure_outputs_dir(outputs_dir: str) -> None:
    os.makedirs(outputs_dir, exist_ok=True)


def load_dataset(csv_path: str, text_col: str, label_col: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find '{csv_path}'. Put Arabic.csv next to this script or pass --csv.")

    df = pd.read_csv(csv_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns '{text_col}' and '{label_col}'. "
            f"Found columns: {df.columns.tolist()}"
        )

    df = df[[text_col, label_col]].dropna().reset_index(drop=True)
    df[text_col] = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(int)

    unique = sorted(df[label_col].unique().tolist())
    if unique != [0, 1]:
        raise ValueError(
            f"Expected binary labels 0/1 in '{label_col}', but found: {unique}. "
            f"If your labels are different, map them to 0/1 first."
        )

    return df


def split_and_save(
    df: pd.DataFrame,
    outputs_dir: str,
    source_csv_path: str,
    text_col: str,
    label_col: str,
    test_size: float,
    small_gold_size: int,
    seed: int,
) -> None:
    ensure_outputs_dir(outputs_dir)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[label_col],
    )

    unlabeled_df = train_df[[text_col]].copy()

    if small_gold_size <= 0 or small_gold_size > len(train_df):
        raise ValueError(f"--small-gold-size must be between 1 and {len(train_df)}")

    small_gold_df, _ = train_test_split(
        train_df,
        train_size=small_gold_size,
        random_state=seed,
        stratify=train_df[label_col],
    )

    unlabeled_path = os.path.join(outputs_dir, "unlabeled_pool.csv")
    test_path = os.path.join(outputs_dir, "test_set.csv")
    small_gold_path = os.path.join(outputs_dir, "small_gold_train.csv")

    unlabeled_df.to_csv(unlabeled_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path, index=False, encoding="utf-8-sig")
    small_gold_df.to_csv(small_gold_path, index=False, encoding="utf-8-sig")

    summary_path = os.path.join(outputs_dir, "dataset_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Arabic Weak Supervision Project — Dataset Summary\n")
        f.write("=================================================\n\n")
        f.write(f"Source file: {os.path.abspath(source_csv_path)}\n")
        f.write(f"Rows after cleaning: {len(df)}\n")
        f.write(f"Columns: text='{text_col}', label='{label_col}'\n\n")
        f.write("Label distribution (full):\n")
        f.write(df[label_col].value_counts().sort_index().to_string())
        f.write("\n\n")
        f.write(f"Train size: {len(train_df)}\n")
        f.write(f"Test size: {len(test_df)}  (test_size={test_size})\n")
        f.write("Label distribution (test):\n")
        f.write(test_df[label_col].value_counts().sort_index().to_string())
        f.write("\n\n")
        f.write(f"Small gold size: {len(small_gold_df)}\n")
        f.write("Label distribution (small gold):\n")
        f.write(small_gold_df[label_col].value_counts().sort_index().to_string())
        f.write("\n")

    print("Done.")
    print(f"Saved: {unlabeled_path}")
    print(f"Saved: {test_path}")
    print(f"Saved: {small_gold_path}")
    print(f"Saved: {summary_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Split Arabic.csv into unlabeled pool, test set, and small gold baseline.")
    p.add_argument("--csv", default="data/Arabic.csv", help="Path to Arabic.csv (default: data/Arabic.csv)")
    p.add_argument("--outputs", default="outputs", help="Output folder (default: outputs/)")
    p.add_argument("--text-col", default="text", help="Text column name (default: text)")
    p.add_argument("--label-col", default="Sentiment", help="Label column name (default: Sentiment)")
    p.add_argument("--test-size", type=float, default=0.20, help="Test split fraction (default: 0.20)")
    p.add_argument("--small-gold-size", type=int, default=200, help="Manual baseline size (default: 200)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = load_dataset(args.csv, args.text_col, args.label_col)
    split_and_save(
        df=df,
        outputs_dir=args.outputs,
        source_csv_path=args.csv,
        text_col=args.text_col,
        label_col=args.label_col,
        test_size=args.test_size,
        small_gold_size=args.small_gold_size,
        seed=args.seed,
    )
