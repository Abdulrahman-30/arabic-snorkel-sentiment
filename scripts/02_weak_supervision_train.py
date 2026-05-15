# ==========================================================
# File: 02_weak_supervision_train.py
# Purpose:
#   - Load splits from outputs/:
#       * unlabeled_pool.csv
#       * test_set.csv
#       * small_gold_train.csv
#   - Apply Weak Supervision with Snorkel
#   - Train TF-IDF + Logistic Regression models:
#       * weak-only
#       * gold-only baseline
#       * combined (weak + gold)
#   - Save machine-readable outputs for automatic reporting
# ==========================================================

import os
import json
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


# -----------------------------
# External dependencies
# -----------------------------
try:
    import regex
    from snorkel.labeling import labeling_function, PandasLFApplier
    from snorkel.labeling.model import LabelModel
except ImportError as exc:
    raise ImportError(
        "Missing project dependencies. Install them with: pip install -r requirements.txt"
    ) from exc


NEG = 0
POS = 1
ABSTAIN = -1


# -----------------------------
# Text preprocessing
# -----------------------------
AR_DIACRITICS = regex.compile(r"[\p{Mn}\u064B-\u065F\u0670\u06D6-\u06ED]")
URL_RE = re.compile(r"http\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+", flags=re.UNICODE)
HASHTAG_RE = re.compile(r"#\w+", flags=re.UNICODE)
RT_RE = re.compile(r"^RT\s+|RT\s+@", flags=re.IGNORECASE)


def normalize_ar(text: str) -> str:
    text = str(text).strip()
    text = AR_DIACRITICS.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"\s+", " ", text)
    return text


def clean_social(text: str) -> str:
    t = str(text)
    t = RT_RE.sub("", t)
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = HASHTAG_RE.sub(" ", t)
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def prep(text: str) -> str:
    return normalize_ar(clean_social(text))


# -----------------------------
# Lexicons
# -----------------------------
POS_WORDS = {
    "ممتاز", "رائع", "جميل", "حلو", "عظيم", "مذهل", "فنان", "ابداع", "ابداعك", "احسنت", "اشكرك", "شكرا",
    "تسلم", "بارك", "مبروك", "الله يوفق", "الله يسعدك", "كفو", "بيض الله وجهك", "صح لسانك", "احسنتي"
}
NEG_WORDS = {
    "سيء", "سيئ", "رديء", "قبيح", "فاشل", "غبي", "كذاب", "كذوب", "خايس", "معفن", "قرف", "مقرف", "فضيحه",
    "فشل", "كريه", "حسبي الله", "لا حول ولا قوة", "لعنه", "لعنة"
}
NEGATION = {"مو", "مش", "ليس", "ما", "بدون", "لا"}

POS_EMOJI = {"💚", "❤️", "😍", "😊", "😁", "👍", "🎉", "✨", "👏", "😄"}
NEG_EMOJI = {"😡", "😠", "💔", "😢", "😭", "👎", "🤮", "😞", "😤"}

POS_WORDS_N = {prep(w) for w in POS_WORDS}
NEG_WORDS_N = {prep(w) for w in NEG_WORDS}


def contains_any(text: str, vocab: set) -> bool:
    return any(w and w in text for w in vocab)


def has_negation_near(text: str, target: str, window: int = 2) -> bool:
    toks = text.split()
    for i, tok in enumerate(toks):
        if tok == target:
            left = toks[max(0, i - window):i]
            if any(n in left for n in NEGATION):
                return True
    return False


# -----------------------------
# Labeling Functions
# -----------------------------
@labeling_function()
def lf_pos_words(x):
    return POS if contains_any(x.text_norm, POS_WORDS_N) else ABSTAIN


@labeling_function()
def lf_neg_words(x):
    return NEG if contains_any(x.text_norm, NEG_WORDS_N) else ABSTAIN


@labeling_function()
def lf_pos_emoji(x):
    return POS if any(e in x.text for e in POS_EMOJI) else ABSTAIN


@labeling_function()
def lf_neg_emoji(x):
    return NEG if any(e in x.text for e in NEG_EMOJI) else ABSTAIN


@labeling_function()
def lf_strong_pos_phrase(x):
    t = x.text_norm
    if "الله يوفق" in t or "الله يسعد" in t or "بيض الله وجهك" in t or "صح لسانك" in t:
        return POS
    return ABSTAIN


@labeling_function()
def lf_strong_neg_phrase(x):
    t = x.text_norm
    if "حسبي الله" in t or "لعنه" in t or "لعنة" in t or "فضيحه" in t:
        return NEG
    return ABSTAIN


@labeling_function()
def lf_negation_flip_pos(x):
    toks = x.text_norm.split()
    for w in POS_WORDS_N:
        if w in toks and has_negation_near(x.text_norm, w, window=2):
            return NEG
    return ABSTAIN


@labeling_function()
def lf_negation_flip_neg(x):
    toks = x.text_norm.split()
    for w in NEG_WORDS_N:
        if w in toks and has_negation_near(x.text_norm, w, window=2):
            return POS
    return ABSTAIN


LFS = [
    lf_pos_words,
    lf_neg_words,
    lf_pos_emoji,
    lf_neg_emoji,
    lf_strong_pos_phrase,
    lf_strong_neg_phrase,
    lf_negation_flip_pos,
    lf_negation_flip_neg,
]


def load_splits(outputs_dir: str, text_col: str, label_col: str):
    unlabeled_path = os.path.join(outputs_dir, "unlabeled_pool.csv")
    test_path = os.path.join(outputs_dir, "test_set.csv")
    gold_path = os.path.join(outputs_dir, "small_gold_train.csv")

    for p in [unlabeled_path, test_path, gold_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing '{p}'. Run 01_split_data.py first, or check --outputs path.")

    unlabeled_df = pd.read_csv(unlabeled_path).dropna().reset_index(drop=True)
    test_df = pd.read_csv(test_path).dropna().reset_index(drop=True)
    gold_df = pd.read_csv(gold_path).dropna().reset_index(drop=True)

    unlabeled_df[text_col] = unlabeled_df[text_col].astype(str)
    test_df[text_col] = test_df[text_col].astype(str)
    test_df[label_col] = test_df[label_col].astype(int)
    gold_df[text_col] = gold_df[text_col].astype(str)
    gold_df[label_col] = gold_df[label_col].astype(int)

    unlabeled_df["text_norm"] = unlabeled_df[text_col].apply(prep)
    test_df["text_norm"] = test_df[text_col].apply(prep)
    gold_df["text_norm"] = gold_df[text_col].apply(prep)
    return unlabeled_df, test_df, gold_df


def build_weak_train(unlabeled_df: pd.DataFrame, threshold: float, seed: int, outputs_dir: str):
    applier = PandasLFApplier(lfs=LFS)
    L = applier.apply(unlabeled_df)

    coverage = float((L != ABSTAIN).any(axis=1).mean())
    per_lf_coverage = {lf.name: float((L[:, i] != ABSTAIN).mean()) for i, lf in enumerate(LFS)}
    print(f"LF coverage: {coverage:.4f}")

    label_model = LabelModel(cardinality=2, verbose=False)
    label_model.fit(L_train=L, n_epochs=400, log_freq=100, seed=seed)

    probs = label_model.predict_proba(L)
    preds = label_model.predict(L)

    tmp = unlabeled_df.copy()
    tmp["weak_label"] = preds
    tmp["weak_conf"] = np.max(probs, axis=1)

    mask = (L != ABSTAIN).any(axis=1) & (tmp["weak_conf"] >= threshold)
    weak_train = tmp.loc[mask, ["text_norm", "weak_label", "weak_conf"]].reset_index(drop=True)

    before_path = os.path.join(outputs_dir, "weak_train_before_balancing.csv")
    weak_train.to_csv(before_path, index=False, encoding="utf-8-sig")

    vc = weak_train["weak_label"].value_counts()
    if len(vc) < 2:
        raise RuntimeError(
            "Weak labels collapsed to a single class. Lower --threshold or expand labeling rules."
        )

    min_count = int(vc.min())
    balanced = []
    for lab in [0, 1]:
        part = weak_train[weak_train["weak_label"] == lab]
        balanced.append(part.sample(n=min_count, random_state=seed))
    weak_train_bal = pd.concat(balanced, axis=0).sample(frac=1, random_state=seed).reset_index(drop=True)

    after_path = os.path.join(outputs_dir, "weak_train_balanced.csv")
    weak_train_bal.to_csv(after_path, index=False, encoding="utf-8-sig")

    lf_summary_df = pd.DataFrame(
        {
            "labeling_function": [lf.name for lf in LFS],
            "coverage": [per_lf_coverage[lf.name] for lf in LFS],
        }
    )
    lf_summary_df.to_csv(os.path.join(outputs_dir, "lf_coverage_summary.csv"), index=False, encoding="utf-8-sig")

    weak_stats = {
        "lf_coverage": coverage,
        "threshold": threshold,
        "weak_before_count": int(len(weak_train)),
        "weak_after_count": int(len(weak_train_bal)),
        "weak_before_label_distribution": {str(int(k)): int(v) for k, v in vc.sort_index().to_dict().items()},
        "per_lf_coverage": per_lf_coverage,
    }

    print(f"Weak train before balancing: {weak_train.shape}")
    print("Weak label distribution (before):")
    print(vc.sort_index().to_string())
    print(f"Weak train after balancing: {weak_train_bal.shape}")
    print("Weak label distribution (after):")
    print(weak_train_bal["weak_label"].value_counts().sort_index().to_string())

    return weak_train_bal, weak_stats


def compute_metrics(y_true, y_pred, y_prob):
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_predict(model_name, train_df, train_label_col, test_df, label_col, max_features):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(train_df["text_norm"])
    y_train = train_df[train_label_col].astype(int)

    X_test = vectorizer.transform(test_df["text_norm"])
    y_test = test_df[label_col].astype(int)

    clf = LogisticRegression(max_iter=3000)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, pred, proba)
    report = classification_report(y_test, pred, digits=4, zero_division=0)
    cm = confusion_matrix(y_test, pred)

    pred_df = test_df.copy()
    pred_df["predicted_label"] = pred
    pred_df["predicted_prob_positive"] = proba
    pred_df["model_name"] = model_name

    return metrics, report, cm, pred_df


def save_text(path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def parse_args():
    p = argparse.ArgumentParser(description="Weak Supervision training with Snorkel + TF-IDF + Logistic Regression.")
    p.add_argument("--outputs", default="outputs", help="Output folder created by 01_split_data.py (default: outputs/)")
    p.add_argument("--text-col", default="text", help="Text column name (default: text)")
    p.add_argument("--label-col", default="Sentiment", help="Label column name (default: Sentiment)")
    p.add_argument("--threshold", type=float, default=0.55, help="Weak label confidence threshold (default: 0.55)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--max-features", type=int, default=60000, help="TF-IDF max features (default: 60000)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.outputs, exist_ok=True)
    outputs_dir = Path(args.outputs)

    unlabeled_df, test_df, gold_df = load_splits(args.outputs, args.text_col, args.label_col)
    weak_train_df, weak_stats = build_weak_train(
        unlabeled_df=unlabeled_df,
        threshold=args.threshold,
        seed=args.seed,
        outputs_dir=args.outputs,
    )

    combined_df = pd.concat(
        [
            weak_train_df[["text_norm", "weak_label"]].rename(columns={"weak_label": args.label_col}),
            gold_df[["text_norm", args.label_col]],
        ],
        axis=0,
        ignore_index=True,
    ).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    runs = [
        ("weak_supervision", weak_train_df, "weak_label"),
        ("baseline_gold", gold_df, args.label_col),
        ("combined_weak_plus_gold", combined_df, args.label_col),
    ]

    all_metrics = []
    text_blocks = [
        "Arabic Weak Supervision Project — Metrics Summary\n",
        "================================================\n\n",
        f"LF coverage: {weak_stats['lf_coverage']:.4f}\n",
        f"Weak confidence threshold: {args.threshold}\n\n",
    ]
    confusion_text = ["Confusion Matrices\n", "==================\n\n"]
    predictions_dir = outputs_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    for model_name, train_df, train_label_col in runs:
        metrics, report, cm, pred_df = train_predict(
            model_name=model_name,
            train_df=train_df,
            train_label_col=train_label_col,
            test_df=test_df,
            label_col=args.label_col,
            max_features=args.max_features,
        )
        metrics_row = {
            "model": model_name,
            "train_size": int(len(train_df)),
            **metrics,
        }
        all_metrics.append(metrics_row)

        text_blocks.append(f"{model_name}\n")
        text_blocks.append("-" * len(model_name) + "\n")
        text_blocks.append(f"Train size: {len(train_df)}\n")
        for k, v in metrics.items():
            text_blocks.append(f"{k}: {v:.4f}\n")
        text_blocks.append("\n")
        text_blocks.append(report + "\n\n")

        confusion_text.append(f"{model_name}\n")
        confusion_text.append(str(cm))
        confusion_text.append("\n\n")

        pred_df.to_csv(predictions_dir / f"{model_name}_predictions.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
            outputs_dir / f"confusion_matrix_{model_name}.csv", encoding="utf-8-sig"
        )

    metrics_df = pd.DataFrame(all_metrics).sort_values(by="f1_macro", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(outputs_dir / "model_metrics_summary.csv", index=False, encoding="utf-8-sig")

    experiment_summary = {
        "seed": args.seed,
        "threshold": args.threshold,
        "text_col": args.text_col,
        "label_col": args.label_col,
        "test_size": int(len(test_df)),
        "gold_size": int(len(gold_df)),
        "unlabeled_size": int(len(unlabeled_df)),
        "weak_stats": weak_stats,
        "best_model_by_f1_macro": metrics_df.iloc[0]["model"] if not metrics_df.empty else None,
    }
    with open(outputs_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, ensure_ascii=False, indent=2)

    save_text(str(outputs_dir / "metrics_summary.txt"), "".join(text_blocks))
    save_text(str(outputs_dir / "confusion_matrices.txt"), "".join(confusion_text))

    print("\nDone.")
    print(f"Saved: {outputs_dir / 'weak_train_before_balancing.csv'}")
    print(f"Saved: {outputs_dir / 'weak_train_balanced.csv'}")
    print(f"Saved: {outputs_dir / 'model_metrics_summary.csv'}")
    print(f"Saved: {outputs_dir / 'metrics_summary.txt'}")
    print(f"Saved: {outputs_dir / 'experiment_summary.json'}")
