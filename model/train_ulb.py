"""
Train a model on the ULB credit card fraud dataset (creditcard.csv).
Dataset reference: https://www.kaggle.com/mlg-ulb/creditcardfraud

Expect a CSV at ULB_DATA_PATH (default: /app/data/creditcard.csv) with columns:
- Time, V1..V28, Amount, Class

Outputs:
- /app/model/artifacts/ulb_model.joblib
- /app/model/artifacts/ulb_metrics.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = int(os.getenv("SEED", "42"))
DATA_PATH = Path(os.getenv("ULB_DATA_PATH", "/app/data/creditcard.csv"))
ARTIFACT_PATH = Path(os.getenv("ULB_MODEL_PATH", "/app/model/artifacts/ulb_model.joblib"))


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"ULB dataset not found at {path}. Download creditcard.csv and place it there.")
    df = pd.read_csv(path)
    expected_cols = {"Time", "Amount", "Class"} | {f"V{i}" for i in range(1, 29)}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in dataset: {sorted(missing)}")
    return df


def build_pipeline(feature_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_cols)],
        remainder="drop",
    )
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline(steps=[("pre", pre), ("clf", clf)])


def main():
    print(f"Loading ULB dataset from {DATA_PATH}")
    df = load_dataset(DATA_PATH)
    feature_cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    X = df[feature_cols]
    y = df["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    pipe = build_pipeline(feature_cols)
    print("Fitting ULB model...")
    pipe.fit(X_train, y_train)

    print("Evaluating on holdout...")
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_proba))
    pr_auc = float(average_precision_score(y_test, y_proba))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision@0.5": float(precision),
        "recall@0.5": float(recall),
        "f1@0.5": float(f1),
        "samples": int(len(df)),
        "positive_rate": float(y.mean()),
    }

    for k, v in metrics.items():
        print(f"{k}: {v}")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ARTIFACT_PATH)
    print(f"Saved ULB model to {ARTIFACT_PATH}")

    metrics_path = ARTIFACT_PATH.with_name("ulb_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()

