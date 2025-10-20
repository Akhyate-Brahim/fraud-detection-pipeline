"""
Training script to build a simple fraud detection model on synthetic data.
Saves a scikit-learn Pipeline (preprocessing + classifier) to model/artifacts/model.joblib.
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)


RANDOM_SEED = int(os.getenv("SEED", "42"))
N_SAMPLES = int(os.getenv("N_SAMPLES", "50000"))
ARTIFACT_PATH = Path(os.getenv("MODEL_PATH", "/app/model/artifacts/model.joblib"))


def synthesize_dataset(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    amount = rng.gamma(shape=2.0, scale=50.0, size=n)  # skewed positive
    country = rng.choice(["US", "FR", "DE", "NG", "CN", "BR", "GB"], size=n, p=[0.35, 0.15, 0.1, 0.05, 0.1, 0.1, 0.15])
    merchant_category = rng.choice(["grocery", "electronics", "fashion", "fuel", "travel", "gaming"], size=n)
    card_present = rng.choice([True, False], size=n, p=[0.8, 0.2])
    entry_mode = rng.choice(["chip", "swipe", "online", "tap"], size=n)
    hour = rng.integers(0, 24, size=n)
    day_of_week = rng.integers(0, 7, size=n)
    user_tenure_days = rng.gamma(5.0, 20.0, size=n)
    num_prev_transactions_24h = rng.poisson(3.0, size=n)
    num_chargebacks = rng.poisson(0.2, size=n)
    device_trust_score = np.clip(rng.normal(loc=0.7, scale=0.15, size=n), 0.0, 1.0)

    # Fraud propensity function (not real, for demo)
    base = (
        0.004 * amount
        + 0.8 * (country == "NG").astype(float)
        + 0.6 * (country == "CN").astype(float)
        + 0.5 * (entry_mode == "online").astype(float)
        + 0.7 * (~card_present).astype(float)
        + 0.3 * (merchant_category == "gaming").astype(float)
        + 0.2 * (num_chargebacks > 0).astype(float)
        + 0.1 * (num_prev_transactions_24h > 10).astype(float)
        + 0.25 * ((hour >= 1) & (hour <= 5)).astype(float)
        - 1.2 * device_trust_score
        - 0.0005 * user_tenure_days
    )
    noise = rng.normal(0, 0.5, size=n)
    logit = base + noise - 2.5  # shift to keep overall fraud rate reasonable
    prob = 1 / (1 + np.exp(-logit))
    is_fraud = rng.binomial(1, np.clip(prob, 0.001, 0.999))

    df = pd.DataFrame(
        {
            "amount": amount,
            "country": country,
            "merchant_category": merchant_category,
            "card_present": card_present,
            "entry_mode": entry_mode,
            "hour": hour,
            "day_of_week": day_of_week,
            "user_tenure_days": user_tenure_days,
            "num_prev_transactions_24h": num_prev_transactions_24h,
            "num_chargebacks": num_chargebacks,
            "device_trust_score": device_trust_score,
            "label": is_fraud,
        }
    )
    return df


def build_pipeline() -> Pipeline:
    numeric_features = [
        "amount",
        "hour",
        "day_of_week",
        "user_tenure_days",
        "num_prev_transactions_24h",
        "num_chargebacks",
        "device_trust_score",
        "card_present",  # treat boolean as numeric 0/1
    ]
    categorical_features = ["country", "merchant_category", "entry_mode"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    clf = LogisticRegression(max_iter=1000)
    pipe = Pipeline(steps=[("pre", preprocessor), ("clf", clf)])
    return pipe


def main():
    print(f"Generating synthetic data: n={N_SAMPLES}")
    df = synthesize_dataset(N_SAMPLES, RANDOM_SEED)
    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    pipeline = build_pipeline()
    print("Fitting model on training split...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on holdout split...")
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_proba))
    pr_auc = float(average_precision_score(y_test, y_proba))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    pos_rate = float(y.mean())

    metrics = {
        "samples": int(len(df)),
        "positive_rate": pos_rate,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision@0.5": float(precision),
        "recall@0.5": float(recall),
        "f1@0.5": float(f1),
    }

    for k, v in metrics.items():
        print(f"{k}: {v}")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_PATH)
    print(f"Saved model to {ARTIFACT_PATH}")

    # Save metrics next to the artifact for visibility
    try:
        import json

        metrics_path = ARTIFACT_PATH.with_name("metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: failed to write metrics.json: {exc}")


if __name__ == "__main__":
    main()
