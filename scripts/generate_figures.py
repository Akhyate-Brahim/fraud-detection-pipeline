#!/usr/bin/env python3
from __future__ import annotations

"""
Generate figures (EDA + ROC/PR curves) for synthetic data and optionally for the
ULB creditcard dataset if present.

Outputs PNGs under reports/figures/{synth|ulb}/

Usage examples:
  python scripts/generate_figures.py --all
  python scripts/generate_figures.py --synth --n 50000
  python scripts/generate_figures.py --ulb --ulb-path data/creditcard.csv
"""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    classification_report,
)

from model.train import synthesize_dataset, build_pipeline, RANDOM_SEED
from model.train_ulb import load_dataset as ulb_load_dataset, build_pipeline as ulb_build_pipeline


FIG_ROOT = Path("reports/figures")
FIG_SYNTH = FIG_ROOT / "synth"
FIG_ULB = FIG_ROOT / "ulb"


def ensure_dirs():
    FIG_SYNTH.mkdir(parents=True, exist_ok=True)
    FIG_ULB.mkdir(parents=True, exist_ok=True)


def savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def eda_synth(df: pd.DataFrame):
    # Class distribution
    plt.figure(figsize=(4, 3))
    sns.countplot(x="label", data=df)
    plt.title("Class Distribution (Synthetic)")
    savefig(FIG_SYNTH / "class_distribution.png")

    # Histograms
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df["amount"], bins=50, ax=axes[0])
    axes[0].set_title("Amount")
    sns.histplot(df["device_trust_score"], bins=30, ax=axes[1])
    axes[1].set_title("Device Trust Score")
    savefig(FIG_SYNTH / "dists_amount_trust.png")

    # Categorical counts
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.countplot(y="country", data=df, ax=axes[0])
    axes[0].set_title("Country")
    sns.countplot(y="merchant_category", data=df, ax=axes[1])
    axes[1].set_title("Category")
    sns.countplot(y="entry_mode", data=df, ax=axes[2])
    axes[2].set_title("Entry Mode")
    savefig(FIG_SYNTH / "categoricals.png")

    # Correlations
    num_cols = [
        "amount",
        "hour",
        "day_of_week",
        "user_tenure_days",
        "num_prev_transactions_24h",
        "num_chargebacks",
        "device_trust_score",
        "card_present",
        "label",
    ]
    corr = df[num_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (Synthetic)")
    savefig(FIG_SYNTH / "corr_heatmap.png")


def model_figures_synth(df: pd.DataFrame):
    X = df.drop(columns=["label"])  # noqa: N806
    y = df["label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve (Synthetic)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig(FIG_SYNTH / "roc.png")

    # PR
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, label=f"PR AUC = {pr:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (Synthetic)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig(FIG_SYNTH / "pr.png")

    # Text report
    report = classification_report(y_test, y_pred, digits=3)
    (FIG_SYNTH / "classification_report.txt").write_text(report, encoding="utf-8")
    metrics = {"roc_auc": float(roc), "pr_auc": float(pr)}
    (FIG_SYNTH / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def eda_ulb(df: pd.DataFrame):
    # Class distribution
    plt.figure(figsize=(4, 3))
    sns.countplot(x="Class", data=df)
    plt.title("Class Distribution (ULB)")
    savefig(FIG_ULB / "class_distribution.png")

    # Amount histogram (log scale)
    plt.figure(figsize=(5, 4))
    sns.histplot(df["Amount"], bins=60)
    plt.yscale("log")
    plt.title("Amount (log-scaled counts)")
    savefig(FIG_ULB / "amount_loghist.png")


def model_figures_ulb(df: pd.DataFrame):
    feature_cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    X = df[feature_cols]
    y = df["Class"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    pipe = ulb_build_pipeline(feature_cols)
    pipe.fit(X_train, y_train)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve (ULB)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig(FIG_ULB / "roc.png")

    # PR
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, label=f"PR AUC = {pr:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (ULB)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    savefig(FIG_ULB / "pr.png")

    # Text report
    report = classification_report(y_test, y_pred, digits=3)
    (FIG_ULB / "classification_report.txt").write_text(report, encoding="utf-8")
    metrics = {"roc_auc": float(roc), "pr_auc": float(pr)}
    (FIG_ULB / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth", action="store_true", help="Generate synthetic figures")
    parser.add_argument("--ulb", action="store_true", help="Generate ULB figures if dataset exists")
    parser.add_argument("--all", action="store_true", help="Generate both synthetic and ULB figures")
    parser.add_argument("--n", type=int, default=50000, help="Synthetic sample size")
    parser.add_argument("--ulb-path", type=Path, default=Path("data/creditcard.csv"))
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")
    ensure_dirs()

    do_synth = args.synth or args.all or (not args.ulb and not args.synth)
    do_ulb = args.ulb or args.all

    if do_synth:
        print(f"Generating synthetic dataset n={args.n} and figures...")
        df = synthesize_dataset(args.n, RANDOM_SEED)
        eda_synth(df)
        model_figures_synth(df)
        print(f"Saved synthetic figures under {FIG_SYNTH}")

    if do_ulb:
        if not args.ulb_path.exists():
            print(f"ULB dataset not found at {args.ulb_path}; skipping ULB figures.")
        else:
            print(f"Generating ULB figures from {args.ulb_path} ...")
            df = ulb_load_dataset(args.ulb_path)
            eda_ulb(df)
            model_figures_ulb(df)
            print(f"Saved ULB figures under {FIG_ULB}")


if __name__ == "__main__":
    main()

