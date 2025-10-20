#!/usr/bin/env python3
from __future__ import annotations

"""
Update README.md by injecting metrics values from generated figures.

Replaces placeholders:
  {{SYNTH_ROC_AUC}}, {{SYNTH_PR_AUC}}
  {{ULB_ROC_AUC}}, {{ULB_PR_AUC}}

Usage:
  python scripts/update_readme_metrics.py --readme README.md
"""

import argparse
import json
from pathlib import Path


def load_metrics(path: Path) -> dict[str, float] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return None


def fmt(x: float | None) -> str:
    return f"{x:.3f}" if isinstance(x, (float, int)) else "N/A"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--synth", type=Path, default=Path("reports/figures/synth/metrics.json"))
    parser.add_argument("--ulb", type=Path, default=Path("reports/figures/ulb/metrics.json"))
    args = parser.parse_args()

    synth = load_metrics(args.synth) or {}
    ulb = load_metrics(args.ulb) or {}

    content = args.readme.read_text(encoding="utf-8")

    replacements = {
        "{{SYNTH_ROC_AUC}}": fmt(synth.get("roc_auc")),
        "{{SYNTH_PR_AUC}}": fmt(synth.get("pr_auc")),
        "{{ULB_ROC_AUC}}": fmt(ulb.get("roc_auc")),
        "{{ULB_PR_AUC}}": fmt(ulb.get("pr_auc")),
    }

    for k, v in replacements.items():
        content = content.replace(k, v)

    args.readme.write_text(content, encoding="utf-8")
    print("Updated README metrics:")
    for k, v in replacements.items():
        print(f"  {k} -> {v}")


if __name__ == "__main__":
    main()

