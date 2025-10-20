#!/usr/bin/env python3
"""
Stream the ULB credit card dataset (creditcard.csv) into the API.

Usage:
  python scripts/stream_ulb.py --path data/creditcard.csv --api http://localhost:8000 --rate 20

Options:
  --path: path to creditcard.csv (downloaded separately)
  --api: base URL of the API (default http://localhost:8000)
  --rate: rows per second (default 10)
  --limit: max rows to send (default unlimited)
  --shuffle: shuffle before streaming (default False)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests


def iter_rows(path: Path, shuffle: bool):
    df = pd.read_csv(path)
    cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if shuffle:
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    else:
        df = df.sort_values("Time").reset_index(drop=True)
    for _, row in df.iterrows():
        payload = {c: float(row[c]) for c in cols}
        yield payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--api", type=str, default="http://localhost:8000")
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    url = args.api.rstrip("/") + "/predict/ulb"
    delay = 1.0 / max(args.rate, 0.001)

    print(f"Streaming to {url} at ~{args.rate} rows/sec")
    count = 0
    session = requests.Session()
    for payload in iter_rows(args.path, args.shuffle):
        try:
            r = session.post(url, json=payload, timeout=5)
            if r.status_code >= 300:
                print(f"Error {r.status_code}: {r.text[:200]}")
        except Exception as exc:  # noqa: BLE001
            print(f"Request failed: {exc}")
        count += 1
        if args.limit and count >= args.limit:
            break
        time.sleep(delay)
    print(f"Done. Sent {count} rows.")


if __name__ == "__main__":
    main()

