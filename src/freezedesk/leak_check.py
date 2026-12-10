"""Leak check: do mule accounts simply 'go quiet' after they are flagged?

Usage:  python -m freezedesk.leak_check data/raw [--features data/processed/features.parquet]

Uses the ORIGINAL (no cutoff) features file. Prints:
  1. When each mule's last transaction happened compared with its flag date.
  2. How 'last activity' differs between mules and normal accounts.
  3. A quick LightGBM test with and without the time-extent signals.
If removing those signals costs a lot, the model was partly learning
"this account stopped", not "this account behaves like a mule".
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

SUSPECT = ["span_days", "active_days", "account_age_days", "days_since_kyc",
           "days_since_mobile_update", "days_since_address_update", "relationship_days"]


def quick_score(df, cols):
    X, y = df[cols], df["is_mule"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=42,
                           scale_pos_weight=(ytr == 0).sum() / ytr.sum())
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, p), average_precision_score(yte, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="data/raw")
    ap.add_argument("--features", default="data/processed/features.parquet")
    a = ap.parse_args()

    f = pd.read_parquet(a.features)
    lab = pd.read_parquet(Path(a.raw) / "train_labels.parquet", columns=["account_id", "is_mule", "mule_flag_date"])
    df = f.merge(lab, on="account_id")
    opened = pd.to_datetime(df["_open_date"])
    df["last_tx"] = opened + pd.to_timedelta(df["days_open_to_first_tx"] + df["span_days"] - 1, unit="D")
    df["flag"] = pd.to_datetime(df["mule_flag_date"], errors="coerce")
    data_end = df["last_tx"].max()

    print("=== 1. Mules: last transaction vs flag date ===")
    m = df[df.is_mule == 1]
    print(f"mules: {len(m):,}   with a flag date: {m.flag.notna().sum():,}")
    gap = (m["last_tx"] - m["flag"]).dt.days.dropna()
    if len(gap):
        bins = pd.cut(gap, [-10**5, -1, 7, 30, 90, 10**5],
                      labels=["stopped BEFORE flag", "0-7 days after", "8-30 days after", "31-90 days after", ">90 days after"])
        print(bins.value_counts(normalize=True).sort_index().map("{:.1%}".format).to_string())
        print(f"median days from flag to last transaction: {gap.median():.0f}")

    print("\n=== 2. Days from last transaction to end of data ===")
    df["idle_days"] = (data_end - df["last_tx"]).dt.days
    print(df.groupby("is_mule")["idle_days"].describe()[["50%", "mean"]]
          .rename(index={0: "normal", 1: "mule"}).round(0).to_string())

    print("\n=== 3. Quick model test (random split, LightGBM) ===")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if c not in ("account_id", "_gender", "mule_flag_date"):
            df[c] = df[c].astype("category")
    df["product_code"] = df["product_code"].astype("category")
    base = [c for c in f.columns if c != "account_id" and not c.startswith("_")]
    rows = [("all signals", base),
            ("without span/active days", [c for c in base if c not in SUSPECT[:2]]),
            ("without all time-extent/date signals", [c for c in base if c not in SUSPECT])]
    for name, cols in rows:
        roc, pr = quick_score(df, cols)
        print(f"{name:40s} ROC-AUC {roc:.4f}   PR-AUC {pr:.4f}")
    print("\nHow to read: a big drop in step 3, or mules mostly going idle right after the flag in step 1, "
          "means the old score was inflated. Use --cutoff features for the honest score.")


if __name__ == "__main__":
    main()
