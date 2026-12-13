"""Recompute cross-validation scores for different ways of combining the models,
from the out-of-fold predictions a training run already saved (no retraining).

Usage:  python -m freezedesk.blend --tag v5

The rule decided in advance is the plain average of all models ("average of all").
The other rows are shown for insight; picking the best row after seeing it would be
choosing on test data, so quote "average of all" unless a rule is fixed beforehand.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = ["xgboost", "lightgbm", "catboost"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    o = pd.read_parquet(Path(a.processed) / f"oof_predictions{sfx}.parquet")
    models = [m for m in MODELS if m in o]
    rows = []

    def add(name, score_fn):
        per = []
        for f, d in o.groupby("fold"):
            s = score_fn(d)
            per.append((roc_auc_score(d.is_mule, s), average_precision_score(d.is_mule, s)))
        per = np.array(per)
        rows.append({"combination": name, "roc_auc": per[:, 0].mean(), "roc_sd": per[:, 0].std(ddof=1),
                     "pr_auc": per[:, 1].mean(), "pr_sd": per[:, 1].std(ddof=1)})

    for m in models:
        add(m + " alone", lambda d, m=m: d[m].to_numpy())
    for k in range(2, len(models) + 1):
        for c in combinations(models, k):
            label = "average of all" if k == len(models) else "average: " + " + ".join(c)
            add(label, lambda d, c=c: d[list(c)].mean(axis=1).to_numpy())
    if len(models) > 1:
        add("rank average of all", lambda d: np.mean([rankdata(d[m]) for m in models], axis=0))
    if "ensemble" in o:
        add("ensemble as trained", lambda d: d["ensemble"].to_numpy())

    t = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    print(f"Out-of-fold results for run '{a.tag}' ({o['fold'].nunique()} folds, {len(o):,} accounts)\n")
    print(t.to_string(index=False, formatters={c: "{:.4f}".format for c in ("roc_auc", "roc_sd", "pr_auc", "pr_sd")}))
    print("\nPaper (arXiv 2610.21314): LightGBM PR-AUC 0.7325, XGBoost 0.7324, RelGNN 0.8598")
    out = Path("reports") / f"blend{sfx}.json"
    out.write_text(json.dumps(t.to_dict(orient="records"), indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
