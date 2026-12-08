"""XGBoost baseline with a time-based split and FreezeDesk-style metrics.

Usage:  PYTHONPATH=src python -m freezedesk.train_baseline data/raw
"""
import json
import sys
from pathlib import Path

import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

from . import config as C
from .features import build, load


def main(root: str = "data/raw") -> None:
    root = Path(root)
    feats = build(load(root, C.TX_FILE))
    labels = load(root, C.LABEL_FILE).rename(columns={v: k for k, v in C.LABEL.items()})
    df = feats.join(labels.set_index("account")["target"], how="inner")

    # time split: older 80% of accounts (by first activity) train, newest 20% test
    df = df.sort_values("first_tx")
    cut = int(len(df) * 0.8)
    X = df.drop(columns=["target", "first_tx"])
    y = df["target"].astype(int)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

    model = xgb.XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=(ytr == 0).sum() / max(ytr.sum(), 1),
        eval_metric="aucpr", n_jobs=-1,
    )
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]

    prec, rec, thr = precision_recall_curve(yte, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    best = f1[:-1].argmax()
    flagged = p >= thr[best]
    innocent_held = int((flagged & (yte.values == 0)).sum())
    out = {
        "roc_auc": roc_auc_score(yte, p),
        "pr_auc": average_precision_score(yte, p),
        "best_f1": float(f1[best]), "precision": float(prec[best]), "recall": float(rec[best]),
        "threshold": float(thr[best]),
        "innocent_accounts_held": innocent_held,
        "false_alarm_rate": innocent_held / max(int((yte == 0).sum()), 1),
        "test_accounts": int(len(yte)), "test_mules": int(yte.sum()),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/baseline_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    sv = shap.TreeExplainer(model).shap_values(Xte)
    imp = pd.Series(abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
    imp.to_csv("reports/shap_importance.csv")
    print("\nTop drivers (mean |SHAP|):\n", imp.head(10))


if __name__ == "__main__":
    main(*sys.argv[1:])
