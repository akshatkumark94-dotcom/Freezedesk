"""Train and test the mule-account model (FreezeDesk Involvement Score).

Usage:  python -m freezedesk.train data/raw

Reads data/processed/features.parquet (from build_features) and
data/raw/train_labels.parquet. test_accounts.parquet has no public labels,
so we test on held-out labelled accounts, two ways:
  * time split  : train on older accounts, test on the newest 20% (how a bank would use it)
  * random split: stratified 80/20 (comparable with published numbers)
The alert threshold is picked on a validation slice of the TRAINING data,
never on the test data.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

FEATS = Path("data/processed/features.parquet")
REPORTS = Path("reports")
SEED = 42
PUBLISHED = {"XGBoost (arXiv 2610.21314)": {"roc_auc": 0.9541, "pr_auc": 0.7324},
             "LightGBM (arXiv 2610.21314)": {"roc_auc": 0.9479, "pr_auc": 0.7325},
             "RelGNN (arXiv 2610.21314)": {"roc_auc": 0.9848, "pr_auc": 0.8598}}


def load(raw: Path) -> pd.DataFrame:
    f = pd.read_parquet(FEATS)
    y = pd.read_parquet(raw / "train_labels.parquet", columns=["account_id", "is_mule"])
    df = f.merge(y, on="account_id", how="inner")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if c not in ("account_id", "_gender"):
            df[c] = df[c].astype("category")
    df["product_code"] = df["product_code"].astype("category")
    return df


def xcols(df):
    return [c for c in df.columns if c not in ("account_id", "is_mule") and not c.startswith("_")]


def pick_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1[:-1].argmax()])


def fit_models(Xtr, ytr, Xva, yva):
    spw = (ytr == 0).sum() / max(ytr.sum(), 1)
    xm = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6,
                           subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
                           scale_pos_weight=spw, tree_method="hist", enable_categorical=True,
                           eval_metric="aucpr", early_stopping_rounds=100,
                           random_state=SEED, n_jobs=-1)
    xm.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    lm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                            scale_pos_weight=spw, random_state=SEED, n_jobs=-1, verbose=-1)
    lm.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
           callbacks=[lgb.early_stopping(100, verbose=False)])
    return {"xgboost": xm, "lightgbm": lm}


def evaluate(y, p, thr, alert_budget=0.01):
    flag = p >= thr
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    k = max(int(len(p) * alert_budget), 1)
    top = np.argsort(-p)[:k]
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "threshold": round(thr, 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
        "mules_caught": tp, "mules_missed": fn,
        "innocent_accounts_held": fp,
        "false_alarm_rate": round(fp / max(int((y == 0).sum()), 1), 5),
        f"precision_top_{alert_budget:.0%}": round(float(y[top].mean()), 4),
        "test_accounts": int(len(y)), "test_mules": int(y.sum()),
    }


def fairness(df_te, y, p, thr):
    rows = []
    for col in ("_gender", "rural_branch"):
        for g, idx in df_te.groupby(col, observed=True).groups.items():
            m = df_te.index.get_indexer(idx)
            yy, ff = y[m], p[m] >= thr
            neg = max(int((yy == 0).sum()), 1)
            rows.append({"group": f"{col.strip('_')}={g}", "accounts": len(m),
                         "false_alarm_rate": round(int((ff & (yy == 0)).sum()) / neg, 5),
                         "recall": round(int((ff & (yy == 1)).sum()) / max(int(yy.sum()), 1), 4)})
    return rows


def run_split(name, df, tr_idx, te_idx):
    cols = xcols(df)
    tr, te = df.loc[tr_idx], df.loc[te_idx].reset_index(drop=True)
    tr_, va = train_test_split(tr, test_size=0.15, stratify=tr["is_mule"], random_state=SEED)
    models = fit_models(tr_[cols], tr_["is_mule"], va[cols], va["is_mule"])
    out, y = {}, te["is_mule"].to_numpy()
    for mname, m in models.items():
        thr = pick_threshold(va["is_mule"], m.predict_proba(va[cols])[:, 1])
        p = m.predict_proba(te[cols])[:, 1]
        out[mname] = evaluate(y, p, thr)
        if mname == "xgboost":
            out[mname]["fairness"] = fairness(te, y, p, thr)
            best = m
    print(f"\n[{name}]")
    print(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "fairness"}
                        for k, v in out.items()}).to_string())
    return out, best, te[cols]


def main(raw="data/raw"):
    raw = Path(raw)
    REPORTS.mkdir(exist_ok=True)
    df = load(raw)
    print(f"{len(df):,} labelled accounts, {int(df.is_mule.sum()):,} mules "
          f"({df.is_mule.mean():.2%}), {len(xcols(df))} features")

    order = df.sort_values("_open_date").index
    cut = int(len(order) * 0.8)
    res_time, model, Xte = run_split("time split: newest 20% of accounts", df, order[:cut], order[cut:])
    tr, te = train_test_split(df.index, test_size=0.2, stratify=df["is_mule"], random_state=SEED)
    res_rand, _, _ = run_split("random stratified 80/20", df, tr, te)

    report = {"time_split": res_time, "random_split": res_rand, "published_baselines": PUBLISHED}
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2))
    Path("models").mkdir(exist_ok=True)
    model.save_model("models/xgb_time_split.json")

    # SHAP values from XGBoost itself (avoids shap/xgboost version clashes)
    contrib = model.get_booster().predict(
        xgb.DMatrix(Xte, enable_categorical=True), pred_contribs=True)[:, :-1]
    imp = (pd.Series(np.abs(contrib).mean(0), index=Xte.columns)
           .sort_values(ascending=False).rename("mean_abs_shap"))
    imp.to_csv(REPORTS / "shap_importance.csv")
    print("\nTop 15 signals (mean |SHAP|):\n" + imp.head(15).to_string())

    unl = pd.read_parquet(raw / "test_accounts.parquet")
    f = pd.read_parquet(FEATS)
    for c in f.select_dtypes(include=["object", "string"]).columns:
        if c not in ("account_id", "_gender"):
            f[c] = pd.Categorical(f[c], categories=df[c].cat.categories)
    f["product_code"] = pd.Categorical(f["product_code"], categories=df["product_code"].cat.categories)
    u = unl.merge(f, on="account_id", how="left")
    u["mule_score"] = model.predict_proba(u[xcols(df)])[:, 1]
    u[["account_id", "mule_score"]].to_csv("data/processed/test_account_scores.csv", index=False)
    print("\nSaved reports/metrics.json, reports/shap_importance.csv, "
          "models/xgb_time_split.json, data/processed/test_account_scores.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
