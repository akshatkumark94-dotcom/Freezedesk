"""Train and test the mule-account model (FreezeDesk Involvement Score).

Usage:
    python -m freezedesk.train data/raw
    python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v2
    python -m freezedesk.train data/raw --features data/processed/features_v2.parquet --tag v2_noextra --drop-extra

Reads data/processed/features.parquet (from build_features) and
data/raw/train_labels.parquet. test_accounts.parquet has no public labels,
so we test on held-out labelled accounts, two ways:
  * time split  : train on older accounts, test on the newest 20% (how a bank would use it)
  * random split: stratified 80/20 (comparable with published numbers)
The alert threshold is picked on a validation slice of the TRAINING data,
never on the test data.
"""
import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", message=".*eval_set.*")   # harmless LightGBM API notice

FEATS = Path("data/processed/features.parquet")
REPORTS = Path("reports")
SEED = 42
PUBLISHED = {"XGBoost (arXiv 2610.21314)": {"roc_auc": 0.9541, "pr_auc": 0.7324},
             "LightGBM (arXiv 2610.21314)": {"roc_auc": 0.9479, "pr_auc": 0.7325},
             "RelGNN (arXiv 2610.21314)": {"roc_auc": 0.9848, "pr_auc": 0.8598}}


EXTRA = ["cash_share", "cash_out_amt", "atm_deposit_share", "n_ips", "ip_share", "geo_spread",
         "mean_balance_after", "min_balance_after", "near_zero_balance_share", "debit_to_zero_share",
         "ip_max_accounts", "ip_mean_accounts", "n_small_shared_ips", "cash_out_ratio"]


def load(raw: Path, feats: Path = FEATS, drop=()) -> pd.DataFrame:
    f = pd.read_parquet(feats).drop(columns=[c for c in drop if c], errors="ignore")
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
                            scale_pos_weight=spw, metric="average_precision",
                            random_state=SEED, n_jobs=-1, verbose=-1)
    # early stopping must watch PR-AUC; LightGBM's default (log loss) stops far too early
    # when scale_pos_weight is used
    lm.fit(Xtr, ytr, eval_set=[(Xva, yva)],
           callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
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
    pv = {k: m.predict_proba(va[cols])[:, 1] for k, m in models.items()}
    pt = {k: m.predict_proba(te[cols])[:, 1] for k, m in models.items()}
    pv["ensemble"] = (pv["xgboost"] + pv["lightgbm"]) / 2     # simple average of both models
    pt["ensemble"] = (pt["xgboost"] + pt["lightgbm"]) / 2
    for mname in pv:
        thr = pick_threshold(va["is_mule"], pv[mname])
        p = pt[mname]
        out[mname] = evaluate(y, p, thr)
        if mname == "xgboost":
            out[mname]["fairness"] = fairness(te, y, p, thr)
            best = models[mname]
    print(f"\n[{name}]")
    print(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "fairness"}
                        for k, v in out.items()}).to_string())
    return out, best, te[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="data/raw")
    ap.add_argument("--features", default=str(FEATS))
    ap.add_argument("--tag", default="", help="suffix for report file names, e.g. v2")
    ap.add_argument("--drop-extra", action="store_true", help="ignore cash/balance/IP columns")
    ap.add_argument("--drop", default="", help="comma-separated extra columns to ignore")
    a = ap.parse_args()
    raw, feats = Path(a.raw), Path(a.features)
    sfx = f"_{a.tag}" if a.tag else ""
    drop = (EXTRA if a.drop_extra else []) + a.drop.split(",")
    REPORTS.mkdir(exist_ok=True)
    df = load(raw, feats, drop)
    print(f"Features: {feats}  dropped: {[d for d in drop if d] or 'none'}")
    print(f"{len(df):,} labelled accounts, {int(df.is_mule.sum()):,} mules "
          f"({df.is_mule.mean():.2%}), {len(xcols(df))} features")

    order = df.sort_values("_open_date").index
    cut = int(len(order) * 0.8)
    res_time, model, Xte = run_split("time split: newest 20% of accounts", df, order[:cut], order[cut:])
    tr, te = train_test_split(df.index, test_size=0.2, stratify=df["is_mule"], random_state=SEED)
    res_rand, _, _ = run_split("random stratified 80/20", df, tr, te)

    report = {"features": str(feats), "dropped": [d for d in drop if d], "n_features": len(xcols(df)),
              "time_split": res_time, "random_split": res_rand, "published_baselines": PUBLISHED}
    (REPORTS / f"metrics{sfx}.json").write_text(json.dumps(report, indent=2))
    Path("models").mkdir(exist_ok=True)
    model.save_model(f"models/xgb_time_split{sfx}.json")

    # SHAP values from XGBoost itself (avoids shap/xgboost version clashes)
    contrib = model.get_booster().predict(
        xgb.DMatrix(Xte, enable_categorical=True), pred_contribs=True)[:, :-1]
    imp = (pd.Series(np.abs(contrib).mean(0), index=Xte.columns)
           .sort_values(ascending=False).rename("mean_abs_shap"))
    imp.to_csv(REPORTS / f"shap_importance{sfx}.csv")
    print("\nTop 15 signals (mean |SHAP|):\n" + imp.head(15).to_string())

    unl = pd.read_parquet(raw / "test_accounts.parquet")
    f = pd.read_parquet(feats)
    for c in f.select_dtypes(include=["object", "string"]).columns:
        if c not in ("account_id", "_gender"):
            f[c] = pd.Categorical(f[c], categories=df[c].cat.categories)
    f["product_code"] = pd.Categorical(f["product_code"], categories=df["product_code"].cat.categories)
    u = unl.merge(f, on="account_id", how="left")
    u["mule_score"] = model.predict_proba(u[xcols(df)])[:, 1]
    u[["account_id", "mule_score"]].to_csv(f"data/processed/test_account_scores{sfx}.csv", index=False)
    print(f"\nSaved reports/metrics{sfx}.json, reports/shap_importance{sfx}.csv, "
          f"models/xgb_time_split{sfx}.json, data/processed/test_account_scores{sfx}.csv")


if __name__ == "__main__":
    main()
