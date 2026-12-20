"""Train and test the mule-account model (FreezeDesk Involvement Score).

Usage:
    python -m freezedesk.train data/raw --features data/processed/features_v4.parquet --tag v4

What it reports:
  * 5-fold cross-validation (mean and spread) - comparable with published numbers
  * time split: train on older accounts, test on the newest 20% (how a bank would use it)
for XGBoost, LightGBM, CatBoost (if installed) and their average (ensemble).

Options that push the score up:
  --tune 40        tune each model with Optuna (40 trials each) on the OLDEST 80% of accounts only,
                   so the time-split test stays untouched; saved to reports/params_<tag>.json
  --params FILE    reuse tuned parameters from an earlier run
  --models ...     which models go into the ensemble (default: xgboost,lightgbm,catboost)

If <features>_pairs.parquet exists (written by build_features), it also adds
out-of-fold "guilt by association" signals (see association.py).
The alert threshold is always picked on validation data, never on test data.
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
from sklearn.model_selection import StratifiedKFold, train_test_split

from .association import ASSOC2_COLS, ASSOC_COLS, Association, attach

try:
    from catboost import CatBoostClassifier
except ImportError:            # optional: pip install -e ".[boost]"
    CatBoostClassifier = None

warnings.filterwarnings("ignore", message=".*eval_set.*")   # harmless LightGBM API notice

FEATS = Path("data/processed/features.parquet")
REPORTS = Path("reports")
SEED = 42
USE = ["xgboost", "lightgbm"]       # set from --models in main()
PARAMS: dict = {}                   # tuned parameters per model (from --tune or --params)
PUBLISHED = {"XGBoost (arXiv 2610.21314)": {"roc_auc": 0.9541, "pr_auc": 0.7324},
             "LightGBM (arXiv 2610.21314)": {"roc_auc": 0.9479, "pr_auc": 0.7325},
             "RelGNN (arXiv 2610.21314)": {"roc_auc": 0.9848, "pr_auc": 0.8598}}


EXTRA = ["cash_share", "cash_out_amt", "atm_deposit_share", "n_ips", "ip_share", "geo_spread",
         "mean_balance_after", "min_balance_after", "near_zero_balance_share", "debit_to_zero_share",
         "ip_max_accounts", "ip_mean_accounts", "n_small_shared_ips", "cash_out_ratio"]


def load(raw: Path, feats: Path = FEATS, drop=(), labelled_only=True) -> pd.DataFrame:
    f = pd.read_parquet(feats).drop(columns=[c for c in drop if c], errors="ignore")
    y = pd.read_parquet(raw / "train_labels.parquet", columns=["account_id", "is_mule"])
    df = f.merge(y, on="account_id", how="inner" if labelled_only else "left")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if c not in ("account_id", "_gender"):
            df[c] = df[c].astype("category")
    df["product_code"] = df["product_code"].astype("category")
    df["aid"] = df["account_id"].str.extract(r"(\d+)$")[0].astype("int64")
    df["_branch"] = df["_branch"] if "_branch" in df else 0
    return df


def xcols(df):
    return [c for c in df.columns if c not in ("account_id", "is_mule", "aid") and not c.startswith("_")]


def pick_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1[:-1].argmax()])


MODELS = ["xgboost", "lightgbm", "catboost"]
DEFAULTS = {
    "xgboost": dict(learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.7, min_child_weight=3),
    "lightgbm": dict(learning_rate=0.03, num_leaves=63, subsample=0.8, colsample_bytree=0.7, min_child_samples=20),
    "catboost": dict(learning_rate=0.05, depth=6, l2_leaf_reg=3.0),
}


class CatModel:
    """CatBoost wrapper: categorical columns must be strings without missing values."""

    def __init__(self, params, spw):
        self.m = CatBoostClassifier(iterations=3000, eval_metric="PRAUC", od_type="Iter", od_wait=150,
                                    scale_pos_weight=spw, random_seed=SEED, verbose=0, thread_count=-1,
                                    allow_writing_files=False, **params)

    @staticmethod
    def _prep(X):
        X = X.copy()
        cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        for c in cats:
            X[c] = X[c].astype(str).fillna("NA")
        return X, cats

    def fit(self, Xtr, ytr, Xva, yva):
        a, cats = self._prep(Xtr)
        b, _ = self._prep(Xva)
        self.m.fit(a, ytr, cat_features=cats, eval_set=(b, yva), use_best_model=True)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._prep(X)[0])


def fit_one(name, Xtr, ytr, Xva, yva, params=None):
    spw = (ytr == 0).sum() / max(ytr.sum(), 1)
    p = {**DEFAULTS[name], **(params or {})}
    if name == "xgboost":
        m = xgb.XGBClassifier(n_estimators=2000, scale_pos_weight=spw, tree_method="hist", enable_categorical=True,
                              eval_metric="aucpr", early_stopping_rounds=100, random_state=SEED, n_jobs=-1, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    elif name == "lightgbm":
        m = lgb.LGBMClassifier(n_estimators=2000, subsample_freq=1, scale_pos_weight=spw,
                               metric="average_precision", random_state=SEED, n_jobs=-1, verbose=-1, **p)
        # early stopping must watch PR-AUC; LightGBM's default (log loss) stops far too early
        # when scale_pos_weight is used
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    else:
        m = CatModel(p, spw).fit(Xtr, ytr, Xva, yva)
    return m


def fit_models(Xtr, ytr, Xva, yva):
    return {n: fit_one(n, Xtr, ytr, Xva, yva, PARAMS.get(n)) for n in USE}


def ensemble(probs: dict, members=None) -> np.ndarray:
    """Simple average of the chosen models."""
    return np.mean([probs[n] for n in (members or USE)], axis=0)


SELECT = False                      # --select: let validation data drop models (off: it proved noisy)


def choose_members(y_val, pv: dict):
    """Pick the combination of models with the best PR-AUC on VALIDATION data (never test data),
    so a model that does not help cannot drag the ensemble down."""
    from itertools import combinations
    names = [n for n in USE if n in pv]
    if not SELECT:
        return names
    best, best_s = names, average_precision_score(y_val, ensemble(pv, names))
    margin = 0.005          # keep every model unless dropping some clearly helps (validation sets are noisy)
    for k in range(1, len(names)):
        for combo in combinations(names, k):
            sc = average_precision_score(y_val, ensemble(pv, combo))
            if sc > best_s + margin:
                best, best_s = list(combo), sc
    return best


def tune(df, assoc, trials):
    """Optuna search per model on the oldest 80% of accounts (an inner split of it), never on the test data."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    old = df.loc[df.sort_values("_open_date").index[: int(len(df) * 0.8)]].reset_index(drop=True)
    tr, va = train_test_split(old, test_size=0.2, stratify=old["is_mule"], random_state=SEED)
    tr, va = with_assoc(assoc, tr.reset_index(drop=True), va.reset_index(drop=True))
    cols = xcols(tr)
    tr_, es = train_test_split(tr, test_size=0.15, stratify=tr["is_mule"], random_state=SEED)
    space = {
        "xgboost": lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                                  max_depth=t.suggest_int("max_depth", 3, 10),
                                  min_child_weight=t.suggest_float("min_child_weight", 1, 20, log=True),
                                  subsample=t.suggest_float("subsample", 0.5, 1.0),
                                  colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                                  reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True)),
        "lightgbm": lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                                   num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
                                   min_child_samples=t.suggest_int("min_child_samples", 5, 200, log=True),
                                   subsample=t.suggest_float("subsample", 0.5, 1.0),
                                   colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                                   reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True)),
        "catboost": lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                                   depth=t.suggest_int("depth", 4, 9),
                                   l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True)),
    }
    best = {}
    for name in USE:
        n = trials if name != "catboost" else max(trials // 3, 5)     # CatBoost is slower per trial

        def objective(t):
            m = fit_one(name, tr_[cols], tr_["is_mule"], es[cols], es["is_mule"], space[name](t))
            return average_precision_score(va["is_mule"], m.predict_proba(va[cols])[:, 1])
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.enqueue_trial(DEFAULTS[name])      # start from the current defaults, so tuning can only help
        st.optimize(objective, n_trials=n)
        best[name] = st.best_params
        print(f"  tuned {name}: PR-AUC {st.best_value:.4f} on the inner check  ({n} trials)", flush=True)
    return best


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


def with_assoc(assoc, tr, te):
    if assoc is None:
        return tr, te
    k = lambda d: pd.DataFrame({"aid": d["aid"].to_numpy(), "y": d["is_mule"].to_numpy(),
                                "branch": d["_branch"].fillna(-1).astype("int64").to_numpy()})
    trf, tef = assoc.train_test(k(tr), k(te).drop(columns="y"))
    return attach(tr, trf), attach(te, tef)


def run_split(name, df, tr_idx, te_idx, assoc=None, verbose=True):
    tr, te = df.loc[tr_idx].reset_index(drop=True), df.loc[te_idx].reset_index(drop=True)
    tr, te = with_assoc(assoc, tr, te)
    cols = xcols(tr)
    tr_, va = train_test_split(tr, test_size=0.15, stratify=tr["is_mule"], random_state=SEED)
    models = fit_models(tr_[cols], tr_["is_mule"], va[cols], va["is_mule"])
    out, y = {}, te["is_mule"].to_numpy()
    pv = {k: m.predict_proba(va[cols])[:, 1] for k, m in models.items()}
    pt = {k: m.predict_proba(te[cols])[:, 1] for k, m in models.items()}
    members = choose_members(va["is_mule"], pv)
    pv["ensemble"] = ensemble(pv, members)
    pt["ensemble"] = ensemble(pt, members)
    for mname in pv:
        thr = pick_threshold(va["is_mule"], pv[mname])
        out[mname] = evaluate(y, pt[mname], thr)
        if mname == "ensemble":
            out[mname]["fairness"] = fairness(te, y, pt[mname], thr)
            out[mname]["members"] = members
    if verbose:
        print(f"\n[{name}]")
        print(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk not in ("fairness", "members")}
                            for k, v in out.items()}).to_string())
        print(f"ensemble uses: {', '.join(members)} (chosen on validation data)")
    preds = pd.DataFrame({"account_id": te["account_id"], "is_mule": y, **{k: v for k, v in pt.items()}})
    xm = models["xgboost"] if "xgboost" in models else fit_one("xgboost", tr_[cols], tr_["is_mule"], va[cols],
                                                               va["is_mule"])
    return out, xm, te[cols], preds


def cross_validate(df, assoc, k=5):
    rows, oof = [], []
    for f, (a, b) in enumerate(StratifiedKFold(k, shuffle=True, random_state=SEED).split(df, df["is_mule"])):
        res, _, _, pr = run_split(f"fold {f + 1}", df, df.index[a], df.index[b], assoc, verbose=False)
        oof.append(pr.assign(fold=f + 1))
        for m, r in res.items():
            rows.append({"fold": f + 1, "model": m, **{x: r[x] for x in
                         ("roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate",
                          "innocent_accounts_held", "precision_top_1%")}})
        e = res["ensemble"]
        print(f"  fold {f + 1}/{k}: ensemble ROC-AUC {e['roc_auc']:.4f}  PR-AUC {e['pr_auc']:.4f}  "
              f"[{'+'.join(e['members'])}]", flush=True)
    t = pd.DataFrame(rows)
    summary = t.drop(columns="fold").groupby("model").agg(["mean", "std"]).round(4)
    print(f"\n[{k}-fold cross-validation: mean (std)]")
    show = pd.DataFrame({m: {c: f"{summary.loc[m, (c, 'mean')]:.4f} ({summary.loc[m, (c, 'std')]:.4f})"
                             for c in ("roc_auc", "pr_auc", "precision", "recall", "f1", "false_alarm_rate")}
                         for m in summary.index})
    print(show.to_string())
    res = {m: {c: {"mean": float(summary.loc[m, (c, "mean")]), "std": float(summary.loc[m, (c, "std")])}
               for c in summary.columns.levels[0]} for m in summary.index}
    return res, pd.concat(oof, ignore_index=True)


def top_reasons(model, X, k=3):
    """Top-k signals pushing each account's score UP (XGBoost SHAP contributions)."""
    c = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]
    names = np.array(X.columns)
    order = np.argsort(-c, axis=1)[:, :k]
    out = {}
    for j in range(k):
        out[f"reason_{j + 1}"] = names[order[:, j]]
        out[f"reason_{j + 1}_impact"] = np.round(c[np.arange(len(c)), order[:, j]], 4)
    return pd.DataFrame(out)


def final_scores(raw, feats, drop, assoc, oof):
    """Score every account.
    Labelled accounts keep their honest out-of-fold score; unlabelled accounts are scored by
    models trained on all labelled data. Reasons come from the final XGBoost model."""
    allf = load(raw, feats, drop, labelled_only=False)
    lab = allf[allf["is_mule"].notna()].reset_index(drop=True)
    lab["is_mule"] = lab["is_mule"].astype(int)
    unl = allf[allf["is_mule"].isna()].reset_index(drop=True).assign(is_mule=0)
    tr, unl = with_assoc(assoc, lab, unl)
    cols = xcols(tr)
    tr_, va = train_test_split(tr, test_size=0.15, stratify=tr["is_mule"], random_state=SEED)
    models = fit_models(tr_[cols], tr_["is_mule"], va[cols], va["is_mule"])
    members = choose_members(va["is_mule"], {k: m.predict_proba(va[cols])[:, 1] for k, m in models.items()})
    ens = lambda X: ensemble({k: m.predict_proba(X)[:, 1] for k, m in models.items()}, members)  # noqa: E731
    thr = pick_threshold(va["is_mule"], ens(va[cols]))
    u = pd.DataFrame({"account_id": unl["account_id"], "is_mule": np.nan,
                      "score": ens(unl[cols]), "score_source": "final model"})
    l = oof.rename(columns={"ensemble": "score"})[["account_id", "is_mule", "score"]].assign(
        score_source="out-of-fold")
    scores = pd.concat([l, u], ignore_index=True)
    everyone = pd.concat([tr[["account_id"] + cols], unl[["account_id"] + cols]], ignore_index=True)
    xm = models["xgboost"] if "xgboost" in models else fit_one("xgboost", tr_[cols], tr_["is_mule"], va[cols],
                                                               va["is_mule"])
    reasons = pd.concat([everyone[["account_id"]], top_reasons(xm, everyone[cols])], axis=1)
    scores = scores.merge(reasons, on="account_id", how="left")
    scores["flagged"] = scores["score"] >= thr
    scores["rank"] = scores["score"].rank(ascending=False, method="first").astype(int)
    assoc_vals = everyone[["account_id"] + [c for c in cols if c.startswith("assoc")]]
    return scores.sort_values("rank").reset_index(drop=True), thr, assoc_vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="data/raw")
    ap.add_argument("--features", default=str(FEATS))
    ap.add_argument("--tag", default="", help="suffix for report file names, e.g. v4")
    ap.add_argument("--drop-extra", action="store_true", help="ignore cash/balance/IP columns")
    ap.add_argument("--drop", default="", help="comma-separated extra columns to ignore")
    ap.add_argument("--no-assoc", action="store_true", help="skip guilt-by-association signals")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-two-step", action="store_true", help="skip the two-step network signals")
    ap.add_argument("--models", default=",".join(MODELS), help="models in the ensemble")
    ap.add_argument("--tune", type=int, default=0, help="Optuna trials per model (0 = use defaults)")
    ap.add_argument("--params", default="", help="JSON file with tuned parameters from an earlier run")
    ap.add_argument("--select", action="store_true",
                    help="let validation data drop models from the ensemble (default: average all)")
    a = ap.parse_args()
    global USE, PARAMS, SELECT
    SELECT = a.select
    USE = [m for m in a.models.split(",") if m]
    if "catboost" in USE and CatBoostClassifier is None:
        print("CatBoost is not installed (pip install catboost); continuing without it.")
        USE.remove("catboost")
    PARAMS = json.loads(Path(a.params).read_text()) if a.params else {}
    raw, feats = Path(a.raw), Path(a.features)
    sfx = f"_{a.tag}" if a.tag else ""
    drop = (EXTRA if a.drop_extra else []) + a.drop.split(",")
    REPORTS.mkdir(exist_ok=True)
    df = load(raw, feats, drop)
    pairs = feats.with_name(feats.stem + "_pairs.parquet")
    assoc = None
    if not a.no_assoc and pairs.exists():
        assoc = Association(pairs, two_step=not a.no_two_step)
    print(f"Features: {feats}  association signals: {'on' if assoc else 'off'}  "
          f"dropped: {[d for d in drop if d] or 'none'}")
    print(f"{len(df):,} labelled accounts, {int(df.is_mule.sum()):,} mules "
          f"({df.is_mule.mean():.2%}), "
          f"{len(xcols(df)) + (len(ASSOC_COLS) + (0 if a.no_two_step else len(ASSOC2_COLS)) if assoc else 0)} features")
    print(f"Ensemble: {', '.join(USE)}")
    if a.tune:
        print(f"\nTuning with Optuna ({a.tune} trials per model, oldest 80% of accounts only) ...", flush=True)
        PARAMS.update(tune(df, assoc, a.tune))
        (REPORTS / f"params{sfx}.json").write_text(json.dumps(PARAMS, indent=2))
        print(f"  saved reports/params{sfx}.json")

    cv, oof = cross_validate(df, assoc, a.folds)
    order = df.sort_values("_open_date").index
    cut = int(len(order) * 0.8)
    res_time, model, Xte, _ = run_split("time split: newest 20% of accounts", df, order[:cut], order[cut:], assoc)

    report = {"features": str(feats), "association": bool(assoc), "two_step": bool(assoc) and not a.no_two_step,
              "models": USE, "tuned": bool(PARAMS), "params": PARAMS, "dropped": [d for d in drop if d],
              "n_features": int(Xte.shape[1]), "cross_validation": cv, "time_split": res_time,
              "published_baselines": PUBLISHED}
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
    out = Path("data/processed")
    oof.to_parquet(out / f"oof_predictions{sfx}.parquet", index=False)
    print("\nScoring every account (final model) ...", flush=True)
    scores, thr, assoc_vals = final_scores(raw, feats, drop, assoc, oof)
    scores.to_parquet(out / f"scores{sfx}.parquet", index=False)
    if assoc_vals.shape[1] > 1:      # signals made during training, so the dashboard can show their values
        assoc_vals.to_parquet(out / f"assoc{sfx}.parquet", index=False)
    report["final_threshold"] = thr
    (REPORTS / f"metrics{sfx}.json").write_text(json.dumps(report, indent=2))
    print(f"  {len(scores):,} accounts scored, {int(scores.flagged.sum()):,} above the alert threshold ({thr:.3f})")
    print(f"\nSaved reports/metrics{sfx}.json, reports/shap_importance{sfx}.csv, models/xgb_time_split{sfx}.json,\n"
          f"      data/processed/oof_predictions{sfx}.parquet, data/processed/scores{sfx}.parquet")


if __name__ == "__main__":
    main()
