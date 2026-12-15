"""Package a trained run as a self-contained bundle for the Scoring API.

Usage:
    python -m freezedesk.export data/raw --tag v4

Reads reports/metrics_<tag>.json to rebuild the run's exact setup (feature file, models,
tuned parameters, association signals), trains the final models on all labelled accounts
(the same way train.py scores unlabelled accounts), and writes models/bundle_<tag>/:

    models.joblib     the fitted models (XGBoost, LightGBM, CatBoost if used)
    explainer.json    XGBoost model used for SHAP reasons
    features.parquet  feature row of every account, association signals included
                      (the "feature store" the API looks accounts up in)
    meta.json         columns, categories, threshold, run settings, training date
    cache.parquet     score and top-3 SHAP reasons of every stored account, computed once,
                      so the API answers lookups without recomputing SHAP

    python -m freezedesk.export --tag v4 --cache-only    rebuilds only the cache of an existing bundle

No labels are needed at serving time. Association signals for unlabelled accounts use
all labels, exactly as the dashboard scores do; labelled accounts keep out-of-fold signals.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import train as T
from .association import Association


def build(raw: Path, tag: str, out: Path | None = None, processed=Path("data/processed")) -> Path:
    sfx = f"_{tag}" if tag else ""
    m = json.loads((T.REPORTS / f"metrics{sfx}.json").read_text())
    feats = Path(m["features"])
    if not feats.exists():
        feats = processed / feats.name
    T.USE = list(m.get("models", ["xgboost", "lightgbm"]))
    T.PARAMS = m.get("params", {}) or {}
    drop = m.get("dropped", [])
    pairs = feats.with_name(feats.stem + "_pairs.parquet")
    assoc = Association(pairs, two_step=m.get("two_step", False)) if m.get("association") and pairs.exists() else None
    print(f"Run '{tag}': features {feats.name}, models {', '.join(T.USE)}, "
          f"association {'on' if assoc else 'off'}", flush=True)

    allf = T.load(raw, feats, drop, labelled_only=False)
    lab = allf[allf["is_mule"].notna()].reset_index(drop=True)
    lab["is_mule"] = lab["is_mule"].astype(int)
    unl = allf[allf["is_mule"].isna()].reset_index(drop=True).assign(is_mule=0)
    tr, unl = T.with_assoc(assoc, lab, unl)
    cols = T.xcols(tr)
    tr_, va = train_test_split(tr, test_size=0.15, stratify=tr["is_mule"], random_state=T.SEED)
    print("Training final models on all labelled accounts ...", flush=True)
    models = T.fit_models(tr_[cols], tr_["is_mule"], va[cols], va["is_mule"])
    members = T.choose_members(va["is_mule"], {k: v.predict_proba(va[cols])[:, 1] for k, v in models.items()})
    pv = T.ensemble({k: v.predict_proba(va[cols])[:, 1] for k, v in models.items()}, members)
    thr = T.pick_threshold(va["is_mule"], pv)
    xm = models.get("xgboost") if "xgboost" in models else T.fit_one("xgboost", tr_[cols], tr_["is_mule"],
                                                                         va[cols], va["is_mule"])

    out = out or Path("models") / f"bundle{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: models[k] for k in members}, out / "models.joblib")
    xm.save_model(out / "explainer.json")
    store = pd.concat([tr[["account_id"] + cols], unl[["account_id"] + cols]], ignore_index=True)
    store.to_parquet(out / "features.parquet", index=False)
    cats = {c: [x.item() if hasattr(x, "item") else x for x in store[c].cat.categories] for c in cols
            if isinstance(store[c].dtype, pd.CategoricalDtype)}
    meta = {"tag": tag, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "features_file": str(feats), "columns": cols, "categories": cats,
            "dtypes": {c: str(store[c].dtype) for c in cols},
            "models": members, "threshold": float(thr), "association": bool(assoc),
            "n_accounts": int(len(store)), "n_labelled": int(len(lab)), "base_rate": float(lab["is_mule"].mean()),
            "cv_pr_auc": m.get("cross_validation", {}).get("ensemble", {}).get("pr_auc", {}).get("mean")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved bundle to {out}  ({len(store):,} accounts, {len(cols)} features, threshold {thr:.3f})")
    cache(out)
    return out


def cache(bundle: Path):
    from .api.scorer import Scorer
    print("Precomputing scores and reasons for every account (uses all CPU cores) ...", flush=True)
    (bundle / "cache.parquet").unlink(missing_ok=True)
    Scorer(bundle).build_cache(bundle)
    print(f"Saved {bundle / 'cache.parquet'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, nargs="?", default=Path("data/raw"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache-only", action="store_true", help="only rebuild cache.parquet of an existing bundle")
    a = ap.parse_args()
    np.random.seed(T.SEED)
    if a.cache_only:
        cache(a.out or Path("models") / f"bundle_{a.tag}")
    else:
        build(a.raw, a.tag, a.out)


if __name__ == "__main__":
    main()
