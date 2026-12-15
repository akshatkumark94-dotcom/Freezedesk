"""Loads a model bundle (python -m freezedesk.export) and scores accounts in memory."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..dashboard.data import friendly


class Scorer:
    def __init__(self, bundle: Path):
        bundle = Path(bundle)
        self.meta = json.loads((bundle / "meta.json").read_text())
        self.cols = self.meta["columns"]
        self.cats = self.meta.get("categories", {})
        self.threshold = float(self.meta["threshold"])
        self.models = joblib.load(bundle / "models.joblib")
        self.explainer = xgb.Booster()
        self.explainer.load_model(bundle / "explainer.json")
        self.explainer.set_param({"nthread": 1})
        for m in self.models.values():               # one thread per request is fastest for single rows
            if hasattr(m, "set_params"):
                try:
                    m.set_params(n_jobs=1)
                except ValueError:
                    pass
        store = pd.read_parquet(bundle / "features.parquet")
        self.ids = store["account_id"].to_numpy()
        self.pos = {a: i for i, a in enumerate(self.ids)}
        self.Xn = self._numeric(self._typed(store[self.cols]))
        del store
        self.ftypes = ["c" if c in self.cats else "q" for c in self.cols]
        self.cache = None
        cache = bundle / "cache.parquet"
        if cache.exists():
            c = pd.read_parquet(cache)
            self.cache = dict(zip(c["account_id"], zip(c["score"], c["reasons"])))
        self._idx = {c: j for j, c in enumerate(self.cols)}
        self._codes = {c: {**{v: i for i, v in enumerate(cs)}, **{str(v): i for i, v in enumerate(cs)}}
                       for c, cs in self.cats.items()}
        self._predictors = [self._predictor(m) for m in self.models.values()]
        self._needs_frame = any(not isinstance(m, xgb.XGBClassifier) and not hasattr(m, "booster_")
                                for m in self.models.values())

    def _numeric(self, X: pd.DataFrame) -> np.ndarray:
        """Categories as their integer codes (what the tree models use inside), missing as NaN."""
        return np.column_stack([X[c].cat.codes.to_numpy("float64") if c in self.cats else
                                X[c].to_numpy("float64", na_value=np.nan) for c in self.cols]) \
            .astype("float64") if len(X) else np.empty((0, len(self.cols)))

    def _dmatrix(self, Xn, nthread=1):
        Xn = np.where(np.isin(np.arange(Xn.shape[1]), [i for i, t in enumerate(self.ftypes) if t == "c"]) & (Xn < 0),
                      np.nan, Xn)
        return xgb.DMatrix(Xn, feature_names=self.cols, feature_types=self.ftypes, enable_categorical=True, nthread=nthread)

    def _predictor(self, m):
        """Fast single-row prediction straight from the boosters (skips per-call pandas checks)."""
        if isinstance(m, xgb.XGBClassifier):
            b = m.get_booster()
            b.set_param({"nthread": 1})
            best = getattr(m, "best_iteration", None)
            rng = (0, best + 1) if best is not None else (0, 0)
            return lambda Xn, X: b.predict(self._dmatrix(Xn), iteration_range=rng)
        if hasattr(m, "booster_"):                                   # LightGBM
            b = m.booster_
            return lambda Xn, X: b.predict(Xn, num_threads=1)
        return lambda Xn, X: m.predict_proba(X)[:, 1]                # CatBoost and others

    def _typed(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cols:
            if c in self.cats:
                cats = self.cats[c]
                v = X[c].astype(object)
                if cats and all(isinstance(x, (int, float)) for x in cats):     # numeric codes, e.g. product_code
                    v = pd.to_numeric(v, errors="coerce")
                    cats = pd.Index(cats).astype(pd.Series(cats).dtype)
                else:
                    v = v.where(v.isna(), v.astype(str))
                X[c] = pd.Categorical(v, categories=cats)
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64") \
                    if not str(X[c].dtype).startswith(("int", "float", "bool")) else X[c]
        return X

    def row_from_features(self, feats: dict) -> tuple[np.ndarray, list]:
        """One raw feature dict -> model row. Missing features become NaN (the models handle them)."""
        unknown = [k for k in feats if k not in self._idx]
        row = np.full((1, len(self.cols)), np.nan)
        for k, v in feats.items():
            j = self._idx.get(k)
            if j is None or v is None:
                continue
            if k in self.cats:
                code = self._codes[k].get(v, self._codes[k].get(str(v)))
                if code is None and isinstance(v, str):
                    try:
                        code = self._codes[k].get(float(v)) if "." in v else self._codes[k].get(int(v))
                    except ValueError:
                        code = None
                row[0, j] = np.nan if code is None else code
            else:
                try:
                    row[0, j] = float(v)
                except (TypeError, ValueError):
                    pass
        return row, unknown

    def _frame(self, Xn: np.ndarray) -> pd.DataFrame:
        X = pd.DataFrame(Xn, columns=self.cols)
        for c in self.cats:
            codes = X[c].fillna(-1).astype(int)
            X[c] = pd.Categorical.from_codes(codes, categories=self.cats[c])
        return X

    def band(self, s):
        return "High" if s >= self.threshold else ("Medium" if s >= self.threshold * 0.5 else "Low")

    def value(self, Xn, i, j):
        v = Xn[i, j]
        if np.isnan(v):
            return None
        c = self.cols[j]
        if c in self.cats:
            v = self.cats[c][int(v)] if 0 <= int(v) < len(self.cats[c]) else None
            return v
        return float(v)

    def score_rows(self, Xn: np.ndarray, k: int = 3, reasons: bool = True, nthread: int = 1) -> list[dict]:
        X = self._frame(Xn) if self._needs_frame else None
        p = np.mean([f(Xn, X) for f in self._predictors], axis=0)
        if not reasons:
            return [{"score": round(float(s), 4), "band": self.band(s), "flagged": bool(s >= self.threshold)}
                    for s in p]
        # exact SHAP (TreeSHAP) is the costly part of a call; for stored accounts it is precomputed (cache)
        self.explainer.set_param({"nthread": nthread})
        contrib = self.explainer.predict(self._dmatrix(Xn, nthread), pred_contribs=True)[:, :-1]
        if nthread != 1:
            self.explainer.set_param({"nthread": 1})
        order = np.argsort(-contrib, axis=1)[:, :k]
        out = []
        for i in range(len(Xn)):
            reasons = []
            for j in order[i]:
                col = self.cols[j]
                v = self.value(Xn, i, j)
                reasons.append({"signal": col, "description": friendly(col), "value": v,
                                "impact": round(float(contrib[i, j]), 4)})
            s = float(p[i])
            out.append({"score": round(s, 4), "band": self.band(s), "flagged": bool(s >= self.threshold),
                        "reasons": reasons})
        return out

    def by_ids(self, ids, reasons: bool = True):
        found = [a for a in ids if a in self.pos]
        missing = [a for a in ids if a not in self.pos]
        if not found:
            return [], missing
        if self.cache is not None:
            res = []
            for a in found:
                sc, rs = self.cache[a]
                r = {"score": round(float(sc), 4), "band": self.band(sc), "flagged": bool(sc >= self.threshold)}
                if reasons:
                    r["reasons"] = json.loads(rs)
                res.append(r)
        else:
            res = self.score_rows(self.Xn[[self.pos[a] for a in found]], reasons=reasons,
                                  nthread=1 if len(found) < 50 else -1)
        for a, r in zip(found, res):
            r["account_id"] = a
        return res, missing

    def build_cache(self, bundle: Path, chunk: int = 2000):
        """Score every stored account once (all CPU cores) so lookups skip the SHAP computation."""
        import time
        t0, rows = time.time(), []
        n = len(self.ids)
        for i in range(0, n, chunk):
            Xc = self.Xn[i:i + chunk]
            res = self.score_rows(Xc, nthread=-1)
            exact = np.mean([f(Xc, self._frame(Xc) if self._needs_frame else None) for f in self._predictors], axis=0)
            rows += [(a, float(e), json.dumps(r["reasons"])) for a, e, r in zip(self.ids[i:i + chunk], exact, res)]
            done = min(i + chunk, n)
            eta = (time.time() - t0) / done * (n - done)
            print(f"  cached {done:,}/{n:,} accounts  (about {eta / 60:.0f} min left)", flush=True)
        pd.DataFrame(rows, columns=["account_id", "score", "reasons"]).to_parquet(Path(bundle) / "cache.parquet",
                                                                                 index=False)
