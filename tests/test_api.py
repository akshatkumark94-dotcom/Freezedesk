"""Scoring API tests on a tiny bundle built in place.  Run: python -m pytest tests"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from freezedesk.api.app import create_app


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({"round_share": rng.random(n), "n_cp": rng.integers(1, 50, n).astype(float),
                      "out_in_ratio": rng.random(n) * 2,
                      "product_code": pd.Categorical(rng.choice([1, 2, 3], n)),
                      "scheme_code": pd.Categorical(rng.choice(["SBA", "CAA"], n))})
    X.loc[::7, "n_cp"] = np.nan
    y = ((X.round_share > 0.7) & (X.product_code == 2)).astype(int)
    xm = xgb.XGBClassifier(n_estimators=30, enable_categorical=True, tree_method="hist").fit(X, y)
    lm = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(X, y)
    joblib.dump({"xgboost": xm, "lightgbm": lm}, d / "models.joblib")
    xm.save_model(d / "explainer.json")
    store = X.assign(account_id=[f"ACCT_{i:06d}" for i in range(n)])
    store.to_parquet(d / "features.parquet", index=False)
    cats = {c: [v.item() if hasattr(v, "item") else v for v in X[c].cat.categories] for c in ("product_code", "scheme_code")}
    (d / "meta.json").write_text(json.dumps({"tag": "t", "columns": list(X.columns), "categories": cats,
                                             "threshold": 0.5, "models": ["xgboost", "lightgbm"]}))
    ref = (xm.predict_proba(X)[:, 1] + lm.predict_proba(X)[:, 1]) / 2
    return d, store, ref


def test_scores_match_models(bundle, tmp_path):
    d, store, ref = bundle
    c = TestClient(create_app(d, tmp_path / "log.jsonl"))
    assert c.get("/health").json()["accounts"] == len(store)
    r = c.post("/v1/score/batch", json={"account_ids": list(store.account_id[:50]) + ["NOPE"]}).json()
    got = np.array([x["score"] for x in r["results"]])
    assert np.abs(got - ref[:50]).max() < 1e-3
    assert r["not_found"] == ["NOPE"]
    one = c.get("/v1/accounts/ACCT_000003/score").json()
    assert len(one["reasons"]) == 3 and one["band"] in ("High", "Medium", "Low")
    assert c.get("/v1/accounts/NOPE/score").status_code == 404
    assert (tmp_path / "log.jsonl").read_text().count("\n") == 2


def test_raw_features_equal_lookup(bundle):
    d, store, ref = bundle
    c = TestClient(create_app(d))
    for i in (0, 7, 13):
        row = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
               for k, v in store.drop(columns="account_id").iloc[i].items()}
        r = c.post("/v1/score", json={"features": {**row, "extra": 1}}).json()
        assert abs(r["score"] - ref[i]) < 1e-3
        assert r["unknown_features"] == ["extra"]


def test_hold_and_auth(bundle, monkeypatch):
    d, _, _ = bundle
    led = [{"ts": "2025-01-01", "amount": 1000, "credit": True},
           {"ts": "2025-01-02", "amount": 5000, "credit": True, "disputed": True},
           {"ts": "2025-01-03", "amount": 3000, "credit": False},
           {"ts": "2025-01-04", "amount": 500, "credit": True},
           {"ts": "2025-01-05", "amount": 1000, "credit": False}]
    r = TestClient(create_app(d)).post("/v1/hold", json={"ledger": led}).json()
    assert r["balance"] == 2500 and r["lien"]["victim_first"] == 2500 and r["lien"]["fifo"] == 2000
    monkeypatch.setenv("FREEZEDESK_API_KEY", "s3cret")
    c = TestClient(create_app(d))
    assert c.get("/v1/model").status_code == 401
    assert c.get("/v1/model", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_cache_matches_live(bundle, tmp_path):
    import shutil
    from freezedesk.api.scorer import Scorer
    d, store, _ = bundle
    c = tmp_path / "b"
    shutil.copytree(d, c)
    live = TestClient(create_app(c)).post("/v1/score/batch", json={"account_ids": list(store.account_id)}).json()
    Scorer(c).build_cache(c)
    cached = TestClient(create_app(c))
    assert cached.get("/v1/model").json()["cached"]
    got = cached.post("/v1/score/batch", json={"account_ids": list(store.account_id)}).json()
    for a, b in zip(live["results"], got["results"]):
        assert a["score"] == b["score"] and a["flagged"] == b["flagged"] and a["reasons"] == b["reasons"]
