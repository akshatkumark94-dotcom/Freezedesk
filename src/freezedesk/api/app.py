"""HTTP endpoints. Every response carries the model run and the server-side time taken."""
import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .. import holds
from .scorer import Scorer

MAX_BATCH = 1000


class BatchIn(BaseModel):
    account_ids: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)


class FeaturesIn(BaseModel):
    account_id: str | None = None
    features: dict[str, float | int | str | bool | None]


class LedgerRow(BaseModel):
    ts: str
    amount: float = Field(..., ge=0)
    credit: bool
    disputed: bool = False
    balance_after: float | None = None


class HoldIn(BaseModel):
    account_id: str | None = None
    ledger: list[LedgerRow] = Field(..., min_length=1, max_length=200_000)


def create_app(bundle: Path, log_path: Path | None = None) -> FastAPI:
    S = Scorer(bundle)
    api_key = os.environ.get("FREEZEDESK_API_KEY", "")
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    app = FastAPI(title="FreezeDesk Scoring API", version="1.0",
                  description="Mule-risk score, top reasons and lien amount for bank accounts. "
                              "The model only recommends; every hold is decided by an authorised officer.")

    def auth(x_api_key: str = Header(default="")):
        if api_key and not secrets.compare_digest(x_api_key, api_key):
            raise HTTPException(401, "missing or wrong X-API-Key")

    def done(t0, body, event=None):
        body["model_run"] = S.meta["tag"]
        body["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if log and event:
            log.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "event": event, **{k: body.get(k) for k in ("account_id", "score", "flagged",
                                                                             "n", "latency_ms")}}) + "\n")
            log.flush()
        return body

    @app.get("/health")
    async def health():
        return {"status": "ok", "model_run": S.meta["tag"], "accounts": len(S.ids)}

    @app.get("/v1/model", dependencies=[Depends(auth)])
    async def model():
        keys = ("tag", "trained_at", "models", "threshold", "association", "n_accounts", "n_labelled",
                "base_rate", "cv_pr_auc")
        return {**{k: S.meta.get(k) for k in keys}, "n_features": len(S.cols), "cached": S.cache is not None}

    @app.get("/v1/accounts/{account_id}/score", dependencies=[Depends(auth)])
    async def score_account(account_id: str, reasons: bool = True):
        t0 = time.perf_counter()
        res, missing = S.by_ids([account_id], reasons)
        if missing:
            raise HTTPException(404, f"unknown account {account_id}")
        return done(t0, {**res[0], "threshold": S.threshold}, "score")

    @app.post("/v1/score/batch", dependencies=[Depends(auth)])
    def score_batch(body: BatchIn):
        t0 = time.perf_counter()
        res, missing = S.by_ids(body.account_ids)
        return done(t0, {"results": res, "not_found": missing, "n": len(res), "threshold": S.threshold}, "batch")

    @app.post("/v1/score", dependencies=[Depends(auth)])
    async def score_features(body: FeaturesIn, reasons: bool = True):
        t0 = time.perf_counter()
        Xn, unknown = S.row_from_features(body.features)
        r = S.score_rows(Xn, reasons=reasons)[0]
        given = sum(1 for c in S.cols if body.features.get(c) is not None)
        return done(t0, {"account_id": body.account_id, **r, "threshold": S.threshold,
                         "features_given": given, "features_expected": len(S.cols),
                         "unknown_features": unknown}, "score_features")

    @app.post("/v1/hold", dependencies=[Depends(auth)])
    def hold(body: HoldIn):
        t0 = time.perf_counter()
        led = pd.DataFrame([r.model_dump() for r in body.ledger]).rename(columns={"balance_after": "bal"})
        try:
            led["ts"] = pd.to_datetime(led["ts"])
        except (ValueError, TypeError) as e:
            raise HTTPException(422, f"bad timestamp: {e}")
        r = holds.calculate(led, led["disputed"].to_numpy())
        out = {"account_id": body.account_id, "balance": round(r["balance"], 2),
               "disputed_credits": round(r["tainted_credits"], 2),
               "lien": {m: round(r[m], 2) for m in holds.METHODS}, "recommended_rule": "victim_first",
               "note": "Lien limited to the traced disputed money (MHA SOP, January 2026). An officer decides."}
        return done(t0, out, "hold")

    return app
