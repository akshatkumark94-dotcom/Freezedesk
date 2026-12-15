"""Measure Scoring API latency over real HTTP.

    python -m freezedesk.api.loadtest --tag v4                 (API must be running)
    python -m freezedesk.api.loadtest --tag v4 --n 5000 --concurrency 1,4,16

Reports client-side p50 / p95 / p99 latency and throughput for:
  lookup     GET /v1/accounts/{id}/score   (stored account, cached reasons)
  real-time  POST /v1/score                (raw features of a new account, SHAP computed live)
plus one batch call of 1,000 accounts, and saves reports/api_latency_<tag>.json. Target: p99 under 50 ms.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


async def run(url, ids, conc, key, rows=None):
    lat = []
    q = asyncio.Queue()
    for i, a in enumerate(ids):
        q.put_nowait(i)
    headers = {"X-API-Key": key} if key else {}
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=30) as c:
        await c.get("/health")
        async def worker():
            while not q.empty():
                i = q.get_nowait()
                t = time.perf_counter()
                if rows is None:
                    r = await c.get(f"/v1/accounts/{ids[i]}/score")
                else:
                    r = await c.post("/v1/score", json={"account_id": ids[i], "features": rows[i]})
                lat.append((time.perf_counter() - t) * 1000)
                r.raise_for_status()
        t0 = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(conc)])
        wall = time.perf_counter() - t0
        tb = time.perf_counter()
        rb = await c.post("/v1/score/batch", json={"account_ids": list(ids[:1000])})
        batch_ms = (time.perf_counter() - tb) * 1000
        rb.raise_for_status()
    lat = np.array(lat)
    return {"mode": "lookup" if rows is None else "real-time", "concurrency": conc, "requests": len(lat), "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)),
            "max_ms": float(lat.max()), "throughput_rps": len(lat) / wall,
            "batch_1000_ms": batch_ms}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--concurrency", default="1,4,16")
    ap.add_argument("--key", default="")
    ap.add_argument("--realtime-n", type=int, default=500, help="requests per real-time run")
    ap.add_argument("--realtime-concurrency", default="1,4")
    a = ap.parse_args()
    f = pd.read_parquet(Path("models") / f"bundle_{a.tag}" / "features.parquet")
    f = f.sample(min(a.n, len(f)), random_state=0, replace=len(f) < a.n).reset_index(drop=True)
    ids = f["account_id"].to_numpy()
    feats = [{k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else str(v))) for k, v in r.items()}
             for r in f.drop(columns="account_id").head(a.realtime_n).to_dict("records")]
    out = []
    plan = [(c, None) for c in (int(x) for x in a.concurrency.split(","))] + \
           [(c, feats) for c in (int(x) for x in a.realtime_concurrency.split(","))]
    for c, rows in plan:
        r = asyncio.run(run(a.url, ids if rows is None else ids[:len(rows)], c, a.key, rows))
        out.append(r)
        ok = "meets" if r["p99_ms"] < 50 else "MISSES"
        print(f"{r['mode']:<9} concurrency {c:>3}: p50 {r['p50_ms']:6.1f} ms  p95 {r['p95_ms']:6.1f} ms  p99 {r['p99_ms']:6.1f} ms  "
              f"{r['throughput_rps']:7.0f} req/s  batch of 1,000: {r['batch_1000_ms']:.0f} ms   ({ok} the 50 ms target)")
    Path("reports").mkdir(exist_ok=True)
    path = Path("reports") / f"api_latency_{a.tag}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
