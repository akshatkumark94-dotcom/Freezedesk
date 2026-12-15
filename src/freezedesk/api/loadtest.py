"""Measure Scoring API latency over real HTTP.

    python -m freezedesk.api.loadtest --tag v4                 (API must be running)
    python -m freezedesk.api.loadtest --tag v4 --n 5000 --concurrency 1,4,16

Reports client-side p50 / p95 / p99 latency and throughput for single-account scoring,
plus one batch call, and saves reports/api_latency_<tag>.json. Target: p99 under 50 ms.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd


async def run(url, ids, conc, key):
    lat = []
    q = asyncio.Queue()
    for a in ids:
        q.put_nowait(a)
    headers = {"X-API-Key": key} if key else {}
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=30) as c:
        await c.get("/health")
        async def worker():
            while not q.empty():
                a = q.get_nowait()
                t = time.perf_counter()
                r = await c.get(f"/v1/accounts/{a}/score")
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
    return {"concurrency": conc, "requests": len(lat), "p50_ms": float(np.percentile(lat, 50)),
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
    a = ap.parse_args()
    ids = pd.read_parquet(Path("models") / f"bundle_{a.tag}" / "features.parquet", columns=["account_id"])
    ids = ids["account_id"].sample(min(a.n, len(ids)), random_state=0, replace=len(ids) < a.n).to_numpy()
    rows = []
    for c in [int(x) for x in a.concurrency.split(",")]:
        r = asyncio.run(run(a.url, ids, c, a.key))
        rows.append(r)
        ok = "meets" if r["p99_ms"] < 50 else "MISSES"
        print(f"concurrency {c:>3}: p50 {r['p50_ms']:6.1f} ms  p95 {r['p95_ms']:6.1f} ms  p99 {r['p99_ms']:6.1f} ms  "
              f"{r['throughput_rps']:7.0f} req/s  batch of 1,000: {r['batch_1000_ms']:.0f} ms   ({ok} the 50 ms target)")
    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / f"api_latency_{a.tag}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
