"""One-time preparation so every dashboard page opens instantly.

Usage:  python -m freezedesk.dashboard.prepare --tag v4 [--raw data/raw] [--processed data/processed]

Writes data/processed/dash_<tag>/ :
  weekly.parquet        money in / out per account per week (sorted by account, fast lookups)
  pairs_by_aid.parquet  every account -> counterparty link, sorted by account
  pairs_by_cp.parquet   shared counterparties -> accounts (+ known label), sorted by counterparty
  cp_stats.parquet      per counterparty: number of accounts, number of known mules
  queue.parquet         scores + reasons + a few profile columns, ranked
  groups.parquet        out-of-fold predictions + fairness groups
  ledger.parquet        full transaction ledger of the top-scored accounts (Hold Calculator)
"""
import argparse
import json
import time
from pathlib import Path

import duckdb
import pandas as pd


def step(label, fn):
    t = time.time()
    print(f"  {label} ...", end="", flush=True)
    fn()
    print(f" {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--memory", default="3GB")
    ap.add_argument("--ledger-top", type=int, default=3000,
                    help="keep the full ledger of this many top-scored accounts (for the Hold Calculator)")
    a = ap.parse_args()
    raw, proc = Path(a.raw), Path(a.processed)
    sfx = f"_{a.tag}" if a.tag else ""
    out = proc / f"dash{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((Path("reports") / f"metrics{sfx}.json").read_text())
    feats = Path(metrics["features"])
    if not feats.exists():
        feats = proc / feats.name
    pairs = feats.with_name(feats.stem + "_pairs.parquet")
    parts = next((p for p in (proc / "tx_parts_extra", proc / "tx_parts") if p.exists()), None)

    db = out / "prep.duckdb"
    if db.exists():
        db.unlink()
    con = duckdb.connect(db.as_posix())
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute(f"SET temp_directory='{(out / 'tmp').as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    print(f"Preparing dashboard data for run '{a.tag}' -> {out}")

    lab = pd.read_parquet(raw / "train_labels.parquet", columns=["account_id", "is_mule"])
    lab["aid"] = lab["account_id"].str.extract(r"(\d+)$")[0].astype("int64")
    con.register("lab_df", lab[["aid", "is_mule"]])
    con.execute("CREATE TABLE lab AS SELECT * FROM lab_df")

    if parts is not None:
        buckets = sorted(parts.glob("bucket=*"))

        def weekly():
            for i, b in enumerate(buckets):
                verb = "CREATE TABLE weekly AS" if i == 0 else "INSERT INTO weekly"
                con.execute(f"""{verb}
                    SELECT aid, date_trunc('week', ts)::DATE AS week,
                           SUM(CASE WHEN credit THEN amount ELSE 0 END) AS money_in,
                           SUM(CASE WHEN NOT credit THEN amount ELSE 0 END) AS money_out,
                           COUNT(*) AS n
                    FROM read_parquet('{b.as_posix()}/*.parquet') GROUP BY ALL""")
            con.execute(f"COPY (SELECT * FROM weekly ORDER BY aid, week) TO '{(out / 'weekly.parquet').as_posix()}' "
                        "(FORMAT parquet, ROW_GROUP_SIZE 50000)")
        step(f"weekly activity ({len(buckets)} buckets)", weekly)
    else:
        print("  weekly activity skipped (no transaction parts found)")

    if pairs.exists():
        def network():
            con.execute(f"CREATE TABLE pairs AS SELECT * FROM read_parquet('{pairs.as_posix()}')")
            con.execute("""CREATE TABLE cps AS
                SELECT cp, COUNT(*) AS deg, SUM(COALESCE(l.is_mule, 0)) AS mules
                FROM pairs p LEFT JOIN lab l USING (aid) GROUP BY cp""")
            con.execute(f"COPY (SELECT * FROM cps ORDER BY cp) TO '{(out / 'cp_stats.parquet').as_posix()}' (FORMAT parquet)")
            con.execute(f"COPY (SELECT aid, cp FROM pairs ORDER BY aid) TO '{(out / 'pairs_by_aid.parquet').as_posix()}' "
                        "(FORMAT parquet, ROW_GROUP_SIZE 50000)")
            con.execute(f"""COPY (SELECT p.cp, p.aid, l.is_mule FROM pairs p JOIN cps c USING (cp)
                                 LEFT JOIN lab l USING (aid)
                                 WHERE c.deg BETWEEN 2 AND 500 ORDER BY p.cp)
                         TO '{(out / 'pairs_by_cp.parquet').as_posix()}' (FORMAT parquet, ROW_GROUP_SIZE 50000)""")
        step("money network lookups", network)
    else:
        print("  network skipped (no *_pairs.parquet found)")

    def tables():
        f = pd.read_parquet(feats, columns=["account_id", "account_age_days", "scheme_code", "product_family",
                                            "_branch", "_gender", "rural_branch"])
        s = pd.read_parquet(proc / f"scores{sfx}.parquet")
        thr = float(metrics.get("final_threshold", 0.5))
        q = s.merge(f, on="account_id", how="left")
        q["band"] = pd.cut(q["score"], [-1, thr * 0.5, thr, 2], labels=["Low", "Medium", "High"]).astype(str)
        q.to_parquet(out / "queue.parquet", index=False)
        o = pd.read_parquet(proc / f"oof_predictions{sfx}.parquet")
        o.merge(f, on="account_id", how="left").to_parquet(out / "groups.parquet", index=False)
    step("alert queue and fairness tables", tables)

    if parts is not None and a.ledger_top > 0:
        def ledger():
            q = pd.read_parquet(out / "queue.parquet", columns=["account_id", "score"]).nlargest(a.ledger_top, "score")
            top = pd.DataFrame({"aid": q["account_id"].str.extract(r"(\d+)$")[0].astype("int64")})
            con.register("top_df", top)
            cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{buckets[0].as_posix()}/*.parquet')").df()["column_name"]
            bal = ", bal" if "bal" in set(cols) else ", NULL::DOUBLE AS bal"
            for i, b in enumerate(buckets):
                verb = "CREATE TABLE ledger AS" if i == 0 else "INSERT INTO ledger"
                con.execute(f"""{verb}
                    SELECT aid, ts, amount, credit, cp, channel{bal}
                    FROM read_parquet('{b.as_posix()}/*.parquet') WHERE aid IN (SELECT aid FROM top_df)""")
            con.execute(f"COPY (SELECT * FROM ledger ORDER BY aid, ts) TO '{(out / 'ledger.parquet').as_posix()}' "
                        "(FORMAT parquet, ROW_GROUP_SIZE 50000)")
        step(f"ledgers of the top {a.ledger_top:,} accounts", ledger)

    con.close()
    db.unlink(missing_ok=True)
    print(f"Done. Start the dashboard with:  python -m freezedesk.dashboard --tag {a.tag}")


if __name__ == "__main__":
    main()
