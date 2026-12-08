"""Build one row of features per account from the RBIH NFPC files.

Low-memory design (works on an 8 GB laptop):
  1. Stream the transactions in chunks of transaction ids, slim them down
     (ids -> integers, only needed columns) and split them into N buckets by
     account. Each account lands in exactly one bucket.
  2. Compute account features one bucket at a time.
  3. Join with the account / customer / product tables.
Everything is kept in an on-disk DuckDB file (data/processed/work.duckdb),
so RAM use stays under --memory.

Usage:
    python -m freezedesk.build_features data/raw
    python -m freezedesk.build_features data/raw --extra          # + cash / balance / IP signals
    python -m freezedesk.build_features data/raw --memory 3GB --threads 2
    python -m freezedesk.build_features data/raw --skip-split     # reuse step 1 after a crash

Leakage rule: nothing written AFTER an investigation is used as a feature
(account_status, freeze_date, unfreeze_date, mule_flag_date, alert_reason,
flagged_by_branch). Name, phone, address and gender are not features; gender
is kept only for the fairness check.
"""
import argparse
import shutil
import time
from pathlib import Path

import duckdb

ROUND_MIN = 1000
STRUCT_LO, STRUCT_HI = 45000, 50000
CHANNELS = ["UPC", "UPD", "IPM", "P2A", "STD", "END", "NTD", "FTD", "RCD",
            "MCR", "MAC", "TPD", "CHQ", "APD", "FTC", "CCL"]
ID = "TRY_CAST(regexp_extract({c}, '(\\d+)$', 1) AS BIGINT)"   # 'ACCT_000123' -> 123


def run(con, label, sql):
    t = time.time()
    print(f"  {label} ...", end="", flush=True)
    con.execute(sql)
    print(f" {time.time() - t:.0f}s", flush=True)


def split_transactions(con, raw, parts, buckets, chunk, extra):
    if parts.exists():
        shutil.rmtree(parts)
    parts.mkdir(parents=True)
    tx_glob = f"{raw}/transactions/*/*.parquet"
    add_glob = f"{raw}/transactions_additional/*/*.parquet"
    max_id = con.execute(f"SELECT MAX({ID.format(c='transaction_id')}) "
                         f"FROM read_parquet('{tx_glob}')").fetchone()[0]
    n_chunks = max_id // chunk + 1
    for k in range(n_chunks):
        lo, hi = f"TXN_{k * chunk:010d}", f"TXN_{(k + 1) * chunk:010d}"
        base = f"""
            SELECT t.transaction_id,
                   {ID.format(c='t.account_id')} AS aid,
                   {ID.format(c='t.counterparty_id')} AS cp,
                   TRY_CAST(t.transaction_timestamp AS TIMESTAMP) AS ts,
                   t.amount, (t.txn_type = 'C') AS credit, t.channel, t.mcc_code AS mcc
            FROM read_parquet('{tx_glob}') t
            WHERE t.transaction_id >= '{lo}' AND t.transaction_id < '{hi}'"""
        if extra:
            sel = f"""
            SELECT b.* EXCLUDE (transaction_id), b.aid % {buckets} AS bucket,
                   (x.transaction_sub_type = 'cash') AS is_cash,
                   (x.atm_deposit_channel_code IS NOT NULL) AS atm_dep,
                   hash(x.ip_address) AS ip_h, (x.ip_address IS NOT NULL) AS has_ip,
                   x.latitude AS lat, x.longitude AS lon, x.balance_after_transaction AS bal
            FROM ({base}) b
            LEFT JOIN (SELECT * FROM read_parquet('{add_glob}')
                       WHERE transaction_id >= '{lo}' AND transaction_id < '{hi}') x
              USING (transaction_id)"""
        else:
            sel = f"SELECT b.* EXCLUDE (transaction_id), b.aid % {buckets} AS bucket FROM ({base}) b"
        run(con, f"1/4 splitting transactions, chunk {k + 1}/{n_chunks}", f"""
            COPY ({sel}) TO '{parts.as_posix()}'
            (FORMAT parquet, PARTITION_BY (bucket), OVERWRITE_OR_IGNORE true,
             FILENAME_PATTERN 'c{k}_{{i}}')""")


def bucket_features(con, parts, buckets, extra):
    ch = ", ".join(f"AVG((channel = '{c}')::INT) AS ch_{c.lower()}" for c in CHANNELS)
    ex = """,
        AVG(is_cash::INT) AS cash_share,
        SUM(CASE WHEN is_cash AND NOT credit THEN amount ELSE 0 END) AS cash_out_amt,
        AVG(atm_dep::INT) AS atm_deposit_share,
        COUNT(DISTINCT ip_h) AS n_ips, AVG(has_ip::INT) AS ip_share,
        COALESCE(STDDEV(lat), 0) + COALESCE(STDDEV(lon), 0) AS geo_spread,
        AVG(bal) AS mean_balance_after, MIN(bal) AS min_balance_after,
        AVG((bal < 1000)::INT) AS near_zero_balance_share""" if extra else ""
    for i in range(buckets):
        src = f"read_parquet('{parts.as_posix()}/bucket={i}/*.parquet')"
        verb = "CREATE TABLE {t} AS" if i == 0 else "INSERT INTO {t}"
        run(con, f"2/4 account features, bucket {i + 1}/{buckets}", f"""
            {verb.format(t='txf')}
            SELECT aid,
                   COUNT(*) AS n_tx, SUM(credit::INT) AS n_credit,
                   SUM(CASE WHEN credit THEN amount ELSE 0 END) AS in_amt,
                   SUM(CASE WHEN NOT credit THEN amount ELSE 0 END) AS out_amt,
                   AVG(amount) AS mean_amt, MAX(amount) AS max_amt, STDDEV(amount) AS std_amt,
                   APPROX_QUANTILE(amount, 0.5) AS median_amt,
                   COUNT(DISTINCT cp) AS n_cp,
                   COUNT(DISTINCT CASE WHEN credit THEN cp END) AS n_senders,
                   COUNT(DISTINCT CASE WHEN NOT credit THEN cp END) AS n_receivers,
                   COUNT(DISTINCT mcc) AS n_mcc, COUNT(DISTINCT channel) AS n_channels,
                   AVG((amount >= {ROUND_MIN} AND amount % {ROUND_MIN} = 0)::INT) AS round_share,
                   AVG((amount >= {STRUCT_LO} AND amount < {STRUCT_HI})::INT) AS structuring_share,
                   AVG((hour(ts) < 6)::INT) AS night_share,
                   AVG((dayofweek(ts) IN (0, 6))::INT) AS weekend_share,
                   AVG((amount < 100)::INT) AS tiny_share,
                   {ch}{ex},
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM {src} GROUP BY aid;
            {verb.format(t='dyf')}
            SELECT aid, COUNT(*) AS active_days, MAX(n) AS max_tx_day, MAX(cin) AS max_in_day,
                   AVG((cin > 0 AND cout >= 0.8 * cin)::INT) AS passthrough_day_share,
                   AVG((cin > 0)::INT) AS credit_day_share, STDDEV(n) AS std_tx_day
            FROM (SELECT aid, ts::DATE AS d, COUNT(*) AS n,
                         SUM(CASE WHEN credit THEN amount ELSE 0 END) AS cin,
                         SUM(CASE WHEN NOT credit THEN amount ELSE 0 END) AS cout
                  FROM {src} GROUP BY ALL)
            GROUP BY aid;
            {verb.format(t='pairs')}
            SELECT DISTINCT aid, cp FROM {src};
        """)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="data/raw")
    ap.add_argument("--out", default="data/processed/features.parquet")
    ap.add_argument("--memory", default="3GB", help="RAM DuckDB may use")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--buckets", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=20_000_000, help="transactions per split chunk")
    ap.add_argument("--extra", action="store_true", help="also use transactions_additional")
    ap.add_argument("--skip-split", action="store_true", help="reuse step 1 output")
    a = ap.parse_args()

    raw = Path(a.raw).as_posix()
    work = Path("data/processed")
    parts = work / "tx_parts"
    db = work / "work.duckdb"
    work.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = duckdb.connect(db.as_posix())
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute(f"SET threads={a.threads}")
    con.execute(f"SET temp_directory='{(work / 'duckdb_tmp').as_posix()}'")
    con.execute("SET preserve_insertion_order=false")

    t0 = time.time()
    print("Building features (roughly 20-60 min on a laptop; progress shown per chunk)")
    if not a.skip_split:
        split_transactions(con, raw, parts, a.buckets, a.chunk, a.extra)
    bucket_features(con, parts, a.buckets, a.extra)

    run(con, "3/4 counterparty sharing (graph signal)", """
        CREATE TABLE cpf AS
        WITH deg AS (SELECT cp, COUNT(*) AS deg FROM pairs GROUP BY cp)
        SELECT p.aid, AVG(deg) AS cp_mean_degree, MAX(deg) AS cp_max_degree,
               AVG((deg = 1)::INT) AS cp_exclusive_share
        FROM pairs p JOIN deg USING (cp) GROUP BY p.aid;
        DROP TABLE pairs;
    """)

    run(con, "4/4 join account, customer and product tables", f"""
        CREATE TABLE feats AS
        WITH ref AS (SELECT MAX(last_ts) AS ref_ts FROM txf),
        acc AS (SELECT *, {ID.format(c='account_id')} AS aid FROM read_parquet('{raw}/accounts.parquet')),
        cal AS (SELECT * FROM read_parquet('{raw}/customer_account_linkage.parquet')),
        n_acc AS (SELECT customer_id, COUNT(*) AS cust_n_accounts FROM cal GROUP BY customer_id),
        cus AS (SELECT * FROM read_parquet('{raw}/customers.parquet')),
        dem AS (SELECT customer_id, gender, joint_account_flag, nri_flag, address_last_update_date
                FROM read_parquet('{raw}/demographics.parquet')),
        prd AS (SELECT * FROM read_parquet('{raw}/product_details.parquet')),
        sch AS (SELECT * FROM read_parquet('{raw}/accounts-additional.parquet'))
        SELECT acc.account_id,
               acc.product_code, acc.product_family, sch.scheme_code,
               acc.avg_balance, acc.monthly_avg_balance, acc.quarterly_avg_balance, acc.daily_avg_balance,
               acc.num_chequebooks,
               (acc.nomination_flag='Y')::INT AS nomination, (acc.cheque_availed='Y')::INT AS cheque_availed,
               (acc.kyc_compliant='Y')::INT AS kyc_compliant, (acc.rural_branch='Y')::INT AS rural_branch,
               date_diff('day', TRY_CAST(acc.account_opening_date AS DATE), ref.ref_ts::DATE) AS account_age_days,
               date_diff('day', TRY_CAST(acc.account_opening_date AS DATE), txf.first_ts::DATE) AS days_open_to_first_tx,
               date_diff('day', TRY_CAST(acc.last_mobile_update_date AS DATE), ref.ref_ts::DATE) AS days_since_mobile_update,
               (acc.last_mobile_update_date IS NOT NULL)::INT AS mobile_updated,
               date_diff('day', TRY_CAST(acc.last_kyc_date AS DATE), ref.ref_ts::DATE) AS days_since_kyc,
               date_diff('year', TRY_CAST(cus.date_of_birth AS DATE), ref.ref_ts::DATE) AS cust_age,
               date_diff('day', TRY_CAST(cus.relationship_start_date AS DATE), ref.ref_ts::DATE) AS relationship_days,
               date_diff('day', TRY_CAST(dem.address_last_update_date AS DATE), ref.ref_ts::DATE) AS days_since_address_update,
               (cus.pan_available='Y')::INT AS pan, (cus.aadhaar_available='Y')::INT AS aadhaar,
               (cus.passport_available='Y')::INT AS passport,
               (cus.mobile_banking_flag='Y')::INT AS mobile_banking, (cus.internet_banking_flag='Y')::INT AS internet_banking,
               (cus.atm_card_flag='Y')::INT AS atm_card, (cus.demat_flag='Y')::INT AS demat,
               (cus.credit_card_flag='Y')::INT AS credit_card, (cus.fastag_flag='Y')::INT AS fastag,
               (cus.customer_pin <> cus.permanent_pin)::INT AS pin_mismatch,
               (cus.customer_pin <> acc.branch_pin)::INT AS far_from_branch,
               (dem.joint_account_flag='Y')::INT AS joint, (dem.nri_flag='Y')::INT AS nri,
               n_acc.cust_n_accounts,
               prd.loan_count, prd.cc_count, prd.od_count, prd.ka_count, prd.sa_count,
               prd.loan_sum, prd.cc_sum, prd.od_sum, prd.ka_sum, prd.sa_sum,
               txf.* EXCLUDE (aid, first_ts, last_ts),
               txf.out_amt / (txf.in_amt + 1) AS out_in_ratio,
               txf.in_amt / NULLIF(acc.avg_balance, 0) AS turnover_to_balance,
               cpf.* EXCLUDE (aid),
               dyf.* EXCLUDE (aid),
               txf.n_tx / NULLIF(dyf.active_days, 0) AS tx_per_active_day,
               date_diff('day', txf.first_ts, txf.last_ts) + 1 AS span_days,
               {"txf.cash_out_amt / (txf.in_amt + 1) AS cash_out_ratio," if a.extra else ""}
               dem.gender AS _gender,
               TRY_CAST(acc.account_opening_date AS DATE) AS _open_date
        FROM acc CROSS JOIN ref
        LEFT JOIN sch USING (account_id)
        LEFT JOIN cal USING (account_id)
        LEFT JOIN cus USING (customer_id)
        LEFT JOIN dem USING (customer_id)
        LEFT JOIN prd USING (customer_id)
        LEFT JOIN n_acc USING (customer_id)
        LEFT JOIN txf ON txf.aid = acc.aid
        LEFT JOIN cpf ON cpf.aid = acc.aid
        LEFT JOIN dyf ON dyf.aid = acc.aid
    """)

    con.execute(f"COPY feats TO '{Path(a.out).as_posix()}' (FORMAT parquet)")
    n, k = con.execute("SELECT COUNT(*), (SELECT COUNT(*) FROM (DESCRIBE feats)) FROM feats").fetchone()
    con.close()
    print(f"Saved {n:,} accounts x {k} columns to {a.out} in {(time.time() - t0) / 60:.1f} min")
    print("You can delete data/processed/tx_parts and work.duckdb to free disk space.")


if __name__ == "__main__":
    main()
