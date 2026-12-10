"""Build one row of features per account from the RBIH NFPC files.

Low-memory design (works on an 8 GB laptop):
  1. Stream transactions in chunks of transaction ids, slim them down
     (ids -> integers, only needed columns) and split them into N buckets by
     account. Each account lands in exactly one bucket.
  2. Compute account features one bucket at a time.
  3. Graph signals (shared counterparties, shared IPs).
  4. Join with the account / customer / product tables.
Everything lives in an on-disk DuckDB file, so RAM stays under --memory.

Usage:
    python -m freezedesk.build_features data/raw
    python -m freezedesk.build_features data/raw --cutoff --extra --out data/processed/features_v2.parquet

--cutoff (fair-cutoff mode, recommended):
    Each account is described only by data from BEFORE its own cutoff date.
      * mules with a flag date -> cutoff = flag date
      * every other labelled account -> a random mule flag date after its opening
        (so normal accounts are "frozen in time" at the same kind of moments)
      * unlabelled accounts -> no cutoff (scored on all data, like a bank would today)
    This removes the "account went quiet after being caught" advantage, and
    also ignores KYC / mobile / address updates that happened after the cutoff.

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
import numpy as np
import pandas as pd

ROUND_MIN = 1000
STRUCT_LO, STRUCT_HI = 45000, 50000
CHANNELS = ["UPC", "UPD", "IPM", "P2A", "STD", "END", "NTD", "FTD", "RCD",
            "MCR", "MAC", "TPD", "CHQ", "APD", "FTC", "CCL"]
ID = "TRY_CAST(regexp_extract({c}, '(\\d+)$', 1) AS BIGINT)"   # 'ACCT_000123' -> 123
NO_CUTOFF = pd.Timestamp("2100-01-01")
SEED = 42


def run(con, label, sql):
    t = time.time()
    print(f"  {label} ...", end="", flush=True)
    con.execute(sql)
    print(f" {time.time() - t:.0f}s", flush=True)


def acct_num(s: pd.Series) -> pd.Series:
    return s.str.extract(r"(\d+)$")[0].astype("int64")


def make_cutoffs(raw: Path, use_cutoff: bool) -> pd.DataFrame:
    """Per-account cutoff timestamp (transactions at or after it are ignored)."""
    acc = pd.read_parquet(raw / "accounts.parquet", columns=["account_id", "account_opening_date"])
    acc["aid"] = acct_num(acc["account_id"])
    acc["cutoff_ts"] = NO_CUTOFF
    if not use_cutoff:
        return acc[["aid", "cutoff_ts"]]

    lab = pd.read_parquet(raw / "train_labels.parquet", columns=["account_id", "is_mule", "mule_flag_date"])
    lab["aid"] = acct_num(lab["account_id"])
    lab["flag"] = pd.to_datetime(lab["mule_flag_date"], errors="coerce")
    acc = acc.merge(lab[["aid", "is_mule", "flag"]], on="aid", how="left")
    opened = pd.to_datetime(acc["account_opening_date"], errors="coerce")

    is_mule = acc["is_mule"].eq(1)
    has_flag = acc["flag"].notna() & is_mule
    acc.loc[has_flag, "cutoff_ts"] = acc.loc[has_flag, "flag"].dt.normalize()

    # every other labelled account: random mule flag date that is after its opening (+7 days)
    pool = np.sort(acc.loc[has_flag, "flag"].dt.normalize().to_numpy())
    others = acc["is_mule"].notna() & ~has_flag
    rng = np.random.default_rng(SEED)
    if len(pool):
        earliest = (opened[others] + pd.Timedelta(days=7)).fillna(pd.Timestamp(pool[0])).to_numpy()
        lo = np.searchsorted(pool, earliest)
        ok = lo < len(pool)
        pick = np.full(others.sum(), np.datetime64(NO_CUTOFF), dtype="datetime64[ns]")
        idx = lo[ok] + (rng.random(ok.sum()) * (len(pool) - lo[ok])).astype(int)
        pick[ok] = pool[idx]
        acc.loc[others, "cutoff_ts"] = pick
    n_mule_cut = int(has_flag.sum())
    print(f"  cutoff mode: {n_mule_cut:,} mules cut at their flag date, "
          f"{int(others.sum()):,} other labelled accounts at a matched random date")
    if is_mule.sum() and n_mule_cut < is_mule.sum():
        print(f"  note: {int(is_mule.sum()) - n_mule_cut} mules have no flag date and got a random date")
    return acc[["aid", "cutoff_ts"]]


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
            SELECT {ID.format(c='t.transaction_id')} AS tid,
                   {ID.format(c='t.account_id')} AS aid,
                   {ID.format(c='t.counterparty_id')} AS cp,
                   TRY_CAST(t.transaction_timestamp AS TIMESTAMP) AS ts,
                   t.amount, (t.txn_type = 'C') AS credit, t.channel, t.mcc_code AS mcc
            FROM read_parquet('{tx_glob}') t
            WHERE t.transaction_id >= '{lo}' AND t.transaction_id < '{hi}'"""
        if extra:
            sel = f"""
            SELECT b.* EXCLUDE (tid), b.aid % {buckets} AS bucket,
                   (x.transaction_sub_type = 'cash') AS is_cash,
                   (x.atm_deposit_channel_code IS NOT NULL) AS atm_dep,
                   CASE WHEN x.ip_address IS NOT NULL THEN hash(x.ip_address) END AS ip_h,
                   x.latitude AS lat, x.longitude AS lon, x.balance_after_transaction AS bal
            FROM ({base}) b
            LEFT JOIN (SELECT {ID.format(c='transaction_id')} AS tid, transaction_sub_type,
                              atm_deposit_channel_code, ip_address, latitude, longitude,
                              balance_after_transaction
                       FROM read_parquet('{add_glob}')
                       WHERE transaction_id >= '{lo}' AND transaction_id < '{hi}') x
              USING (tid)"""
        else:
            sel = f"SELECT b.* EXCLUDE (tid), b.aid % {buckets} AS bucket FROM ({base}) b"
        run(con, f"1/5 splitting transactions, chunk {k + 1}/{n_chunks}", f"""
            COPY ({sel}) TO '{parts.as_posix()}'
            (FORMAT parquet, PARTITION_BY (bucket), OVERWRITE_OR_IGNORE true,
             FILENAME_PATTERN 'c{k}_{{i}}')""")


def mcc_reference(con, parts):
    run(con, "2/5 typical amount per merchant type (MCC)", f"""
        CREATE TABLE mccref AS
        SELECT mcc, APPROX_QUANTILE(amount, 0.5) AS mcc_med
        FROM read_parquet('{parts.as_posix()}/*/*.parquet') GROUP BY mcc""")


def bucket_features(con, parts, buckets, extra):
    ch = ", ".join(f"AVG((channel = '{c}')::INT) AS ch_{c.lower()}" for c in CHANNELS)
    ex = """,
        AVG(is_cash::INT) AS cash_share,
        SUM(CASE WHEN is_cash AND NOT credit THEN amount ELSE 0 END) AS cash_out_amt,
        AVG(atm_dep::INT) AS atm_deposit_share,
        COUNT(DISTINCT ip_h) AS n_ips, AVG((ip_h IS NOT NULL)::INT) AS ip_share,
        COALESCE(STDDEV(lat), 0) + COALESCE(STDDEV(lon), 0) AS geo_spread,
        AVG(bal) AS mean_balance_after, MIN(bal) AS min_balance_after,
        AVG((bal < 1000)::INT) AS near_zero_balance_share,
        AVG(CASE WHEN NOT credit THEN (bal < 1000)::INT END) AS debit_to_zero_share""" if extra else ""
    for i in range(buckets):
        # only transactions before each account's cutoff
        src = f"""(SELECT t.*, k.cutoff_ts, k.mobile_ts
                   FROM read_parquet('{parts.as_posix()}/bucket={i}/*.parquet') t
                   JOIN cut k USING (aid) WHERE t.ts < k.cutoff_ts)"""
        verb = "CREATE TABLE {t} AS" if i == 0 else "INSERT INTO {t}"
        sqls = [f"""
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
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts,
                   ANY_VALUE(cutoff_ts) AS cutoff_ts
            FROM {src} GROUP BY aid""",
                f"""
            {verb.format(t='dyf')}
            SELECT aid, COUNT(*) AS active_days, MAX(n) AS max_tx_day, MAX(cin) AS max_in_day,
                   AVG((cin > 0 AND cout >= 0.8 * cin)::INT) AS passthrough_day_share,
                   AVG((cin > 0)::INT) AS credit_day_share, STDDEV(n) AS std_tx_day
            FROM (SELECT aid, ts::DATE AS d, COUNT(*) AS n,
                         SUM(CASE WHEN credit THEN amount ELSE 0 END) AS cin,
                         SUM(CASE WHEN NOT credit THEN amount ELSE 0 END) AS cout
                  FROM {src} GROUP BY ALL)
            GROUP BY aid""",
                # new: behaviour in windows (first 30 days, last 30 days, around a mobile-number change)
                f"""
            {verb.format(t='wnf')}
            WITH b AS (SELECT *, MIN(ts) OVER (PARTITION BY aid) AS f_ts,
                              MAX(ts) OVER (PARTITION BY aid) AS l_ts FROM {src})
            SELECT aid,
                   SUM((ts < f_ts + INTERVAL 30 DAY)::INT) / COUNT(*) AS first30_tx_share,
                   SUM(CASE WHEN ts < f_ts + INTERVAL 30 DAY AND credit THEN amount ELSE 0 END)
                       / (SUM(CASE WHEN credit THEN amount ELSE 0 END) + 1) AS first30_in_share,
                   SUM((ts > l_ts - INTERVAL 30 DAY)::INT) / COUNT(*) AS last30_tx_share,
                   SUM(CASE WHEN ts > l_ts - INTERVAL 30 DAY AND credit THEN amount ELSE 0 END)
                       / (SUM(CASE WHEN credit THEN amount ELSE 0 END) + 1) AS last30_in_share,
                   (SUM((ts >= mobile_ts AND ts < mobile_ts + INTERVAL 30 DAY)::INT) + 1.0)
                       / (SUM((ts < mobile_ts AND ts >= mobile_ts - INTERVAL 30 DAY)::INT) + 1.0)
                       AS post_mobile_spike,
                   MAX(cp_in_share) AS top_sender_share
            FROM (SELECT *, SUM(CASE WHEN credit THEN amount ELSE 0 END) OVER (PARTITION BY aid, cp)
                            / NULLIF(SUM(CASE WHEN credit THEN amount ELSE 0 END) OVER (PARTITION BY aid), 0)
                            AS cp_in_share FROM b)
            GROUP BY aid""",
                # new: signals modelled on the bank's own alert reasons
                f"""
            {verb.format(t='alf')}
            WITH d AS (SELECT aid, ts::DATE AS d, COUNT(*) AS n FROM {src} GROUP BY ALL),
            g AS (SELECT aid, d, n, date_diff('day', LAG(d) OVER (PARTITION BY aid ORDER BY d), d) AS gap FROM d),
            r AS (SELECT aid, MAX(gap) AS max_gap_days, ARG_MAX(d, gap) AS react_d FROM g GROUP BY aid),
            m AS (SELECT t.aid,
                         AVG(ABS(LN((ABS(t.amount) + 1) / (ABS(r2.mcc_med) + 1)))) AS mcc_amount_dev,
                         AVG((ABS(t.amount) > 10 * ABS(r2.mcc_med))::INT) AS mcc_amount_outlier_share
                  FROM {src} t JOIN mccref r2 USING (mcc) GROUP BY t.aid),
            sal AS (SELECT aid,
                           SUM(CASE WHEN months >= 3 THEN amt ELSE 0 END) / NULLIF(SUM(amt), 0) AS regular_credit_share,
                           SUM((months >= 3)::INT) AS n_regular_payers
                    FROM (SELECT aid, cp, COUNT(DISTINCT date_trunc('month', ts)) AS months, SUM(amount) AS amt
                          FROM {src} WHERE credit GROUP BY aid, cp) GROUP BY aid)
            SELECT r.aid, r.max_gap_days,
                   SUM(CASE WHEN g.d >= r.react_d AND g.d < r.react_d + INTERVAL 30 DAY THEN g.n ELSE 0 END) * 1.0
                       / SUM(g.n) AS post_dormancy_share,
                   ANY_VALUE(m.mcc_amount_dev) AS mcc_amount_dev,
                   ANY_VALUE(m.mcc_amount_outlier_share) AS mcc_amount_outlier_share,
                   ANY_VALUE(sal.regular_credit_share) AS regular_credit_share,
                   ANY_VALUE(sal.n_regular_payers) AS n_regular_payers
            FROM r JOIN g USING (aid) LEFT JOIN m USING (aid) LEFT JOIN sal USING (aid)
            GROUP BY r.aid, r.max_gap_days""",
                f"{verb.format(t='pairs')} SELECT DISTINCT aid, cp FROM {src}"]
        if extra:
            sqls.append(f"{verb.format(t='ippairs')} SELECT DISTINCT aid, ip_h FROM {src} WHERE ip_h IS NOT NULL")
        run(con, f"2/5 account features, bucket {i + 1}/{buckets}", ";\n".join(sqls))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="data/raw")
    ap.add_argument("--out", default="data/processed/features.parquet")
    ap.add_argument("--memory", default="3GB", help="RAM DuckDB may use")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--buckets", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=20_000_000, help="transactions per split chunk")
    ap.add_argument("--extra", action="store_true", help="also use transactions_additional (cash, balance, IP)")
    ap.add_argument("--cutoff", action="store_true", help="fair-cutoff mode (see top of file)")
    ap.add_argument("--skip-split", action="store_true", help="reuse step 1 output from a run with the same --extra")
    a = ap.parse_args()

    raw_p = Path(a.raw)
    raw = raw_p.as_posix()
    work = Path("data/processed")
    parts = work / ("tx_parts_extra" if a.extra else "tx_parts")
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
    print(f"Building features (cutoff={'on' if a.cutoff else 'off'}, extra={'on' if a.extra else 'off'})")
    cut = make_cutoffs(raw_p, a.cutoff)
    mob = pd.read_parquet(raw_p / "accounts.parquet", columns=["account_id", "last_mobile_update_date"])
    mob["aid"] = acct_num(mob["account_id"])
    mob["mobile_ts"] = pd.to_datetime(mob["last_mobile_update_date"], errors="coerce")
    cut = cut.merge(mob[["aid", "mobile_ts"]], on="aid", how="left")
    cut.loc[cut["mobile_ts"] >= cut["cutoff_ts"], "mobile_ts"] = pd.NaT   # change happened after cutoff: unknown then
    con.register("cut_df", cut)
    con.execute("CREATE TABLE cut AS SELECT * FROM cut_df")

    if not (a.skip_split and parts.exists()):
        split_transactions(con, raw, parts, a.buckets, a.chunk, a.extra)
    mcc_reference(con, parts)
    bucket_features(con, parts, a.buckets, a.extra)
    pairs_out = Path(a.out).with_name(Path(a.out).stem + "_pairs.parquet")
    run(con, "saving the money network for association signals",
        f"COPY pairs TO '{pairs_out.as_posix()}' (FORMAT parquet)")

    run(con, "3/5 counterparty sharing (graph signal)", """
        CREATE TABLE cpf AS
        WITH deg AS (SELECT cp, COUNT(*) AS deg FROM pairs GROUP BY cp)
        SELECT p.aid, AVG(deg) AS cp_mean_degree, MAX(deg) AS cp_max_degree,
               AVG((deg = 1)::INT) AS cp_exclusive_share,
               SUM((deg >= 20)::INT) AS n_hub_counterparties
        FROM pairs p JOIN deg USING (cp) GROUP BY p.aid;
        DROP TABLE pairs;
    """)
    if a.extra:
        run(con, "4/5 shared IP addresses (device signal)", """
            CREATE TABLE ipf AS
            WITH deg AS (SELECT ip_h, COUNT(*) AS deg FROM ippairs GROUP BY ip_h)
            SELECT p.aid, MAX(deg) AS ip_max_accounts, AVG(deg) AS ip_mean_accounts,
                   SUM((deg BETWEEN 2 AND 20)::INT) AS n_small_shared_ips
            FROM ippairs p JOIN deg USING (ip_h) GROUP BY p.aid;
            DROP TABLE ippairs;
        """)
    else:
        print("  4/5 skipped (use --extra for cash, balance and IP signals)")

    def since(col):   # days from a date column to the account's reference date; NULL if the date is after it
        return (f"CASE WHEN TRY_CAST({col} AS DATE) <= ref.r THEN "
                f"date_diff('day', TRY_CAST({col} AS DATE), ref.r) END")

    run(con, "5/5 join account, customer and product tables", f"""
        CREATE TABLE feats AS
        WITH gmax AS (SELECT MAX(last_ts)::DATE AS g FROM txf),
        ref AS (SELECT c.aid, LEAST(c.cutoff_ts::DATE, gmax.g) AS r FROM cut c CROSS JOIN gmax),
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
               {since('acc.account_opening_date')} AS account_age_days,
               date_diff('day', TRY_CAST(acc.account_opening_date AS DATE), txf.first_ts::DATE) AS days_open_to_first_tx,
               {since('acc.last_mobile_update_date')} AS days_since_mobile_update,
               (TRY_CAST(acc.last_mobile_update_date AS DATE) <= ref.r)::INT AS mobile_updated,
               {since('acc.last_kyc_date')} AS days_since_kyc,
               date_diff('year', TRY_CAST(cus.date_of_birth AS DATE), ref.r) AS cust_age,
               {since('cus.relationship_start_date')} AS relationship_days,
               {since('dem.address_last_update_date')} AS days_since_address_update,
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
               txf.* EXCLUDE (aid, first_ts, last_ts, cutoff_ts),
               txf.out_amt / (txf.in_amt + 1) AS out_in_ratio,
               txf.in_amt / NULLIF(acc.avg_balance, 0) AS turnover_to_balance,
               txf.in_amt / (ABS(acc.monthly_avg_balance) + 1) AS income_mismatch,
               dyf.max_in_day / (ABS(acc.avg_balance) + 1) AS max_day_in_to_balance,
               alf.* EXCLUDE (aid),
               cpf.* EXCLUDE (aid),
               dyf.* EXCLUDE (aid),
               wnf.* EXCLUDE (aid),
               {"ipf.* EXCLUDE (aid), txf.cash_out_amt / (txf.in_amt + 1) AS cash_out_ratio," if a.extra else ""}
               txf.n_tx / NULLIF(dyf.active_days, 0) AS tx_per_active_day,
               date_diff('day', txf.first_ts, txf.last_ts) + 1 AS span_days,
               dem.gender AS _gender,
               TRY_CAST(acc.account_opening_date AS DATE) AS _open_date,
               ref.r AS _ref_date,
               acc.branch_code AS _branch
        FROM acc
        JOIN ref ON ref.aid = acc.aid
        LEFT JOIN sch USING (account_id)
        LEFT JOIN cal USING (account_id)
        LEFT JOIN cus USING (customer_id)
        LEFT JOIN dem USING (customer_id)
        LEFT JOIN prd USING (customer_id)
        LEFT JOIN n_acc USING (customer_id)
        LEFT JOIN txf ON txf.aid = acc.aid
        LEFT JOIN cpf ON cpf.aid = acc.aid
        LEFT JOIN dyf ON dyf.aid = acc.aid
        LEFT JOIN wnf ON wnf.aid = acc.aid
        LEFT JOIN alf ON alf.aid = acc.aid
        {"LEFT JOIN ipf ON ipf.aid = acc.aid" if a.extra else ""}
    """)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY feats TO '{Path(a.out).as_posix()}' (FORMAT parquet)")
    n, k = con.execute("SELECT COUNT(*), (SELECT COUNT(*) FROM (DESCRIBE feats)) FROM feats").fetchone()
    con.close()
    print(f"Saved {n:,} accounts x {k} columns to {a.out} in {(time.time() - t0) / 60:.1f} min")
    print("You can delete data/processed/tx_parts*, work.duckdb and duckdb_tmp to free disk space.")


if __name__ == "__main__":
    main()
