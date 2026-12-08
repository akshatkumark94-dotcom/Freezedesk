"""Build one row of features per account from the RBIH NFPC files.

Uses DuckDB so the ~400M transactions are streamed from disk instead of
loaded into RAM. Output: data/processed/features.parquet

Usage:
    python -m freezedesk.build_features data/raw            # transactions only (faster)
    python -m freezedesk.build_features data/raw --extra    # + cash / balance / IP table (slower)
    python -m freezedesk.build_features data/raw --memory 6GB

Leakage rule: nothing that is written AFTER an investigation is used as a
feature (account_status, freeze_date, unfreeze_date, mule_flag_date,
alert_reason, flagged_by_branch). Personal data (name, phone, address,
gender) is not used as a feature; gender is kept only for the fairness check.
"""
import argparse
import time
from pathlib import Path

import duckdb

ROUND_MIN = 1000          # "round amount" = multiple of 1,000 and >= 1,000
STRUCT_LO, STRUCT_HI = 45000, 50000   # just under the ₹50k reporting line


def step(con, label, sql):
    t = time.time()
    print(f"  {label} ...", end="", flush=True)
    con.execute(sql)
    print(f" {time.time() - t:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="data/raw")
    ap.add_argument("--out", default="data/processed/features.parquet")
    ap.add_argument("--memory", default="4GB", help="RAM DuckDB may use")
    ap.add_argument("--extra", action="store_true", help="also use transactions_additional")
    a = ap.parse_args()

    raw = Path(a.raw).as_posix()
    tmp = Path("data/processed/duckdb_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'")
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")

    tx_glob = f"{raw}/transactions/*/*.parquet"
    print("Building features (this can take 10-40 min on a laptop)")

    step(con, "1/6 daily totals per account", f"""
        CREATE TABLE daily AS
        SELECT account_id,
               CAST(TRY_CAST(transaction_timestamp AS TIMESTAMP) AS DATE) AS d,
               COUNT(*) AS n,
               SUM(CASE WHEN txn_type='C' THEN amount ELSE 0 END) AS cin,
               SUM(CASE WHEN txn_type='D' THEN amount ELSE 0 END) AS cout,
               SUM(CASE WHEN txn_type='C' THEN 1 ELSE 0 END) AS ncin
        FROM read_parquet('{tx_glob}')
        GROUP BY ALL
    """)

    step(con, "2/6 account-level transaction stats", f"""
        CREATE TABLE txf AS
        WITH t AS (
            SELECT account_id, amount, txn_type, channel, mcc_code, counterparty_id,
                   TRY_CAST(transaction_timestamp AS TIMESTAMP) AS ts
            FROM read_parquet('{tx_glob}')
        )
        SELECT account_id,
               COUNT(*)                                        AS n_tx,
               SUM(CASE WHEN txn_type='C' THEN 1 ELSE 0 END)   AS n_credit,
               SUM(CASE WHEN txn_type='C' THEN amount ELSE 0 END) AS in_amt,
               SUM(CASE WHEN txn_type='D' THEN amount ELSE 0 END) AS out_amt,
               AVG(amount) AS mean_amt, MAX(amount) AS max_amt, STDDEV(amount) AS std_amt,
               MEDIAN(amount) AS median_amt,
               COUNT(DISTINCT counterparty_id)                 AS n_cp,
               COUNT(DISTINCT CASE WHEN txn_type='C' THEN counterparty_id END) AS n_senders,
               COUNT(DISTINCT CASE WHEN txn_type='D' THEN counterparty_id END) AS n_receivers,
               COUNT(DISTINCT mcc_code)                        AS n_mcc,
               COUNT(DISTINCT channel)                         AS n_channels,
               AVG(CASE WHEN amount >= {ROUND_MIN} AND amount % {ROUND_MIN} = 0 THEN 1 ELSE 0 END) AS round_share,
               AVG(CASE WHEN amount >= {STRUCT_LO} AND amount < {STRUCT_HI} THEN 1 ELSE 0 END)   AS structuring_share,
               AVG(CASE WHEN hour(ts) < 6 THEN 1 ELSE 0 END)   AS night_share,
               AVG(CASE WHEN dayofweek(ts) IN (0,6) THEN 1 ELSE 0 END) AS weekend_share,
               AVG(CASE WHEN amount < 100 THEN 1 ELSE 0 END)   AS tiny_share,
               {", ".join(f"AVG(CASE WHEN channel='{c}' THEN 1 ELSE 0 END) AS ch_{c.lower()}"
                          for c in ["UPC","UPD","IPM","P2A","STD","END","NTD","FTD","RCD",
                                    "MCR","MAC","TPD","CHQ","APD","FTC","CCL"])},
               MIN(ts) AS first_ts, MAX(ts) AS last_ts
        FROM t GROUP BY account_id
    """)

    step(con, "3/6 counterparty sharing (graph signal)", f"""
        CREATE TABLE cpf AS
        WITH cp_deg AS (
            SELECT counterparty_id, COUNT(DISTINCT account_id) AS deg
            FROM read_parquet('{tx_glob}') GROUP BY counterparty_id
        ),
        pairs AS (
            SELECT DISTINCT account_id, counterparty_id
            FROM read_parquet('{tx_glob}')
        )
        SELECT p.account_id,
               AVG(c.deg) AS cp_mean_degree,
               MAX(c.deg) AS cp_max_degree,
               AVG(CASE WHEN c.deg = 1 THEN 1 ELSE 0 END) AS cp_exclusive_share
        FROM pairs p JOIN cp_deg c USING (counterparty_id)
        GROUP BY p.account_id
    """)

    step(con, "4/6 pass-through and burst signals from daily totals", """
        CREATE TABLE dyf AS
        SELECT account_id,
               COUNT(*) AS active_days,
               MAX(n) AS max_tx_day,
               MAX(cin) AS max_in_day,
               AVG(CASE WHEN cin > 0 AND cout >= 0.8 * cin THEN 1 ELSE 0 END) AS passthrough_day_share,
               AVG(CASE WHEN cin > 0 THEN 1 ELSE 0 END) AS credit_day_share,
               STDDEV(n) AS std_tx_day
        FROM daily GROUP BY account_id
    """)

    extra_cols = ""
    if a.extra:
        add_glob = f"{raw}/transactions_additional/*/*.parquet"
        step(con, "5/6 cash, balance and IP signals (extra)", f"""
            CREATE TABLE exf AS
            SELECT t.account_id,
                   AVG(CASE WHEN x.transaction_sub_type='cash' THEN 1 ELSE 0 END) AS cash_share,
                   SUM(CASE WHEN x.transaction_sub_type='cash' AND t.txn_type='D' THEN t.amount ELSE 0 END) AS cash_out_amt,
                   AVG(CASE WHEN x.atm_deposit_channel_code IS NOT NULL THEN 1 ELSE 0 END) AS atm_deposit_share,
                   COUNT(DISTINCT x.ip_address) AS n_ips,
                   AVG(CASE WHEN x.ip_address IS NOT NULL THEN 1 ELSE 0 END) AS ip_share,
                   STDDEV(x.latitude) + STDDEV(x.longitude) AS geo_spread,
                   AVG(x.balance_after_transaction) AS mean_balance_after,
                   MIN(x.balance_after_transaction) AS min_balance_after,
                   AVG(CASE WHEN x.balance_after_transaction < 1000 THEN 1 ELSE 0 END) AS near_zero_balance_share
            FROM read_parquet('{tx_glob}') t
            JOIN read_parquet('{add_glob}') x USING (transaction_id)
            GROUP BY t.account_id
        """)
        extra_cols = "LEFT JOIN exf USING (account_id)"
    else:
        print("  5/6 skipped (run with --extra for cash/balance/IP features)")

    step(con, "6/6 join account, customer and product tables", f"""
        CREATE TABLE feats AS
        WITH ref AS (SELECT MAX(last_ts) AS ref_ts FROM txf),
        acc AS (SELECT * FROM read_parquet('{raw}/accounts.parquet')),
        cal AS (SELECT * FROM read_parquet('{raw}/customer_account_linkage.parquet')),
        n_acc AS (SELECT customer_id, COUNT(*) AS cust_n_accounts FROM cal GROUP BY customer_id),
        cus AS (SELECT * FROM read_parquet('{raw}/customers.parquet')),
        dem AS (SELECT customer_id, gender, joint_account_flag, nri_flag,
                       address_last_update_date FROM read_parquet('{raw}/demographics.parquet')),
        prd AS (SELECT * FROM read_parquet('{raw}/product_details.parquet')),
        sch AS (SELECT * FROM read_parquet('{raw}/accounts-additional.parquet'))
        SELECT acc.account_id,
               -- account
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
               -- customer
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
               -- transactions
               txf.* EXCLUDE (account_id, first_ts, last_ts),
               txf.out_amt / (txf.in_amt + 1) AS out_in_ratio,
               txf.in_amt / NULLIF(acc.avg_balance, 0) AS turnover_to_balance,
               cpf.* EXCLUDE (account_id),
               dyf.* EXCLUDE (account_id),
               txf.n_tx / NULLIF(dyf.active_days, 0) AS tx_per_active_day,
               date_diff('day', txf.first_ts, txf.last_ts) + 1 AS span_days,
               {"exf.* EXCLUDE (account_id), exf.cash_out_amt / (txf.in_amt + 1) AS cash_out_ratio," if a.extra else ""}
               -- kept only for the fairness check, never used as a model input
               dem.gender AS _gender,
               TRY_CAST(acc.account_opening_date AS DATE) AS _open_date
        FROM acc CROSS JOIN ref
        LEFT JOIN sch USING (account_id)
        LEFT JOIN cal USING (account_id)
        LEFT JOIN cus USING (customer_id)
        LEFT JOIN dem USING (customer_id)
        LEFT JOIN prd USING (customer_id)
        LEFT JOIN n_acc USING (customer_id)
        LEFT JOIN txf USING (account_id)
        LEFT JOIN cpf USING (account_id)
        LEFT JOIN dyf USING (account_id)
        {extra_cols}
    """)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY feats TO '{Path(a.out).as_posix()}' (FORMAT parquet)")
    n, k = con.execute("SELECT COUNT(*), (SELECT COUNT(*) FROM (DESCRIBE feats)) FROM feats").fetchone()
    print(f"Saved {n:,} accounts x {k} columns to {a.out}")


if __name__ == "__main__":
    main()
