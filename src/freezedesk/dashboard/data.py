"""Data access for the dashboard. Everything is read from local files only."""
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

FRIENDLY = {
    "regular_credit_share": "Share of income from regular (salary-like) payers",
    "n_regular_payers": "Number of regular monthly payers",
    "days_since_kyc": "Days since last KYC",
    "account_age_days": "Account age (days)",
    "product_code": "Account product",
    "mcc_amount_dev": "Unusual amounts for the merchant type",
    "mcc_amount_outlier_share": "Share of amounts >10x typical for merchant",
    "n_cp": "Number of different counterparties",
    "n_senders": "Number of different senders",
    "n_receivers": "Number of different receivers",
    "max_gap_days": "Longest quiet period (days)",
    "post_dormancy_share": "Activity right after the longest quiet period",
    "cp_mean_degree": "How shared its counterparties are",
    "n_hub_counterparties": "Counterparties shared with 20+ accounts",
    "max_tx_day": "Busiest day (transactions)",
    "round_share": "Share of round amounts",
    "structuring_share": "Share just under Rs 50,000",
    "days_open_to_first_tx": "Days from opening to first transaction",
    "first30_tx_share": "Activity in first 30 days",
    "last30_tx_share": "Activity in last 30 days",
    "top_sender_share": "Share of income from the top sender",
    "passthrough_day_share": "Days where money left as fast as it came",
    "out_in_ratio": "Money out / money in",
    "income_mismatch": "Turnover vs balance (income mismatch)",
    "span_days": "Days between first and last transaction",
    "active_days": "Days with any activity",
    "night_share": "Night-time activity (00:00-06:00)",
    "post_mobile_spike": "Spike after mobile-number change",
    "assoc_n_cp_with_mule": "Counterparties linked to known mules",
    "assoc_share_cp_with_mule": "Share of counterparties linked to known mules",
    "assoc_neighbour_mule_rate": "Mule rate among its neighbours",
    "assoc_max_cp_mule_rate": "Highest mule rate of any counterparty",
    "assoc_branch_mule_rate": "Mule rate at its branch",
    "cash_out_ratio": "Cash withdrawn / money in",
    "near_zero_balance_share": "How often balance hits ~0",
    "ip_max_accounts": "Most accounts sharing one of its IPs",
    "in_amt": "Total money in (Rs)",
    "out_amt": "Total money out (Rs)",
    "max_amt": "Largest transaction (Rs)",
    "scheme_code": "Government scheme",
    "product_family": "Product family",
    "days_since_mobile_update": "Days since mobile number change",
    "n_tx": "Number of transactions",
}


def friendly(col: str) -> str:
    if col in FRIENDLY:
        return FRIENDLY[col]
    if col.startswith("ch_"):
        return f"Share of {col[3:].upper()} channel"
    return col.replace("_", " ")


def tags(processed: Path):
    return sorted(re.sub(r"^scores_?", "", p.stem) for p in processed.glob("scores*.parquet"))


class Store:
    def __init__(self, tag: str, raw: Path, processed: Path, reports: Path = Path("reports")):
        sfx = f"_{tag}" if tag else ""
        self.tag, self.raw, self.processed = tag, raw, processed
        self.metrics = json.loads((reports / f"metrics{sfx}.json").read_text())
        self.shap = pd.read_csv(reports / f"shap_importance{sfx}.csv", index_col=0)["mean_abs_shap"]
        self.oof = pd.read_parquet(processed / f"oof_predictions{sfx}.parquet")
        self.scores = pd.read_parquet(processed / f"scores{sfx}.parquet")
        self.feat_path = Path(self.metrics["features"])
        if not self.feat_path.exists():
            self.feat_path = processed / self.feat_path.name
        self.features = pd.read_parquet(self.feat_path)
        self.pairs_path = self.feat_path.with_name(self.feat_path.stem + "_pairs.parquet")
        lab = raw / "train_labels.parquet"
        self.labels = pd.read_parquet(lab, columns=["account_id", "is_mule"]) if lab.exists() else None
        self.parts = next((p for p in (processed / "tx_parts_extra", processed / "tx_parts") if p.exists()), None)
        self.con = duckdb.connect()

    # ---------- evaluation (out-of-fold, honest) ----------
    def oof_with_groups(self):
        g = self.features[["account_id", "_gender", "rural_branch", "scheme_code", "product_family"]]
        return self.oof.merge(g, on="account_id", how="left")

    @staticmethod
    def confusion(y, p, thr):
        f = p >= thr
        tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
        fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                "false_alarm_rate": fp / max(fp + tn, 1)}

    # ---------- one account ----------
    @staticmethod
    def aid(account_id: str) -> int:
        return int(re.search(r"(\d+)$", account_id).group(1))

    def daily_activity(self, account_id: str) -> pd.DataFrame:
        if self.parts is None:
            return pd.DataFrame()
        buckets = len(list(self.parts.glob("bucket=*")))
        a = self.aid(account_id)
        path = (self.parts / f"bucket={a % buckets}").as_posix()
        return self.con.execute(f"""
            SELECT ts::DATE AS day,
                   SUM(CASE WHEN credit THEN amount ELSE 0 END) AS money_in,
                   SUM(CASE WHEN NOT credit THEN amount ELSE 0 END) AS money_out,
                   COUNT(*) AS transactions
            FROM read_parquet('{path}/*.parquet') WHERE aid = {a}
            GROUP BY 1 ORDER BY 1""").df()

    def neighbours(self, account_id: str, max_cp: int = 15, max_acc: int = 40):
        """Counterparties of an account and the other accounts that share them."""
        if not self.pairs_path.exists():
            return pd.DataFrame()
        a = self.aid(account_id)
        known = ""
        if self.labels is not None:
            lab = self.labels.assign(aid=self.labels["account_id"].str.extract(r"(\d+)$")[0].astype("int64"))
            self.con.register("lab", lab[["aid", "is_mule"]])
            known = "LEFT JOIN lab USING (aid)"
        df = self.con.execute(f"""
            WITH p AS (SELECT * FROM read_parquet('{self.pairs_path.as_posix()}')),
            mine AS (SELECT cp FROM p WHERE aid = {a}),
            deg AS (SELECT cp, COUNT(*) AS deg FROM p JOIN mine USING (cp) GROUP BY cp
                    ORDER BY deg DESC LIMIT {max_cp}),
            others AS (SELECT p.cp, p.aid FROM p JOIN deg USING (cp) WHERE p.aid <> {a})
            SELECT o.cp, d.deg, o.aid, {"lab.is_mule" if known else "NULL AS is_mule"}
            FROM others o JOIN deg d USING (cp) {known}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY o.cp ORDER BY {"lab.is_mule DESC NULLS LAST," if known else ""} o.aid) <= 6
            LIMIT {max_acc}""").df()
        return df

    def cp_summary(self, account_id: str, top: int = 15) -> pd.DataFrame:
        """For each counterparty of the account: how many accounts use it, how many are known mules."""
        if not self.pairs_path.exists():
            return pd.DataFrame()
        a = self.aid(account_id)
        mule, own = "0", "0"
        if self.labels is not None:
            own = f"COALESCE(MAX(CASE WHEN p.aid = {a} THEN l.is_mule END), 0)"
            lab = self.labels.assign(aid=self.labels["account_id"].str.extract(r"(\d+)$")[0].astype("int64"))
            self.con.register("lab2", lab[["aid", "is_mule"]])
            mule = "SUM(COALESCE(l.is_mule, 0))"
        return self.con.execute(f"""
            WITH p AS (SELECT * FROM read_parquet('{self.pairs_path.as_posix()}')),
            mine AS (SELECT cp FROM p WHERE aid = {a})
            SELECT 'CP_' || lpad(p.cp::VARCHAR, 6, '0') AS counterparty,
                   COUNT(*) - 1 AS other_accounts,
                   {mule} - {own} AS known_mules_linked
            FROM p JOIN mine USING (cp) {"LEFT JOIN lab2 l USING (aid)" if self.labels is not None else ""}
            GROUP BY p.cp ORDER BY known_mules_linked DESC, other_accounts DESC LIMIT {top}""").df()

    def decisions_path(self) -> Path:
        return self.processed / "decisions.csv"
