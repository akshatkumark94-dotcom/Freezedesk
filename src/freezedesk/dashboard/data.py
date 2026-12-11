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
    "mean_amt": "Average transaction (Rs)",
    "median_amt": "Typical transaction (Rs)",
    "std_amt": "Spread of transaction amounts",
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
    """Reads the small, precomputed files written by `python -m freezedesk.dashboard.prepare`.

    Nothing here scans the raw transactions, so every page opens in about a second.
    """

    def __init__(self, tag: str, raw: Path, processed: Path, reports: Path = Path("reports")):
        sfx = f"_{tag}" if tag else ""
        self.tag, self.raw, self.processed = tag, raw, processed
        self.dash = processed / f"dash{sfx}"
        self.metrics = json.loads((reports / f"metrics{sfx}.json").read_text())
        self.threshold = float(self.metrics.get("final_threshold", 0.5))
        self.shap = pd.read_csv(reports / f"shap_importance{sfx}.csv", index_col=0)["mean_abs_shap"]
        self.feat_path = Path(self.metrics["features"])
        if not self.feat_path.exists():
            self.feat_path = processed / self.feat_path.name
        self.queue = pd.read_parquet(self.dash / "queue.parquet").sort_values("rank").reset_index(drop=True)
        self.oof = pd.read_parquet(self.dash / "groups.parquet")
        self._weekly = self.dash / "weekly.parquet"
        self._by_aid = self.dash / "pairs_by_aid.parquet"
        self._by_cp = self.dash / "pairs_by_cp.parquet"
        self._cp_stats = self.dash / "cp_stats.parquet"
        self.has_activity = self._weekly.exists()
        self.has_network = self._by_aid.exists() and self._cp_stats.exists()

    @staticmethod
    def ready(processed: Path, tag: str) -> bool:
        sfx = f"_{tag}" if tag else ""
        d = processed / f"dash{sfx}"
        return (d / "queue.parquet").exists() and (d / "groups.parquet").exists()

    @staticmethod
    def _q(sql: str, params=None) -> pd.DataFrame:
        con = duckdb.connect()
        try:
            return con.execute(sql, params or []).df()
        finally:
            con.close()

    # ---------- evaluation (out-of-fold, honest) ----------
    @staticmethod
    def confusion(y, p, thr):
        f = p >= thr
        tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum())
        fn = int((~f & (y == 1)).sum()); tn = int((~f & (y == 0)).sum())
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                "false_alarm_rate": fp / max(fp + tn, 1)}

    def signal(self, col: str) -> pd.DataFrame:
        """One feature column for the labelled accounts (reads only that column)."""
        f = self._q(f'SELECT account_id, "{col}" FROM read_parquet(?)', [self.feat_path.as_posix()])
        return f.merge(self.oof[["account_id", "is_mule"]], on="account_id")

    # ---------- one account ----------
    @staticmethod
    def aid(account_id: str) -> int:
        return int(re.search(r"(\d+)$", account_id).group(1))

    def profile(self, account_id: str) -> pd.Series:
        f = self._q("SELECT * FROM read_parquet(?) WHERE account_id = ?", [self.feat_path.as_posix(), account_id])
        return f.iloc[0] if len(f) else pd.Series(dtype=object)

    def weekly(self, account_id: str) -> pd.DataFrame:
        if not self.has_activity:
            return pd.DataFrame()
        return self._q("SELECT week, money_in, money_out, n FROM read_parquet(?) WHERE aid = ? ORDER BY week",
                       [self._weekly.as_posix(), self.aid(account_id)])

    def counterparties(self, account_id: str, top: int = 15) -> pd.DataFrame:
        """Each counterparty of the account: how many other accounts use it and how many are known mules."""
        if not self.has_network:
            return pd.DataFrame()
        a = self.aid(account_id)
        own = self.queue.loc[self.queue.account_id == account_id, "is_mule"]
        own = int(own.iloc[0]) if len(own) and pd.notna(own.iloc[0]) else 0
        return self._q(f"""
            SELECT m.cp, s.deg - 1 AS other_accounts, s.mules - {own} AS known_mules
            FROM (SELECT cp FROM read_parquet(?) WHERE aid = ?) m
            JOIN read_parquet(?) s USING (cp)
            ORDER BY known_mules DESC, other_accounts DESC LIMIT {top}""",
                       [self._by_aid.as_posix(), a, self._cp_stats.as_posix()])

    def ego_network(self, account_id: str, cps: pd.DataFrame, per_cp: int = 6) -> pd.DataFrame:
        """Other accounts that share the given counterparties (known mules first)."""
        if cps.empty or not self._by_cp.exists():
            return pd.DataFrame(columns=["cp", "aid", "is_mule"])
        a = self.aid(account_id)
        ids = ",".join(str(int(c)) for c in cps["cp"])
        return self._q(f"""
            SELECT cp, aid, is_mule FROM read_parquet(?) WHERE cp IN ({ids}) AND aid <> ?
            QUALIFY ROW_NUMBER() OVER (PARTITION BY cp ORDER BY is_mule DESC NULLS LAST, aid) <= {per_cp}""",
                       [self._by_cp.as_posix(), a])

    def decisions_path(self) -> Path:
        return self.processed / "decisions.csv"
