"""Data access for the dashboard. Everything is read from local files only."""
import json
import re
from pathlib import Path

import duckdb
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
    "assoc_n_mule_neighbours": "Known mules sharing a small counterparty",
    "assoc_aa_mule": "Mules on rarely shared counterparties (weighted)",
    "assoc2_mean_rate": "Mule exposure two steps out (average)",
    "assoc2_max_rate": "Mule exposure two steps out (highest)",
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
    "first30_in_share": "Share of all money in that arrived in its first 30 days",
    "last30_in_share": "Share of all money in that arrived in the last 30 days",
    "avg_balance": "Average balance (Rs)",
    "monthly_avg_balance": "Monthly average balance (Rs)",
    "quarterly_avg_balance": "Quarterly average balance (Rs)",
    "daily_avg_balance": "Daily average balance (Rs)",
    "num_chequebooks": "Cheque books issued",
    "nomination": "Has a nominee",
    "cheque_availed": "Has a cheque book",
    "kyc_compliant": "KYC compliant",
    "rural_branch": "Rural branch",
    "mobile_updated": "Mobile number changed",
    "cust_age": "Customer age (years)",
    "relationship_days": "Days as a customer of the bank",
    "days_since_address_update": "Days since address change",
    "pan": "PAN on file",
    "aadhaar": "Aadhaar on file",
    "passport": "Passport on file",
    "mobile_banking": "Uses mobile banking",
    "internet_banking": "Uses internet banking",
    "atm_card": "Has an ATM card",
    "demat": "Has a demat account",
    "credit_card": "Has a credit card",
    "fastag": "Has a FASTag",
    "pin_mismatch": "Address PIN code differs from branch",
    "far_from_branch": "Lives far from its branch",
    "joint": "Joint account",
    "nri": "NRI account",
    "cust_n_accounts": "Accounts held by the same customer",
    "loan_count": "Loans held by the customer",
    "cc_count": "Cash-credit accounts held",
    "od_count": "Overdraft accounts held",
    "ka_count": "Kisan accounts held",
    "sa_count": "Savings accounts held",
    "loan_sum": "Total loan amount (Rs)",
    "cc_sum": "Total cash-credit amount (Rs)",
    "od_sum": "Total overdraft amount (Rs)",
    "ka_sum": "Total Kisan account amount (Rs)",
    "sa_sum": "Total savings amount (Rs)",
    "n_credit": "Number of credits (money in)",
    "n_mcc": "Number of different merchant types",
    "n_channels": "Number of different channels used",
    "weekend_share": "Share of activity on weekends",
    "tiny_share": "Share of tiny transactions (test payments)",
    "cash_share": "Share of transactions in cash",
    "cash_out_amt": "Cash withdrawn (Rs)",
    "atm_deposit_share": "Share of money in deposited at ATMs",
    "n_ips": "Number of different IP addresses",
    "ip_share": "Share of transactions with an IP address",
    "geo_spread": "How spread out its transaction locations are",
    "mean_balance_after": "Average balance after a transaction (Rs)",
    "min_balance_after": "Lowest balance after a transaction (Rs)",
    "debit_to_zero_share": "Share of debits that empty the account",
    "turnover_to_balance": "Money in / average balance",
    "max_day_in_to_balance": "Biggest day of money in / average balance",
    "cp_max_degree": "Most accounts sharing one of its counterparties",
    "cp_exclusive_share": "Share of counterparties used by this account only",
    "max_in_day": "Most money in on a single day (Rs)",
    "credit_day_share": "Share of active days with money in",
    "std_tx_day": "Day-to-day variation in activity",
    "ip_mean_accounts": "Average accounts sharing its IP addresses",
    "n_small_shared_ips": "IP addresses shared with a few other accounts",
    "tx_per_active_day": "Transactions per active day",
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
        self._ledger = self.dash / "ledger.parquet"
        self.has_ledger = self._ledger.exists()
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

    def _extra_path(self):
        """Signals computed during training (association signals), not stored in the features file.

        Written by train.py as data/processed/assoc_<tag>.parquet; older runs fall back to the API
        bundle (models/bundle_<tag>/features.parquet), which holds the same values."""
        sfx = f"_{self.tag}" if self.tag else ""
        for p in (self.processed / f"assoc{sfx}.parquet", Path("models") / f"bundle{sfx}" / "features.parquet"):
            if p.exists():
                return p
        return None

    def profile(self, account_id: str) -> pd.Series:
        f = self._q("SELECT * FROM read_parquet(?) WHERE account_id = ?", [self.feat_path.as_posix(), account_id])
        row = f.iloc[0] if len(f) else pd.Series(dtype=object)
        extra = self._extra_path()
        if extra is not None:
            e = self._q("SELECT * FROM read_parquet(?) WHERE account_id = ?", [extra.as_posix(), account_id])
            if len(e):
                e = e.iloc[0].drop("account_id")
                row = pd.concat([row, e[[c for c in e.index if c not in row.index or pd.isna(row.get(c))]]])
        return row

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

    def ledger(self, account_id: str) -> pd.DataFrame:
        """Full ledger of one top-scored account, with known-mule counts of each counterparty."""
        if not self.has_ledger:
            return pd.DataFrame()
        sql = "SELECT l.*, COALESCE(c.mules, 0) AS cp_mules, COALESCE(c.deg, 1) AS cp_accounts " \
              "FROM read_parquet(?) l LEFT JOIN read_parquet(?) c USING (cp) WHERE l.aid = ? ORDER BY l.ts"
        if not self._cp_stats.exists():
            sql = "SELECT *, 0 AS cp_mules, 1 AS cp_accounts FROM read_parquet(?) WHERE aid = ? ORDER BY ts"
            return self._q(sql, [self._ledger.as_posix(), self.aid(account_id)])
        return self._q(sql, [self._ledger.as_posix(), self._cp_stats.as_posix(), self.aid(account_id)])

    def decisions_path(self) -> Path:
        return self.processed / "decisions.csv"

    def case_status(self) -> pd.DataFrame:
        """Latest officer decision per account -> case status."""
        return case_status(self.decisions_path())

    def trail(self, account_id: str, first_cps: int = 8, per_cp: int = 4, expand: int = 8,
              second_cps: int = 2, max_deg: int = 500) -> dict:
        """Follow money two steps out: account -> counterparty -> account -> counterparty -> account.

        Counterparties used by more than `max_deg` accounts (big merchants, utilities) are skipped:
        sharing them says nothing. Returns edges plus counts of known mules at each step.
        """
        empty = {"edges": pd.DataFrame(columns=["src", "dst", "level"]), "hop1": 0, "hop1_mules": 0,
                 "hop2": 0, "hop2_mules": 0, "paths": pd.DataFrame()}
        if not (self.has_network and self._by_cp.exists()):
            return empty
        a = self.aid(account_id)
        bya, byc, cst = self._by_aid.as_posix(), self._by_cp.as_posix(), self._cp_stats.as_posix()
        con = duckdb.connect()
        try:
            con.execute(f"""CREATE TEMP TABLE c1 AS
                SELECT m.cp, s.deg, s.mules FROM (SELECT cp FROM read_parquet('{bya}') WHERE aid = {a}) m
                JOIN read_parquet('{cst}') s USING (cp) WHERE s.deg BETWEEN 2 AND {max_deg}""")
            if con.execute("SELECT COUNT(*) FROM c1").fetchall()[0][0] == 0:
                return empty
            ids1 = ",".join(str(r[0]) for r in con.execute("SELECT cp FROM c1").fetchall())
            con.execute(f"""CREATE TEMP TABLE a1 AS SELECT cp, aid, is_mule FROM read_parquet('{byc}')
                            WHERE cp IN ({ids1}) AND aid <> {a}""")
            hop1, hop1_m = con.execute("SELECT COUNT(DISTINCT aid), COUNT(DISTINCT CASE WHEN is_mule = 1 THEN aid END) "
                                       "FROM a1").fetchall()[0]
            # strongest links first: counterparties with known mules, then the most shared
            con.execute(f"CREATE TEMP TABLE c1t AS SELECT * FROM c1 ORDER BY mules DESC, deg DESC LIMIT {first_cps}")
            con.execute(f"""CREATE TEMP TABLE a1t AS SELECT a1.* FROM a1 JOIN c1t USING (cp)
                QUALIFY ROW_NUMBER() OVER (PARTITION BY a1.cp ORDER BY is_mule DESC NULLS LAST, aid) <= {per_cp}""")
            con.execute(f"""CREATE TEMP TABLE ex AS SELECT aid, MAX(COALESCE(is_mule, -1)) AS m FROM a1t
                            GROUP BY aid ORDER BY m DESC, aid LIMIT {expand}""")
            ex_ids = ",".join(str(r[0]) for r in con.execute("SELECT aid FROM ex").fetchall()) or "-1"
            con.execute(f"""CREATE TEMP TABLE c2 AS
                SELECT p.aid AS via, p.cp, s.deg, s.mules FROM read_parquet('{bya}') p
                JOIN read_parquet('{cst}') s USING (cp)
                WHERE p.aid IN ({ex_ids}) AND s.deg BETWEEN 2 AND {max_deg} AND p.cp NOT IN ({ids1})""")
            con.execute(f"""CREATE TEMP TABLE c2t AS SELECT * FROM c2
                QUALIFY ROW_NUMBER() OVER (PARTITION BY via ORDER BY mules DESC, deg DESC) <= {second_cps}""")
            ids2 = ",".join(str(r[0]) for r in con.execute("SELECT DISTINCT cp FROM c2t").fetchall()) or "-1"
            con.execute(f"""CREATE TEMP TABLE a2 AS SELECT cp, aid, is_mule FROM read_parquet('{byc}')
                            WHERE cp IN ({ids2}) AND aid <> {a} AND aid NOT IN (SELECT aid FROM a1)""")
            hop2, hop2_m = con.execute("SELECT COUNT(DISTINCT aid), COUNT(DISTINCT CASE WHEN is_mule = 1 THEN aid END) "
                                       "FROM a2").fetchall()[0]
            con.execute(f"""CREATE TEMP TABLE a2t AS SELECT * FROM a2
                QUALIFY ROW_NUMBER() OVER (PARTITION BY cp ORDER BY is_mule DESC NULLS LAST, aid) <= {per_cp - 1}""")
            edges = con.execute(f"""
                SELECT 'A{a}' AS src, 'C' || cp AS dst, 1 AS level, NULL::INT AS is_mule FROM c1t
                UNION ALL SELECT 'C' || cp, 'A' || aid, 2, is_mule FROM a1t
                UNION ALL SELECT 'A' || via, 'C' || cp, 3, NULL FROM c2t
                UNION ALL SELECT 'C' || cp, 'A' || aid, 4, is_mule FROM a2t""").df()
            paths = con.execute("""
                SELECT c2t.via AS hop1_aid, a1t.cp AS cp1, c2t.cp AS cp2, a2t.aid AS mule_aid
                FROM a2t JOIN c2t USING (cp) JOIN a1t ON a1t.aid = c2t.via
                WHERE a2t.is_mule = 1
                QUALIFY ROW_NUMBER() OVER (PARTITION BY a2t.aid ORDER BY a1t.cp) = 1
                LIMIT 20""").df()
        finally:
            con.close()
        return {"edges": edges, "hop1": int(hop1), "hop1_mules": int(hop1_m), "hop2": int(hop2),
                "hop2_mules": int(hop2_m), "paths": paths}

    def node_info(self, account_ids) -> pd.DataFrame:
        """Small facts for hover cards: money in / out and number of counterparties."""
        ids = [str(a) for a in account_ids]
        if not ids:
            return pd.DataFrame(columns=["account_id", "in_amt", "out_amt", "n_cp", "account_age_days"])
        f = self._q("SELECT * FROM read_parquet(?) LIMIT 0", [self.feat_path.as_posix()])
        cols = [c for c in ("in_amt", "out_amt", "n_cp", "account_age_days") if c in f.columns]
        sel = ", ".join(f'"{c}"' for c in cols)
        lst = ",".join("'" + i.replace("'", "") + "'" for i in ids)
        return self._q(f"SELECT account_id{', ' + sel if sel else ''} FROM read_parquet(?) "
                       f"WHERE account_id IN ({lst})", [self.feat_path.as_posix()])

    def ring(self, account_id: str, max_deg: int = 50, min_shared: int = 2, limit: int = 30) -> dict:
        """Accounts tied to this one through several small shared counterparties (a likely ring).

        Small counterparties (used by at most `max_deg` accounts) are the meaningful ones; sharing two or
        more of them with the same account is a strong tie.
        """
        out = {"members": pd.DataFrame(columns=["aid", "shared", "is_mule"]),
               "links": pd.DataFrame(columns=["aid", "cp"])}
        if not (self.has_network and self._by_cp.exists()):
            return out
        a = self.aid(account_id)
        con = duckdb.connect()
        try:
            con.execute(f"""CREATE TEMP TABLE mc AS
                SELECT m.cp FROM (SELECT cp FROM read_parquet('{self._by_aid.as_posix()}') WHERE aid = {a}) m
                JOIN read_parquet('{self._cp_stats.as_posix()}') s USING (cp) WHERE s.deg BETWEEN 2 AND {max_deg}""")
            ids = ",".join(str(r[0]) for r in con.execute("SELECT cp FROM mc").fetchall())
            if not ids:
                return out
            con.execute(f"""CREATE TEMP TABLE l AS SELECT cp, aid, is_mule FROM read_parquet('{self._by_cp.as_posix()}')
                            WHERE cp IN ({ids})""")
            members = con.execute(f"""
                SELECT aid, COUNT(DISTINCT cp) AS shared, MAX(is_mule) AS is_mule FROM l WHERE aid <> {a}
                GROUP BY aid HAVING COUNT(DISTINCT cp) >= {min_shared}
                ORDER BY shared DESC, is_mule DESC NULLS LAST, aid LIMIT {limit}""").df()
            keep = ",".join(str(x) for x in members.aid) or "-1"
            links = con.execute(f"SELECT DISTINCT aid, cp FROM l WHERE aid IN ({keep}) OR aid = {a}").df()
        finally:
            con.close()
        # only counterparties that tie at least two ring members together are worth drawing
        cnt = links.groupby("cp").aid.nunique()
        links = links[links.cp.isin(cnt[cnt >= 2].index)]
        return {"members": members, "links": links}


STATUS = {"Review further": "In review", "Escalate": "Escalated", "No action": "Cleared"}


def case_status(path: Path) -> pd.DataFrame:
    cols = ["account_id", "status", "decided_by", "decided_at"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    d = pd.read_csv(path)
    if d.empty:
        return pd.DataFrame(columns=cols)
    d = d.sort_values("time").groupby("account_id").tail(1)
    d["status"] = d["decision"].map(STATUS).fillna("In review")
    return d.rename(columns={"officer": "decided_by", "time": "decided_at"})[cols]
