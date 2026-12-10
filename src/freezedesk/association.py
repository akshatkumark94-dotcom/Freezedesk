"""'Guilt by association' signals, built without leaking labels.

Mules work in rings: the same fraudster pays many mules, and mules pay each
other. So an account is more suspicious if its counterparties also deal with
KNOWN mules, or if its branch has many known mules.

The catch: an account must never see its own label. So for training rows we
compute these signals out-of-fold (5 inner folds: each fold only uses labels
from the other four), and for test rows we use labels from the training rows
only.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ASSOC_COLS = ["assoc_n_cp_with_mule", "assoc_share_cp_with_mule", "assoc_neighbour_mule_rate",
              "assoc_max_cp_mule_rate", "assoc_branch_mule_rate"]


class Association:
    def __init__(self, pairs_path: Path, memory: str = "2GB"):
        self.con = duckdb.connect()
        self.con.execute(f"SET memory_limit='{memory}'")
        # keep only counterparties shared by 2+ accounts: the rest carry no association signal
        self.con.execute(f"""
            CREATE TABLE pairs AS
            WITH p AS (SELECT * FROM read_parquet('{Path(pairs_path).as_posix()}')),
                 deg AS (SELECT cp FROM p GROUP BY cp HAVING COUNT(*) >= 2)
            SELECT p.* FROM p JOIN deg USING (cp)""")
        n = self.con.execute("SELECT COUNT(*) FROM pairs").fetchall()[0][0]
        print(f"  association: {n:,} account-counterparty links with shared counterparties")

    def compute(self, known: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
        """known: aid, y, branch (labels we may use). target: aid, branch (rows to describe)."""
        self.con.register("known", known[["aid", "y", "branch"]])
        self.con.register("target", target[["aid", "branch"]])
        prior = float(known["y"].mean())
        out = self.con.execute(f"""
            WITH cps AS (SELECT cp, SUM(y) AS m, COUNT(*) AS n
                         FROM pairs JOIN known USING (aid) GROUP BY cp),
            nb AS (SELECT p.aid,
                          SUM((COALESCE(c.m, 0) > 0)::INT) AS assoc_n_cp_with_mule,
                          AVG((COALESCE(c.m, 0) > 0)::INT) AS assoc_share_cp_with_mule,
                          SUM(COALESCE(c.m, 0)) / NULLIF(SUM(COALESCE(c.n, 0)), 0) AS assoc_neighbour_mule_rate,
                          MAX(COALESCE(c.m, 0) / (COALESCE(c.n, 0) + 2.0)) AS assoc_max_cp_mule_rate
                   FROM pairs p JOIN target t USING (aid) LEFT JOIN cps c USING (cp)
                   GROUP BY p.aid),
            br AS (SELECT branch, (SUM(y) + {prior} * 20) / (COUNT(*) + 20) AS rate
                   FROM known GROUP BY branch)
            SELECT t.aid, nb.* EXCLUDE (aid), COALESCE(br.rate, {prior}) AS assoc_branch_mule_rate
            FROM target t LEFT JOIN nb USING (aid) LEFT JOIN br USING (branch)
        """).df()
        self.con.unregister("known"); self.con.unregister("target")
        return out

    def train_test(self, tr: pd.DataFrame, te: pd.DataFrame, seed: int = 42):
        """Out-of-fold signals for training rows, plain signals for test rows."""
        parts = []
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for a, b in skf.split(tr, tr["y"]):
            parts.append(self.compute(tr.iloc[a], tr.iloc[b]))
        tr_f = pd.concat(parts, ignore_index=True)
        te_f = self.compute(tr, te)
        return tr_f, te_f


def attach(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in ASSOC_COLS if c in df], errors="ignore").merge(
        feats, on="aid", how="left")
