"""'Guilt by association' signals, built without leaking labels.

Mules work in rings: the same fraudster pays many mules, and mules pay each
other. So an account is more suspicious if its counterparties also deal with
KNOWN mules, or if its branch has many known mules.

The catch: an account must never see its own label. So for training rows we
compute these signals out-of-fold (5 inner folds: each fold only uses labels
from the other four), and for test rows we use labels from the training rows
only.

Two-step signals (on by default) look one ring further out: accounts that share a
small counterparty with this one, and how mule-heavy THEIR counterparties are.
They follow the same rule: only labels from `known` are ever used.
"""
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ASSOC_COLS = ["assoc_n_cp_with_mule", "assoc_share_cp_with_mule", "assoc_neighbour_mule_rate",
              "assoc_max_cp_mule_rate", "assoc_branch_mule_rate"]
ASSOC2_COLS = ["assoc_n_mule_neighbours", "assoc_aa_mule", "assoc2_mean_rate", "assoc2_max_rate"]
SMALL_CP = 200   # counterparties used by more accounts than this (merchants, utilities) say little


class Association:
    def __init__(self, pairs_path: Path, memory: str = "2GB", two_step: bool = True):
        self.two_step = two_step
        self.con = duckdb.connect()
        self.con.execute(f"SET memory_limit='{memory}'")
        # keep only counterparties shared by 2+ accounts: the rest carry no association signal
        self.con.execute(f"""
            CREATE TABLE pairs AS
            WITH p AS (SELECT DISTINCT aid, cp FROM read_parquet('{Path(pairs_path).as_posix()}')),
                 deg AS (SELECT cp, COUNT(*) AS deg FROM p GROUP BY cp HAVING COUNT(*) >= 2)
            SELECT p.aid, p.cp, deg.deg FROM p JOIN deg USING (cp)""")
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
        if self.two_step:
            out = out.merge(self._two_step(), on="aid", how="left")
        self.con.unregister("known"); self.con.unregister("target")
        return out

    def _two_step(self) -> pd.DataFrame:
        """Uses the `known` and `target` views registered by compute()."""
        return self.con.execute(f"""
            WITH sp AS (SELECT * FROM pairs WHERE deg <= {SMALL_CP}),
            cps AS (SELECT cp, SUM(y) AS m, COUNT(*) AS n FROM sp JOIN known USING (aid) GROUP BY cp),
            -- 1) distinct known mules that share a small counterparty with the target
            mp AS (SELECT sp.aid, sp.cp FROM sp JOIN known k USING (aid) WHERE k.y = 1),
            mn AS (SELECT t.aid, COUNT(DISTINCT mp.aid) AS assoc_n_mule_neighbours
                   FROM target t JOIN sp a USING (aid) JOIN mp ON mp.cp = a.cp AND mp.aid <> a.aid
                   GROUP BY t.aid),
            -- 2) mules on shared counterparties, weighted so rarely shared ones count more (Adamic-Adar)
            aa AS (SELECT a.aid, SUM(COALESCE(c.m, 0) / LN(2 + a.deg)) AS assoc_aa_mule
                   FROM target t JOIN sp a USING (aid) LEFT JOIN cps c USING (cp) GROUP BY a.aid),
            -- 3) each account's own neighbour mule rate, averaged per counterparty (one ring further out)
            s1 AS (SELECT p.aid, SUM(COALESCE(c.m, 0)) / NULLIF(SUM(COALESCE(c.n, 0)), 0) AS r
                   FROM sp p LEFT JOIN cps c USING (cp) GROUP BY p.aid),
            c2 AS (SELECT p.cp, SUM(COALESCE(s1.r, 0)) AS sr, COUNT(*) AS k FROM sp p LEFT JOIN s1 USING (aid)
                   GROUP BY p.cp),
            two AS (SELECT a.aid,
                           AVG((c2.sr - COALESCE(me.r, 0)) / NULLIF(c2.k - 1, 0)) AS assoc2_mean_rate,
                           MAX((c2.sr - COALESCE(me.r, 0)) / NULLIF(c2.k - 1, 0)) AS assoc2_max_rate
                    FROM target t JOIN sp a USING (aid) JOIN c2 USING (cp) LEFT JOIN s1 me ON me.aid = a.aid
                    GROUP BY a.aid)
            SELECT t.aid, COALESCE(mn.assoc_n_mule_neighbours, 0) AS assoc_n_mule_neighbours,
                   aa.assoc_aa_mule, two.assoc2_mean_rate, two.assoc2_max_rate
            FROM target t LEFT JOIN mn USING (aid) LEFT JOIN aa USING (aid) LEFT JOIN two USING (aid)""").df()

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
    return df.drop(columns=[c for c in ASSOC_COLS + ASSOC2_COLS if c in df], errors="ignore").merge(
        feats, on="aid", how="left")
