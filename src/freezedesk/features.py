"""Account-level behaviour features from raw transactions."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def load(root: Path, stem: str) -> pd.DataFrame:
    for ext in (".parquet", ".csv", ".csv.gz"):
        hits = list(root.rglob(f"*{stem}*{ext}"))
        if hits:
            reader = pd.read_parquet if ext == ".parquet" else pd.read_csv
            return pd.concat([reader(h) for h in hits], ignore_index=True)
    raise FileNotFoundError(f"No file matching '{stem}' under {root}")


def build(tx: pd.DataFrame) -> pd.DataFrame:
    m = C.TX
    tx = tx.rename(columns={v: k for k, v in m.items()})
    tx["time"] = pd.to_datetime(tx["time"])
    tx["is_credit"] = tx["direction"].astype(str).str.upper().isin(C.CREDIT_VALUES)
    tx["is_cash"] = tx["channel"].astype(str).str.upper().isin(C.CASH_CHANNELS)
    tx["is_round"] = (tx["amount"] % 1000 == 0)
    tx = tx.sort_values(["account", "time"])

    g = tx.groupby("account")
    cr, dr = tx[tx.is_credit], tx[~tx.is_credit]
    f = pd.DataFrame({
        "n_tx": g.size(),
        "n_counterparties": g["counterparty"].nunique(),
        "active_days": g["time"].agg(lambda s: (s.max() - s.min()).days + 1),
        "round_share": g["is_round"].mean(),
        "cash_share": g["is_cash"].mean(),
    })
    f["in_amt"] = cr.groupby("account")["amount"].sum()
    f["out_amt"] = dr.groupby("account")["amount"].sum()
    f["n_in_senders"] = cr.groupby("account")["counterparty"].nunique()
    f["cash_out_amt"] = dr[dr.is_cash].groupby("account")["amount"].sum()
    f = f.fillna(0)
    f["pass_through"] = f["out_amt"] / (f["in_amt"] + 1)   # mules forward ~all inflow
    f["cash_out_ratio"] = f["cash_out_amt"] / (f["in_amt"] + 1)
    f["tx_per_day"] = f["n_tx"] / f["active_days"]

    # speed: median hours between a credit and the next debit
    t = tx[["account", "time", "is_credit"]].copy()
    t["next_time"] = g["time"].shift(-1)
    t["next_is_debit"] = ~g["is_credit"].shift(-1, fill_value=True)
    hop = t[t.is_credit & t.next_is_debit]
    f["median_hold_hours"] = (
        (hop["next_time"] - hop["time"]).dt.total_seconds().div(3600)
        .groupby(hop["account"]).median()
    )
    f["median_hold_hours"] = f["median_hold_hours"].fillna(f["median_hold_hours"].max())
    f["first_tx"] = g["time"].min()
    return f.replace([np.inf, -np.inf], 0)
