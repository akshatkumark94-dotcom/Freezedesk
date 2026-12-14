"""Hold Calculator: hold only the money that can be traced to the fraud.

Today a flagged account is usually frozen whole, so salary, savings and every
other innocent rupee is locked with it. The MHA SOP on cyber financial fraud
(January 2026) says a lien should be limited to the disputed amount. This module
works out that amount from the account's own ledger.

The question it answers: after the disputed (tainted) credits came in, the account
kept spending. Which rupees left - the tainted ones or the clean ones? Four standard
answers, each a rule a bank can state up front:

  victim_first  Debits use clean money first; tainted money only once clean money is
                gone. Equals the "lowest intermediate balance" rule used by courts
                in fund tracing. Holds the most for the victim.
  fifo          First in, first out: debits use the oldest money first.
  lifo          Last in, first out: debits use the newest money first.
  prorata       Every debit is split between tainted and clean money in proportion
                to how much of each is in the account at that moment.

All four never hold more than the balance, nor more than the tainted credits.

Benchmark (python -m freezedesk.holds --tag v4): on every account the model flags,
compare a whole-account freeze with a lien under each rule, and report how much
innocent money stays usable.
"""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ["victim_first", "fifo", "lifo", "prorata"]
METHOD_LABEL = {"victim_first": "Victim first (lowest intermediate balance)",
                "fifo": "First in, first out", "lifo": "Last in, first out", "prorata": "Pro-rata"}


def tainted_path(amount, credit, tainted, method="victim_first", opening=0.0):
    """Walk the ledger in time order.

    amount  : positive amounts
    credit  : True for money in, False for money out
    tainted : True for credits that are disputed (ignored on debits)
    opening : clean balance before the first row

    Returns (tainted_held, balance) arrays: the tainted amount still in the account and
    the total balance after each row. The balance is floored at 0 (overdrafts are not
    traced): a debit larger than the balance only empties the account.
    """
    amount = np.asarray(amount, dtype="float64")
    credit = np.asarray(credit, dtype=bool)
    tainted = np.asarray(tainted, dtype=bool) & credit
    n = len(amount)
    t_out, b_out = np.zeros(n), np.zeros(n)
    clean, dirty = max(float(opening), 0.0), 0.0
    lots = deque([[clean, False]]) if clean > 0 else deque()     # FIFO / LIFO lots: [amount, is_tainted]
    for i in range(n):
        a = amount[i]
        if credit[i]:
            if tainted[i]:
                dirty += a
            else:
                clean += a
            if method in ("fifo", "lifo"):
                lots.append([a, bool(tainted[i])])
        else:
            a = min(a, clean + dirty)
            if method == "victim_first":
                use_clean = min(a, clean)
                clean -= use_clean
                dirty -= a - use_clean
            elif method == "prorata":
                tot = clean + dirty
                if tot > 0:
                    share = dirty / tot
                    dirty -= a * share
                    clean -= a * (1 - share)
            elif method in ("fifo", "lifo"):
                left = a
                while left > 1e-9 and lots:
                    lot = lots[0] if method == "fifo" else lots[-1]
                    take = min(left, lot[0])
                    lot[0] -= take
                    left -= take
                    if lot[1]:
                        dirty -= take
                    else:
                        clean -= take
                    if lot[0] <= 1e-9:
                        lots.popleft() if method == "fifo" else lots.pop()
            else:
                raise ValueError(f"unknown method {method}")
        clean, dirty = max(clean, 0.0), max(dirty, 0.0)
        t_out[i], b_out[i] = dirty, clean + dirty
    return t_out, b_out


def opening_balance(ledger: pd.DataFrame) -> float:
    """Clean balance before the first row, from the bank's balance-after column when present."""
    if "bal" in ledger and ledger["bal"].notna().any():
        first = ledger.iloc[0]
        if pd.notna(first["bal"]):
            signed = first["amount"] if first["credit"] else -first["amount"]
            return max(float(first["bal"]) - float(signed), 0.0)
    return 0.0


def calculate(ledger: pd.DataFrame, tainted_mask, methods=METHODS) -> dict:
    """Hold amount under each rule for one account.

    ledger: rows with ts, amount, credit (and optionally bal), any order.
    tainted_mask: boolean Series/array aligned with ledger rows.
    """
    order = np.argsort(pd.to_datetime(ledger["ts"]).to_numpy(), kind="stable")
    led = ledger.iloc[order].reset_index(drop=True)
    mask = np.asarray(tainted_mask, dtype=bool)[order]
    op = opening_balance(led)
    out = {"tainted_credits": float(led.loc[mask & led["credit"].to_numpy(), "amount"].sum()),
           "n_tainted_credits": int((mask & led["credit"].to_numpy()).sum())}
    for m in methods:
        t, b = tainted_path(led["amount"], led["credit"], mask, m, op)
        out[m] = float(t[-1]) if len(t) else 0.0
        out["balance"] = float(b[-1]) if len(b) else op
    out["whole_account_freeze"] = out["balance"]
    return out


def path_frame(ledger: pd.DataFrame, tainted_mask, method="victim_first") -> pd.DataFrame:
    """Time series of balance and tainted money still held, for a chart."""
    order = np.argsort(pd.to_datetime(ledger["ts"]).to_numpy(), kind="stable")
    led = ledger.iloc[order].reset_index(drop=True)
    mask = np.asarray(tainted_mask, dtype=bool)[order]
    t, b = tainted_path(led["amount"], led["credit"], mask, method, opening_balance(led))
    return pd.DataFrame({"ts": pd.to_datetime(led["ts"]), "balance": b, "tainted": t})


def suggest_tainted(ledger: pd.DataFrame, cp_stats: pd.DataFrame | None, min_mules=1) -> np.ndarray:
    """Suggest disputed credits: money in from counterparties that also deal with known mules.

    This is only a starting point for the officer. In real use the disputed credits come
    from the victim's complaint (NCRP acknowledgement number, amount, time).
    """
    if cp_stats is None or "cp" not in ledger:
        return np.zeros(len(ledger), dtype=bool)
    m = ledger["cp"].map(cp_stats.set_index("cp")["mules"]).fillna(0)
    own = ledger.get("own_is_mule", 0)
    return (ledger["credit"].to_numpy() & ((m - own).to_numpy() >= min_mules))


# ------------------------------------------------------------------ benchmark

def benchmark(tag, processed=Path("data/processed"), limit=None, top=None):
    dash = processed / f"dash_{tag}"
    led = pd.read_parquet(dash / "ledger.parquet")
    cps = pd.read_parquet(dash / "cp_stats.parquet")
    q = pd.read_parquet(dash / "queue.parquet", columns=["account_id", "score", "band", "is_mule"])
    q["aid"] = q["account_id"].str.extract(r"(\d+)$")[0].astype("int64")
    flagged = q.nlargest(top, "score") if top else q[q["band"] == "High"]
    flagged = flagged[flagged["aid"].isin(led["aid"].unique())]
    if limit:
        flagged = flagged.head(limit)
    lab = dict(zip(q["aid"], q["is_mule"]))
    rows = []
    for aid, g in led[led["aid"].isin(flagged["aid"])].groupby("aid", sort=False):
        g = g.assign(own_is_mule=1 if lab.get(aid) == 1 else 0)
        mask = suggest_tainted(g, cps)
        if not mask.any():
            continue
        r = calculate(g, mask)
        r["aid"] = aid
        rows.append(r)
    t = pd.DataFrame(rows)
    if t.empty:
        raise SystemExit("No flagged account has a credit from a mule-linked counterparty.")
    frozen = t["whole_account_freeze"].sum()
    res = {"tag": tag, "accounts": int(len(t)), "flagged_accounts": int(len(flagged)),
           "tainted_rule": "credits from counterparties that also deal with another known mule",
           "whole_account_freeze_rs": float(frozen), "methods": {}}
    for m in METHODS:
        held = t[m].sum()
        res["methods"][m] = {"held_rs": float(held), "innocent_released_rs": float(frozen - held),
                             "innocent_released_share": float((frozen - held) / frozen) if frozen else 0.0,
                             "accounts_fully_released": int((t[m] < 1).sum())}
    return res, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--top", type=int, help="use the N highest-scored accounts instead of the High band")
    a = ap.parse_args()
    res, t = benchmark(a.tag, a.processed, a.limit, a.top)
    print(f"Hold Calculator benchmark, run '{a.tag}': {res['accounts']:,} flagged accounts with disputed credits "
          f"(of {res['flagged_accounts']:,} flagged)")
    print(f"  Disputed credits = {res['tainted_rule']}\n")
    print(f"  Whole-account freeze (status quo): Rs {res['whole_account_freeze_rs']:,.0f} locked")
    for m, r in res["methods"].items():
        print(f"  {METHOD_LABEL[m]:<44} holds Rs {r['held_rs']:>14,.0f}   innocent money released "
              f"Rs {r['innocent_released_rs']:>14,.0f} ({r['innocent_released_share']:.1%})")
    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / f"holds_{a.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
