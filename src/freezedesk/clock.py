"""Clock Engine: every deadline on every hold, computed, never tracked by hand.

A hold (lien or freeze) starts several clocks: release a small hold within 90 days if no
court order arrives, answer a customer grievance within 15 days, tell the customer,
get a magistrate's order for a police request, review open holds. Each rule lives in
rules/india_holds_2026.json with its source, and says whether it is law / SOP or only
a FreezeDesk default ("bank_policy") that a bank should set for itself.

Holds are kept in data/processed/holds.csv (one row per hold, current state). Every
change is also written to the audit log by the dashboard.

Usage:
    python -m freezedesk.clock                 # all open holds and their deadlines today
    python -m freezedesk.clock --date 2026-03-01
"""
import argparse
import json
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

RULES = Path(__file__).with_name("rules") / "india_holds_2026.json"
HOLD_COLS = ["hold_id", "account_id", "basis", "reference", "method", "amount", "disputed_amount", "placed_at",
             "officer", "court_order", "court_order_at", "customer_notified_at", "grievance_at",
             "grievance_answered_at", "last_review_at", "released_at", "release_reason"]
BASES = ["NCRP complaint", "Police notice", "Court order", "Bank internal"]
DATE_COLS = ["placed_at", "court_order_at", "customer_notified_at", "grievance_at", "grievance_answered_at",
             "last_review_at", "released_at"]
ORDER = {"Overdue": 0, "Due soon": 1, "Breach": 0, "Upcoming": 2, "Done": 3, "OK": 3, "Not applicable": 4}


def load_rules(path: Path = RULES) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _d(v):
    if v is None or (not isinstance(v, (date, datetime)) and pd.isna(v)) or v == "":
        return None
    return pd.Timestamp(v).date()


def _applies(expr: str, h: dict) -> bool:
    if expr == "always":
        return True
    env = {k: h.get(k) for k in HOLD_COLS}
    for k in DATE_COLS:
        env[k] = _d(env[k])
    env["court_order"] = bool(env.get("court_order")) and str(env.get("court_order")).lower() not in ("false", "0", "nan")
    env["disputed_amount"] = float(env.get("disputed_amount") or 0)
    # the rules file ships with the project; expressions see only the hold's own fields
    return bool(eval(expr, {"__builtins__": {}}, env))


def deadlines(hold: dict, rules: dict | None = None, today: date | None = None) -> list[dict]:
    """One row per rule: due date and status (Overdue / Due soon / Upcoming / Done / OK / Breach)."""
    rules = rules or load_rules()
    today = today or date.today()
    soon = rules.get("due_soon_days", 3)
    out = []
    for r in rules["rules"]:
        row = {"rule": r["id"], "title": r["title"], "source_type": r["source_type"], "source": r["source"],
               "due": None, "status": "Not applicable", "days_left": None}
        if not _applies(r["applies"], hold):
            out.append(row)
            continue
        if r["kind"] == "check":
            amt, disp = float(hold.get("amount") or 0), float(hold.get("disputed_amount") or 0)
            row["status"] = "Breach" if disp > 0 and amt > disp + 0.5 else "OK"
            out.append(row)
            continue
        start = _d(hold.get(r["start"]))
        if start is None:
            out.append(row)
            continue
        if r["kind"] == "recurring":
            last = _d(hold.get(r["done_when"])) or start
            due = last + timedelta(days=r["days"])
            done = False
        else:
            due = start + timedelta(days=r["days"])
            done = _d(hold.get(r["done_when"])) is not None
        released = _d(hold.get("released_at"))
        left = (due - today).days
        if done:
            status = "Done"
        elif released is not None and r["id"] != "auto_release_90":
            status = "Not applicable"           # hold already lifted: remaining clocks stop
        elif left < 0:
            status = "Overdue"
        elif left <= soon:
            status = "Due soon"
        else:
            status = "Upcoming"
        row.update(due=due, status=status, days_left=left)
        out.append(row)
    return out


def summary(holds: pd.DataFrame, rules=None, today=None) -> pd.DataFrame:
    """Per hold: the most urgent open deadline."""
    rows = []
    for h in holds.to_dict("records"):
        ds = [d for d in deadlines(h, rules, today) if d["status"] not in ("Not applicable",)]
        ds.sort(key=lambda d: (ORDER[d["status"]], d["days_left"] if d["days_left"] is not None else 10 ** 6))
        top = ds[0] if ds else {"title": "-", "status": "OK", "due": None, "days_left": None}
        rows.append({"hold_id": h["hold_id"], "next_action": top["title"], "status": top["status"],
                     "due": top["due"], "days_left": top["days_left"],
                     "n_overdue": sum(d["status"] in ("Overdue", "Breach") for d in ds)})
    return pd.DataFrame(rows, columns=["hold_id", "next_action", "status", "due", "days_left", "n_overdue"])


# ------------------------------------------------------------------ storage

def holds_path(processed: Path = Path("data/processed")) -> Path:
    return Path(processed) / "holds.csv"


def load_holds(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=HOLD_COLS)
    h = pd.read_csv(path, dtype={"hold_id": str, "account_id": str, "reference": str})
    for c in HOLD_COLS:
        if c not in h:
            h[c] = None
    return h[HOLD_COLS]


def new_hold(**kw) -> dict:
    h = {c: None for c in HOLD_COLS}
    h.update(kw)
    h["hold_id"] = h.get("hold_id") or "H-" + uuid.uuid4().hex[:8].upper()
    h["placed_at"] = h.get("placed_at") or date.today().isoformat()
    h["court_order"] = bool(h.get("court_order"))
    return h


def save_hold(path: Path, hold: dict):
    """Insert or update one hold (by hold_id)."""
    h = load_holds(path)
    h = h[h["hold_id"] != hold["hold_id"]]
    h = pd.concat([h, pd.DataFrame([{c: hold.get(c) for c in HOLD_COLS}])], ignore_index=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--date", help="pretend today is this date (YYYY-MM-DD)")
    a = ap.parse_args()
    today = _d(a.date) or date.today()
    h = load_holds(holds_path(a.processed))
    if h.empty:
        print("No holds recorded yet. Place one from the dashboard (Account investigation -> Hold).")
        return
    s = summary(h, today=today).merge(h[["hold_id", "account_id", "amount", "basis"]], on="hold_id")
    s = s.sort_values(["n_overdue", "days_left"], ascending=[False, True])
    print(f"Holds on {today}: {len(s)}  |  overdue: {(s.status.isin(['Overdue', 'Breach'])).sum()}  "
          f"|  due soon: {(s.status == 'Due soon').sum()}\n")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
