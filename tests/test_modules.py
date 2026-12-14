"""Unit tests for the Hold Calculator, Clock Engine and Audit log.  Run: python -m pytest tests"""
import json
from datetime import date

import numpy as np
import pandas as pd

from freezedesk import audit, clock, holds


def ledger(rows, opening=0.0):
    t = pd.DataFrame(rows, columns=["amount", "credit", "tainted"])
    t["ts"] = pd.date_range("2025-01-01", periods=len(t), freq="D")
    return t


def test_hold_rules_textbook_case():
    # clean 1000 in, tainted 5000 in, spend 3000, clean 500 in, spend 1000
    t = ledger([(1000, True, False), (5000, True, True), (3000, False, False),
                (500, True, False), (1000, False, False)])
    r = holds.calculate(t, t["tainted"])
    assert r["balance"] == 2500
    assert r["tainted_credits"] == 5000
    # victim first: debits use clean first -> 3000: 1000 clean + 2000 tainted -> 3000 tainted; then 1000: 500 clean + 500 tainted
    assert r["victim_first"] == 2500
    # fifo: 3000 -> 1000 clean + 2000 tainted -> 3000 tainted left; 1000 -> tainted 2000 left
    assert r["fifo"] == 2000
    # lifo: 3000 from the 5000 tainted lot -> 2000; 1000: 500 clean lot then 500 tainted -> 1500
    assert r["lifo"] == 1500
    # never more than balance or tainted credits
    for m in holds.METHODS:
        assert 0 <= r[m] <= min(r["balance"], r["tainted_credits"]) + 1e-6
    assert r["whole_account_freeze"] == 2500


def test_prorata_and_overdraft():
    t = ledger([(1000, True, False), (1000, True, True), (500, False, False), (99999, False, False)])
    r = holds.calculate(t, t["tainted"])
    assert r["balance"] == 0 and r["prorata"] == 0
    t2 = ledger([(1000, True, False), (1000, True, True), (500, False, False)])
    assert abs(holds.calculate(t2, t2["tainted"])["prorata"] - 750) < 1e-6


def test_opening_balance_from_bank_column():
    t = ledger([(1000, True, True), (200, False, False)])
    t["bal"] = [5000.0, 4800.0]
    r = holds.calculate(t, t["tainted"])
    assert r["balance"] == 4800 and r["victim_first"] == 1000


def test_clock_deadlines():
    h = clock.new_hold(account_id="A", basis="Police notice", amount=40000, disputed_amount=30000,
                       placed_at="2026-01-01", grievance_at="2026-01-10")
    d = {x["rule"]: x for x in clock.deadlines(h, today=date(2026, 1, 28))}
    assert d["lien_within_disputed"]["status"] == "Breach"
    assert d["auto_release_90"]["due"] == date(2026, 4, 1) and d["auto_release_90"]["status"] == "Upcoming"
    assert d["grievance_escalation"]["status"] == "Overdue"           # due 25 Jan
    assert d["court_order_check"]["status"] == "Due soon"             # due 31 Jan
    assert d["customer_notice"]["status"] == "Overdue"
    h.update(customer_notified_at="2026-01-02", grievance_answered_at="2026-01-20", court_order=True,
             court_order_at="2026-01-15", amount=30000)
    d = {x["rule"]: x for x in clock.deadlines(h, today=date(2026, 1, 28))}
    assert d["lien_within_disputed"]["status"] == "OK"
    assert d["auto_release_90"]["status"] == "Not applicable"       # court order on file
    assert d["grievance_escalation"]["status"] == "Done"
    assert d["court_order_check"]["status"] == "Not applicable"
    big = clock.new_hold(account_id="B", basis="NCRP complaint", amount=80000, disputed_amount=80000,
                         placed_at="2026-01-01")
    d = {x["rule"]: x for x in clock.deadlines(big, today=date(2026, 6, 1))}
    assert d["auto_release_90"]["status"] == "Not applicable"       # Rs 50,000 or more


def test_clock_storage(tmp_path):
    p = tmp_path / "holds.csv"
    h = clock.new_hold(account_id="A", basis="NCRP complaint", amount=100, disputed_amount=100)
    clock.save_hold(p, h)
    h["released_at"] = "2026-02-01"
    clock.save_hold(p, h)
    t = clock.load_holds(p)
    assert len(t) == 1 and t.iloc[0].released_at == "2026-02-01"
    s = clock.summary(t, today=date(2026, 2, 2))
    assert len(s) == 1


def test_audit_chain(tmp_path):
    p = tmp_path / "audit.jsonl"
    for i in range(5):
        audit.append(p, "officer", "decision", f"ACCT_{i}", {"decision": "Escalate"})
    assert audit.verify(p)["ok"] and audit.verify(p)["entries"] == 5
    lines = p.read_text().splitlines()
    e = json.loads(lines[2]); e["details"]["decision"] = "No action"
    bad = lines[:2] + [json.dumps(e)] + lines[3:]
    p.write_text("\n".join(bad) + "\n")
    r = audit.verify(p)
    assert not r["ok"] and r["broken_at"] == 3
    p.write_text("\n".join(lines[:1] + lines[2:]) + "\n")              # delete entry 2
    assert not audit.verify(p)["ok"]
