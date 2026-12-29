"""Hosted demo entry point (Streamlit Community Cloud).

On first start it invents a bank (python -m freezedesk.demo --no-launch), adds a few sample holds so every
page has something to show, then runs the normal officer console on that demo build.
Everything here is invented data; nothing comes from the real RBIH dataset.
"""
import os
import runpy
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

PROC = Path("data/processed")
RAW = Path("data/demo/raw")
READY = PROC / "dash_demo" / ".hosted_ready"
ORG = "DEMO: invented accounts"


def seed_holds():
    """A handful of holds and decisions, dated relative to today, so the deadline and audit pages are not empty."""
    import pandas as pd
    from freezedesk import audit, clock

    q = pd.read_parquet(PROC / "dash_demo" / "queue.parquet").sort_values("rank")
    accs = list(q.account_id[:5])
    today = date.today()
    plan = [  # account, days ago placed, amount, disputed, basis, court order, notified
        (accs[0], 85, 42500.0, 42500.0, "NCRP complaint", False, True),
        (accs[1], 40, 118400.0, 120000.0, "Police notice", False, True),
        (accs[2], 14, 27650.0, 30000.0, "NCRP complaint", False, False),
        (accs[3], 6, 64300.0, 64300.0, "NCRP complaint", True, True),
        (accs[4], 1, 15800.0, 15800.0, "Bank internal", False, False),
    ]
    for i, (a, ago, amt, disp, basis, court, notified) in enumerate(plan):
        placed = today - timedelta(days=ago)
        officer = ["R. Iyer", "S. Banerjee", "A. Kumar"][i % 3]
        audit.append(audit.log_path(PROC), officer, "decision", a,
                     {"decision": "Escalate", "note": "Rapid in-out after mobile change", "model_run": "demo"})
        h = clock.new_hold(account_id=a, amount=amt, disputed_amount=disp, basis=basis,
                           reference=f"NCRP-{placed.year}-{1000 + i * 37}", placed_at=placed.isoformat(),
                           court_order=court, officer=officer)
        if notified:
            h["customer_notified_at"] = (placed + timedelta(days=1)).isoformat()
        if court:
            h["court_order_at"] = (placed + timedelta(days=1)).isoformat()
        h["method"] = "victim_first"
        clock.save_hold(clock.holds_path(PROC), h)
        audit.append(audit.log_path(PROC), officer, "hold_placed", a,
                     {"hold_id": h["hold_id"], "amount": amt, "basis": basis})


@st.cache_resource(show_spinner=False)
def build():
    """Runs once per server start; visitors arriving meanwhile wait on the same build."""
    if READY.exists():
        return True
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, "-m", "freezedesk.demo", "--no-launch"], check=True, env=env, cwd=ROOT)
    seed_holds()
    READY.touch()
    return True


if not READY.exists():
    st.set_page_config(page_title="FreezeDesk demo", page_icon=":material/account_balance:", layout="centered")
    st.title("FreezeDesk")
    st.write("Setting up the demo bank for this server: inventing 5,000 accounts, building their signals, "
             "training the models and preparing the console. This happens once after the app wakes up and "
             "takes about two to three minutes.")
    st.caption("Every account here is invented. Scores on this demo say nothing about real-data performance; "
               "see the README for the results on the real RBIH dataset.")
    with st.spinner("Building the demo bank..."):
        build()
    st.rerun()

sys.argv = [sys.argv[0], "--tag", "demo", "--raw", RAW.as_posix(), "--processed", PROC.as_posix(), "--org", ORG]
runpy.run_path(str(ROOT / "src" / "freezedesk" / "dashboard" / "app.py"), run_name="__main__")
