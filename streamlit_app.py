"""Hosted demo entry point (Streamlit Community Cloud).

The free cloud plan throttles heavy CPU, so the invented bank is prebuilt and committed in hosted_demo/
(scores, signals and console tables; about 19 MB). On start this file copies it into data/, adds a few
sample holds dated relative to today, and runs the normal officer console. Nothing is trained on the server.
Everything here is invented data; nothing comes from the real RBIH dataset.

Rebuild the bundle after changing the demo or the model:
    python -m freezedesk.demo --no-launch && python streamlit_app.py --bundle
"""
import os
import runpy
import shutil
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


BUNDLE = Path("hosted_demo")
PROC_FILES = ["assoc_demo.parquet", "features_demo.parquet", "features_demo_pairs.parquet",
              "oof_predictions_demo.parquet", "scores_demo.parquet"]
REPORT_FILES = ["metrics_demo.json", "shap_importance_demo.csv"]


def make_bundle():
    """Copy a local demo build into hosted_demo/ (run on your own computer, then commit)."""
    shutil.rmtree(BUNDLE, ignore_errors=True)
    shutil.copytree(PROC / "dash_demo", BUNDLE / "processed" / "dash_demo", ignore=shutil.ignore_patterns(".*"))
    (BUNDLE / "reports").mkdir(parents=True)
    for f in PROC_FILES:
        shutil.copy2(PROC / f, BUNDLE / "processed" / f)
    for f in REPORT_FILES:
        shutil.copy2(Path("reports") / f, BUNDLE / "reports" / f)
    print(f"Bundle written to {BUNDLE}/")


@st.cache_resource(show_spinner=False)
def install():
    """Runs once per server start: copy the prebuilt bundle into place and seed sample holds."""
    if READY.exists():
        return True
    shutil.copytree(BUNDLE / "processed", PROC, dirs_exist_ok=True)
    shutil.copytree(BUNDLE / "reports", Path("reports"), dirs_exist_ok=True)
    for f in ("holds.csv", "audit_log.jsonl"):
        (PROC / f).unlink(missing_ok=True)
    seed_holds()
    READY.touch()
    return True


if __name__ == "__main__" and "--bundle" in sys.argv and not st.runtime.exists():
    make_bundle()
    sys.exit()

install()
sys.argv = [sys.argv[0], "--tag", "demo", "--raw", RAW.as_posix(), "--processed", PROC.as_posix(), "--org", ORG]
runpy.run_path(str(ROOT / "src" / "freezedesk" / "dashboard" / "app.py"), run_name="__main__")
