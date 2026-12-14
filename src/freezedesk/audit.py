"""Audit log: who did what, when and why, in a form nobody can quietly edit.

Every officer action (decision, hold placed, hold released, deadline marked done...)
is one line of data/processed/audit_log.jsonl. Each line carries the SHA-256 hash of
the line before it, so the lines form a chain: changing, deleting or reordering any
past line breaks every hash after it, and `verify` points to the first broken line.

This makes tampering visible, not impossible: someone with file access could rewrite
the whole chain. Banks close that gap by also sending the latest hash somewhere the
officers cannot write (a WORM store, a daily email to compliance). `head` prints it.

Usage:
    python -m freezedesk.audit verify
    python -m freezedesk.audit head
    python -m freezedesk.audit show --account ACCT_000123
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

GENESIS = "0" * 64


def log_path(processed: Path = Path("data/processed")) -> Path:
    return Path(processed) / "audit_log.jsonl"


def _hash(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _last(path: Path):
    if not path.exists():
        return None
    last = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    return json.loads(last) if last else None


def append(path: Path, officer: str, action: str, account_id=None, details: dict | None = None) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last = _last(path)
    e = {"seq": (last["seq"] + 1) if last else 1,
         "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "officer": officer, "action": action, "account_id": account_id,
         "details": details or {}, "prev_hash": last["hash"] if last else GENESIS}
    e["hash"] = _hash(e)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
    return e


def read(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["seq", "time", "officer", "action", "account_id", "details", "prev_hash", "hash"])
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(x) for x in f if x.strip()])


def verify(path: Path) -> dict:
    """{'ok': bool, 'entries': n, 'broken_at': seq or None, 'reason': str}"""
    path = Path(path)
    if not path.exists():
        return {"ok": True, "entries": 0, "broken_at": None, "reason": "no log yet"}
    prev, n = GENESIS, 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            n += 1
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                return {"ok": False, "entries": n, "broken_at": i, "reason": f"line {i} is not valid JSON"}
            if e.get("seq") != n:
                return {"ok": False, "entries": n, "broken_at": e.get("seq", i),
                        "reason": f"line {i}: expected entry {n}, found {e.get('seq')} (deleted or reordered)"}
            if e.get("prev_hash") != prev:
                return {"ok": False, "entries": n, "broken_at": e["seq"],
                        "reason": f"entry {e['seq']}: link to the previous entry is broken"}
            if _hash(e) != e.get("hash"):
                return {"ok": False, "entries": n, "broken_at": e["seq"],
                        "reason": f"entry {e['seq']}: contents were changed after it was written"}
            prev = e["hash"]
    return {"ok": True, "entries": n, "broken_at": None, "reason": "chain intact", "head": prev}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["verify", "head", "show"])
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--account")
    a = ap.parse_args()
    p = log_path(a.processed)
    if a.command == "verify":
        r = verify(p)
        print(("OK: " if r["ok"] else "TAMPERED: ") + f"{r['entries']} entries, {r['reason']}")
        raise SystemExit(0 if r["ok"] else 1)
    if a.command == "head":
        r = verify(p)
        print(r.get("head", GENESIS) if r["ok"] else f"chain broken: {r['reason']}")
        return
    t = read(p)
    if a.account:
        t = t[t["account_id"] == a.account]
    print(t.drop(columns=["prev_hash", "hash"]).to_string(index=False) if len(t) else "No entries.")


if __name__ == "__main__":
    main()
