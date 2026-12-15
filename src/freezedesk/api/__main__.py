"""Start the Scoring API.

    python -m freezedesk.api --tag v4                 # http://127.0.0.1:8000/docs
    set FREEZEDESK_API_KEY=some-secret                # optional: require X-API-Key on every call
"""
import argparse
from pathlib import Path

import uvicorn

from .app import create_app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bundle", type=Path, help="default: models/bundle_<tag>")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log", type=Path, default=Path("data/processed/api_log.jsonl"))
    a = ap.parse_args()
    bundle = a.bundle or Path("models") / f"bundle_{a.tag}"
    if not (bundle / "meta.json").exists():
        raise SystemExit(f"No bundle at {bundle}. Build it first:  python -m freezedesk.export data/raw --tag {a.tag}")
    a.log.parent.mkdir(parents=True, exist_ok=True)
    app = create_app(bundle, a.log)
    print(f"FreezeDesk Scoring API, run '{a.tag}'. Docs: http://{a.host}:{a.port}/docs")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
