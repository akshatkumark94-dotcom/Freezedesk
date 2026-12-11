"""Launch the FreezeDesk dashboard.

Usage:  python -m freezedesk.dashboard --tag v4_strict [--raw data/raw] [--processed data/processed]
"""
import sys
from pathlib import Path

from streamlit.web import cli as stcli


def main():
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "false",
                "--browser.gatherUsageStats", "false", "--", *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
