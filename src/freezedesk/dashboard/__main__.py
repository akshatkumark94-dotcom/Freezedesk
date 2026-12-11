"""Launch the FreezeDesk dashboard.

Usage:  python -m freezedesk.dashboard --tag v4 [--raw data/raw] [--processed data/processed]
Run `python -m freezedesk.dashboard.prepare --tag v4` once first.
"""
import sys
from pathlib import Path

from streamlit.web import cli as stcli

THEME = ["--theme.base", "light", "--theme.primaryColor", "#2563eb", "--theme.backgroundColor", "#f8fafc",
         "--theme.secondaryBackgroundColor", "#eef2f7", "--theme.textColor", "#0f172a"]


def main():
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "false",
                "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", *THEME, "--", *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
