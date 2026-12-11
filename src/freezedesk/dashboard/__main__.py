"""Launch the FreezeDesk dashboard.

Usage:  python -m freezedesk.dashboard --tag v4 [--org "Bank name"] [--raw data/raw] [--processed data/processed]
Run `python -m freezedesk.dashboard.prepare --tag v4` once first.
"""
import sys
from pathlib import Path

from streamlit.web import cli as stcli

THEME = ["--theme.base", "light", "--theme.primaryColor", "#1F3A5F", "--theme.backgroundColor", "#F4F6F9",
         "--theme.secondaryBackgroundColor", "#E9EDF2", "--theme.textColor", "#1B2430", "--theme.baseRadius", "small"]


def main():
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "false",
                "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", *THEME, "--", *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
