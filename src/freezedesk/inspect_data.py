"""Quick look at the downloaded RBIH NFPC files.

Usage:  python -m freezedesk.inspect_data data/raw
Prints every file, its size, columns and first rows, so we can map the
schema before writing features.
"""
import sys
from pathlib import Path

import pandas as pd


def preview(path: Path) -> None:
    print(f"\n=== {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
    if path.suffix == ".parquet":
        df = pd.read_parquet(path).head(5)
    elif path.suffix in {".csv", ".gz"}:
        df = pd.read_csv(path, nrows=5)
    else:
        print("  (skipped: not csv/parquet)")
        return
    print("  columns:", list(df.columns))
    print(df.to_string(max_cols=20))


def main(root: str = "data/raw") -> None:
    files = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.name != ".gitkeep")
    if not files:
        sys.exit(f"No files in {root}. Download the dataset first (see README).")
    for f in files:
        preview(f)


if __name__ == "__main__":
    main(*sys.argv[1:])
