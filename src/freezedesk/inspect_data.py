"""Short summary of the downloaded RBIH NFPC files.

Usage:  python -m freezedesk.inspect_data data/raw
Groups files by folder (transactions come split into many part_XXXX.parquet
files), shows one sample per group, and lists value codes for key columns.
"""
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

CODE_COLS = ("channel", "txn_type", "label", "is_mule", "target", "status")


def read(path: Path, n=None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        return df if n is None else df.head(n)
    return pd.read_csv(path, nrows=n)


def main(root: str = "data/raw") -> None:
    files = [p for p in Path(root).rglob("*")
             if p.is_file() and p.suffix in {".parquet", ".csv"}]
    if not files:
        sys.exit(f"No csv/parquet files in {root}. Download the dataset first.")
    groups = defaultdict(list)
    for f in files:
        key = f.parent if f.name.startswith("part_") else f
        groups[key].append(f)

    for key, fs in sorted(groups.items()):
        fs.sort()
        size = sum(f.stat().st_size for f in fs) / 1e6
        print(f"\n=== {key.relative_to(root)}  ({len(fs)} file(s), {size:.0f} MB)")
        df = read(fs[0])
        print("  rows in first file:", len(df))
        print("  columns:", list(df.columns))
        for c in df.columns:
            if c.lower() in CODE_COLS or (df[c].dtype == object and df[c].nunique() <= 15):
                print(f"  {c} values:", df[c].value_counts().head(15).to_dict())
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(df.head(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
