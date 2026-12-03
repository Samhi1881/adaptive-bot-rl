"""Inspect a raw CSV: columns, dtypes, null rates, label values, column resolution.

    python -m data_pipeline.inspect_schema data/raw/iot_sfc_v8/<file>.csv [--rows 200000]

Writes data/metadata/schema_<file>.json. All statistics come from the first
`--rows` rows (a sample), and are labelled as such.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .columns import CANDIDATES, resolve_columns
from .constants import METADATA_DIR

NA = ["-", "(empty)", ""]


def inspect(csv: Path, rows: int = 200_000) -> dict:
    df = pd.read_csv(csv, nrows=rows, low_memory=False, na_values=NA)
    res = resolve_columns(df.columns)
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({"name": c, "dtype": str(s.dtype), "null_frac_in_sample": round(float(s.isna().mean()), 4),
                     "n_unique_in_sample": int(s.nunique(dropna=True))})
    report = {"file": csv.name, "sample_rows": int(len(df)), "n_columns": int(df.shape[1]),
              "columns": cols, "resolution": res}
    lab = res["label"]["column"]
    if lab:
        report["label_values_in_sample"] = df[lab].astype(str).value_counts().head(20).to_dict()
    at = res["attack_type"]["column"]
    if at:
        report["attack_types_in_sample"] = df[at].astype(str).value_counts().head(40).to_dict()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--rows", type=int, default=200_000)
    a = ap.parse_args(argv)
    if not a.csv.exists():
        print(f"ERROR: {a.csv} not found")
        return 1
    rep = inspect(a.csv, a.rows)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    out = METADATA_DIR / f"schema_{a.csv.stem}.json"
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(f"{rep['n_columns']} columns, sampled {rep['sample_rows']} rows -> {out}")
    print("\nLogical field resolution:")
    for k in CANDIDATES:
        r = rep["resolution"][k]
        print(f"  {k:12s} {r['status']:9s} {r['column'] or r['options']}")
    for key in ("label_values_in_sample", "attack_types_in_sample"):
        if key in rep:
            print(f"\n{key}: {rep[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
