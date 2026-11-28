"""Score a CSV of FNA measurements.

    python scripts/predict.py cases.csv               # prints a table
    python scripts/predict.py cases.csv -o out.csv

The CSV needs the 30 WDBC feature columns (same names as data/raw/wdbc.xlsx).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcd.predict import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("-o", "--out")
    args = ap.parse_args()

    df = pd.read_csv(args.csv) if not args.csv.endswith("xlsx") else pd.read_excel(args.csv)
    res = Predictor().predict(df)
    if "id" in df.columns:
        res.insert(0, "id", df["id"])
    if args.out:
        res.to_csv(args.out, index=False)
    else:
        print(res.to_string())


if __name__ == "__main__":
    main()
