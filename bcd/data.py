"""Loading and sanity-checking the WDBC data.

The spreadsheet in data/raw is the Wisconsin Diagnostic Breast Cancer set
(Street, Wolberg & Mangasarian, 1993). Each row is one fine-needle aspirate;
the 30 columns are 10 nuclear measurements taken from the digitised slide
image, each summarised three ways (mean, standard error, "worst" = mean of
the three largest nuclei).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "raw" / "wdbc.xlsx"

MEASUREMENTS = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry", "fractal_dimension",
]
SUMMARIES = ["mean", "se", "worst"]
FEATURES = [f"{m}_{s}" for s in SUMMARIES for m in MEASUREMENTS]
TARGET = "diagnosis"  # 1 = malignant, 0 = benign


def feature_group(summary):
    """Columns for one summary type, e.g. feature_group('worst')."""
    if summary not in SUMMARIES:
        raise ValueError(f"unknown summary {summary!r}, expected one of {SUMMARIES}")
    return [f"{m}_{summary}" for m in MEASUREMENTS]


def load_wdbc(path=DEFAULT_PATH):
    """Return (X, y) as a DataFrame and Series. Fails loudly if the file looks off."""
    path = Path(path)
    if path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    # Some copies of WDBC on the internet use 'M'/'B' strings instead of 1/0.
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].str.strip().map({"M": 1, "B": 0})

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("found missing values; WDBC should be complete")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"unexpected labels: {df[TARGET].unique()}")
    if "id" in df.columns and df["id"].duplicated().any():
        raise ValueError("duplicate patient ids - would leak across splits")

    X = df[FEATURES].astype(float).reset_index(drop=True)
    y = df[TARGET].astype(int).reset_index(drop=True)
    return X, y
