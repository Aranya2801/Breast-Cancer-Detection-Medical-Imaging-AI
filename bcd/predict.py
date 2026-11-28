"""Load the saved bundle and score new cases."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .conformal import MondrianConformal
from .data import ROOT

DEFAULT_BUNDLE = ROOT / "results" / "model.joblib"


class Predictor:
    def __init__(self, bundle_path=DEFAULT_BUNDLE):
        bundle_path = Path(bundle_path)
        if not bundle_path.exists():
            raise FileNotFoundError(f"{bundle_path} not found - run scripts/run_experiments.py first")
        b = joblib.load(bundle_path)
        self.model, self.threshold, self.features = b["model"], b["threshold"], b["features"]
        self.name = b["name"]
        self._cmodel = b["conformal_model"]
        self._cp = MondrianConformal(alpha=b["conformal_alpha"])
        self._cp.q_ = b["conformal_q"]

    def predict(self, df):
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        X = df[self.features].astype(float)
        p = self.model.predict_proba(X)[:, 1]
        sets = self._cp.predict_sets(self._cmodel.predict_proba(X)[:, 1])
        # anything other than a single label (both, or neither = atypical case) gets referred
        label = np.where(sets.sum(1) != 1, "refer to pathologist",
                         np.where(p >= self.threshold, "malignant", "benign"))
        set_str = [{(True, True): "{B,M}", (False, True): "{M}",
                    (True, False): "{B}", (False, False): "{}"}[tuple(s)] for s in sets]
        return pd.DataFrame({"p_malignant": p.round(4),
                             "above_threshold": p >= self.threshold,
                             "conformal_set": set_str,
                             "suggestion": label}, index=df.index)
