"""Class-conditional (Mondrian) split conformal prediction.

Why bother: a probability of 0.55 and one of 0.99 both get the label
"malignant" at a 0.5 threshold. Conformal sets give a guarantee instead -
with alpha=0.05, the true class is inside the set for at least 95% of
future cases *of each class*, assuming exchangeability. Cases that get the
set {benign, malignant} are the ones the model can't call, and in a real
workflow they'd go straight to a pathologist.
"""
import numpy as np


class MondrianConformal:
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.q_ = None

    def fit(self, p_cal, y_cal):
        """p_cal: predicted P(malignant) on a calibration set the model never saw."""
        p_cal, y_cal = np.asarray(p_cal), np.asarray(y_cal)
        probs = np.column_stack([1 - p_cal, p_cal])
        self.q_ = {}
        for c in (0, 1):
            s = 1 - probs[y_cal == c, c]
            n = len(s)
            level = min(np.ceil((n + 1) * (1 - self.alpha)) / n, 1.0)
            self.q_[c] = float(np.quantile(s, level, method="higher"))
        return self

    def predict_sets(self, p):
        """Boolean array of shape (n, 2): column c is True if class c is in the set."""
        p = np.asarray(p)
        probs = np.column_stack([1 - p, p])
        return np.column_stack([1 - probs[:, c] <= self.q_[c] for c in (0, 1)])

    @staticmethod
    def describe(sets, y):
        y = np.asarray(y)
        size = sets.sum(axis=1)
        covered = sets[np.arange(len(y)), y]
        return {
            "coverage": float(covered.mean()),
            "coverage_benign": float(covered[y == 0].mean()),
            "coverage_malignant": float(covered[y == 1].mean()),
            "singleton_rate": float((size == 1).mean()),
            "ambiguous_rate": float((size == 2).mean()),
            "empty_rate": float((size == 0).mean()),
            # accuracy among the cases the model was willing to call
            "singleton_accuracy": float(covered[size == 1].mean()) if (size == 1).any() else float("nan"),
        }
