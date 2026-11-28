"""Candidate models and their (deliberately small) search grids.

Everything is wrapped in a Pipeline so scaling is fitted inside each CV fold.
Scaling on the full dataset before splitting is the most common leak I see in
WDBC notebooks and it inflates the numbers a little.
"""
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _scaled(clf):
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def get_models(seed=0):
    """name -> (estimator, param_grid)."""
    return {
        "logreg_l2": (
            _scaled(LogisticRegression(max_iter=5000)),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "logreg_l1": (
            _scaled(LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000, random_state=seed)),
            {"clf__C": [0.05, 0.1, 0.5, 1]},
        ),
        "svm_rbf": (
            _scaled(SVC(kernel="rbf", probability=True, random_state=seed)),
            {"clf__C": [0.5, 1, 5, 10], "clf__gamma": ["scale", 0.01]},
        ),
        "knn": (
            _scaled(KNeighborsClassifier()),
            {"clf__n_neighbors": [5, 11, 21], "clf__weights": ["uniform", "distance"]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
            {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 3]},
        ),
        "lightgbm": (
            LGBMClassifier(n_estimators=300, random_state=seed, verbose=-1, n_jobs=1),
            {"learning_rate": [0.03, 0.1], "num_leaves": [7, 15], "min_child_samples": [10]},
        ),
        "mlp": (
            _scaled(MLPClassifier(hidden_layer_sizes=(32,), max_iter=3000,
                                  early_stopping=False, random_state=seed)),
            {"clf__alpha": [1e-3, 1e-2, 1e-1]},
        ),
    }
