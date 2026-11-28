"""Full experiment pipeline. Writes everything to results/ and reports/figures/.

    python scripts/run_experiments.py            # ~10 min on a 2-core laptop
    python scripts/run_experiments.py --quick    # 1 repeat, 200 bootstraps (smoke test)

Order matters: the test split is made first and is not looked at until
`final_evaluation`. Model choice, hyperparameters and the decision threshold
are all fixed from the training portion before that.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcd import plots
from bcd.conformal import MondrianConformal
from bcd.data import FEATURES, ROOT, feature_group, load_wdbc
from bcd.metrics import bootstrap_ci, delong_test, summary, threshold_for_sensitivity, threshold_metrics
from bcd.models import get_models

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RESULTS = ROOT / "results"
FIGS = ROOT / "reports" / "figures"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dump(obj, name):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def tuned(est, grid, cfg, seed):
    inner = StratifiedKFold(cfg["cv"]["inner_splits"], shuffle=True, random_state=seed)
    return GridSearchCV(clone(est), grid, cv=inner, scoring=cfg["cv"]["scoring"], n_jobs=-1)


# --------------------------------------------------------------------------

def nested_cv(X, y, models, cfg):
    """Outer repeated CV with inner grid search. Returns per-fold scores and
    out-of-fold probabilities (averaged over repeats)."""
    seed = cfg["seed"]
    outer = RepeatedStratifiedKFold(n_splits=cfg["cv"]["outer_splits"],
                                    n_repeats=cfg["cv"]["outer_repeats"], random_state=seed)
    folds = list(outer.split(X, y))
    rows, oof = [], {}
    for name, (est, grid) in models.items():
        t0 = time.time()
        p_sum, p_cnt = np.zeros(len(y)), np.zeros(len(y))
        for k, (tr, va) in enumerate(folds):
            gs = tuned(est, grid, cfg, seed + k).fit(X.iloc[tr], y.iloc[tr])
            p = gs.predict_proba(X.iloc[va])[:, 1]
            p_sum[va] += p
            p_cnt[va] += 1
            rows.append({"model": name, "fold": k,
                         "auc": roc_auc_score(y.iloc[va], p),
                         "brier": brier_score_loss(y.iloc[va], p)})
        oof[name] = p_sum / p_cnt
        log(f"  {name:14s} done in {time.time() - t0:5.1f}s")
    return pd.DataFrame(rows), oof


def feature_group_ablation(X, y, cfg):
    """Which of the three summaries carries the signal? L2 logistic, plain CV."""
    est, grid = get_models(cfg["seed"])["logreg_l2"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=cfg["cv"]["outer_repeats"],
                                 random_state=cfg["seed"])
    groups = {"mean": feature_group("mean"), "se": feature_group("se"),
              "worst": feature_group("worst"),
              "mean+worst": feature_group("mean") + feature_group("worst"),
              "all 30": FEATURES}
    out = []
    for gname, cols in groups.items():
        aucs = []
        for tr, va in cv.split(X, y):
            m = tuned(est, grid, cfg, 0).fit(X.iloc[tr][cols], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va][cols])[:, 1]))
        out.append({"features": gname, "n": len(cols),
                    "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs))})
    return out


def stability_selection(X, y, cfg):
    """Meinshausen & Buhlmann style: L1 logistic on many half-samples,
    count how often each feature gets a non-zero weight."""
    rng = np.random.default_rng(cfg["seed"])
    C = cfg["stability"]["C"]
    counts = np.zeros(X.shape[1])
    n = cfg["stability"]["n_subsamples"]
    for _ in range(n):
        idx = rng.choice(len(y), len(y) // 2, replace=False)
        m = Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(penalty="l1", C=C, solver="liblinear", random_state=0))])
        m.fit(X.iloc[idx], y.iloc[idx])
        counts += m.named_steps["clf"].coef_[0] != 0
    return pd.Series(counts / n, index=X.columns).sort_values(ascending=False)


def small_model():
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=5000))])


def conformal_study(model, X_tr, y_tr, X_te, y_te, cfg):
    """Repeat the fit/calibration split many times so the coverage numbers
    aren't an accident of one split. The test set stays fixed."""
    res = {a: [] for a in cfg["conformal"]["alphas"]}
    example = None
    for r in range(cfg["conformal"]["repeats"]):
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_tr, y_tr, test_size=cfg["conformal"]["cal_fraction"],
            stratify=y_tr, random_state=1000 + r)
        m = clone(model).fit(X_fit, y_fit)
        p_cal, p_te = m.predict_proba(X_cal)[:, 1], m.predict_proba(X_te)[:, 1]
        for a in res:
            cp = MondrianConformal(alpha=a).fit(p_cal, y_cal)
            sets = cp.predict_sets(p_te)
            res[a].append(cp.describe(sets, y_te))
            if r == 0 and a == 0.05:
                example = {"p_test": p_te, "sets": sets, "model": m, "calibrator": cp}
    summary_ = {}
    for a, lst in res.items():
        df = pd.DataFrame(lst)
        summary_[str(a)] = {c: {"mean": float(df[c].mean()), "sd": float(df[c].std())}
                            for c in df.columns}
    return summary_, example


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    global RESULTS, FIGS
    cfg = yaml.safe_load(open(args.config))
    if args.quick:
        # don't clobber the real results with the cheap settings
        RESULTS = ROOT / "results" / "_quick"
        FIGS = RESULTS / "figures"
        cfg["cv"]["outer_repeats"] = 1
        cfg["bootstrap"] = 200
        cfg["conformal"]["repeats"] = 5
        cfg["stability"]["n_subsamples"] = 40
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    X, y = load_wdbc()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg["test_size"],
                                              stratify=y, random_state=seed)
    X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
    y_tr, y_te = y_tr.reset_index(drop=True), y_te.reset_index(drop=True)
    log(f"train {len(y_tr)} ({y_tr.sum()} malignant) | test {len(y_te)} ({y_te.sum()} malignant)")

    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    dataset = {"n": len(y), "malignant": int(y.sum()), "benign": int((y == 0).sum()),
               "n_train": len(y_tr), "n_test": len(y_te),
               "pairs_abs_corr_gt_0.9": int((upper > 0.9).sum().sum())}
    dump(dataset, "dataset.json")
    plots.correlation_heatmap(X_tr, FIGS / "correlation.png")

    # 1. model comparison -------------------------------------------------
    models = get_models(seed)
    log("nested CV ...")
    cv_scores, oof = nested_cv(X_tr, y_tr, models, cfg)
    cv_scores.to_csv(RESULTS / "cv_fold_scores.csv", index=False)
    cv_table = (cv_scores.groupby("model")
                .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                     brier_mean=("brier", "mean"), brier_sd=("brier", "std"))
                .sort_values("brier_mean"))
    cv_table.to_csv(RESULTS / "cv_summary.csv")
    print(cv_table.round(4))
    best = cv_table.index[0] if cfg["selection_metric"] == "brier" \
        else cv_table["auc_mean"].idxmax()
    log(f"selected model: {best}")
    plots.cv_boxplot(cv_scores, FIGS / "cv_auc_boxplot.png")
    plots.reliability(y_tr, {k: oof[k] for k in [best, "logreg_l2", "random_forest", "svm_rbf"]
                             if k in oof}, FIGS / "calibration_oof.png")

    # 2. operating point from OOF predictions only -------------------------
    thr = threshold_for_sensitivity(y_tr, oof[best], cfg["target_sensitivity"])
    log(f"threshold for {cfg['target_sensitivity']:.0%} OOF sensitivity: {thr:.3f}")

    # 3. ablations on training data ---------------------------------------
    log("feature-group ablation ...")
    ablation = feature_group_ablation(X_tr, y_tr, cfg)
    dump(ablation, "ablation_feature_groups.json")

    log("stability selection ...")
    stab = stability_selection(X_tr, y_tr, cfg)
    stab.to_csv(RESULTS / "stability_selection.csv", header=["selection_freq"])
    plots.stability_bar(stab, FIGS / "stability_selection.png")

    sparse = []
    cv5 = RepeatedStratifiedKFold(n_splits=5, n_repeats=cfg["cv"]["outer_repeats"], random_state=seed)
    for k in cfg["stability"]["top_k"]:
        cols = list(stab.index[:k])
        aucs = [roc_auc_score(y_tr.iloc[va], small_model().fit(X_tr.iloc[tr][cols], y_tr.iloc[tr])
                              .predict_proba(X_tr.iloc[va][cols])[:, 1])
                for tr, va in cv5.split(X_tr, y_tr)]
        sparse.append({"k": k, "features": cols, "cv_auc_mean": float(np.mean(aucs)),
                       "cv_auc_sd": float(np.std(aucs))})

    log("learning curve ...")
    est, grid = models["logreg_l2"]
    sizes, _, va_scores = learning_curve(tuned(est, grid, cfg, seed), X_tr, y_tr,
                                         train_sizes=np.linspace(0.1, 1.0, 8),
                                         cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                         scoring="roc_auc", n_jobs=1)
    plots.learning_curve_plot(sizes, va_scores, FIGS / "learning_curve.png")

    # 4. final evaluation on the held-out test set ------------------------
    log("refitting on full training set, scoring test set ...")
    final_models, final_params, test_p = {}, {}, {}
    for name, (est, grid) in models.items():
        gs = tuned(est, grid, cfg, seed).fit(X_tr, y_tr)
        final_models[name] = gs.best_estimator_
        final_params[name] = gs.best_params_
        test_p[name] = gs.predict_proba(X_te)[:, 1]

    nb = cfg["bootstrap"]
    test_rows = []
    for name, p in test_p.items():
        auc = bootstrap_ci(y_te, p, roc_auc_score, n_boot=nb, seed=seed)
        bri = bootstrap_ci(y_te, p, brier_score_loss, n_boot=nb, seed=seed)
        d, pval = delong_test(y_te.values, p, test_p["logreg_l2"]) if name != "logreg_l2" else (0.0, 1.0)
        s = summary(y_te, p, 0.5)
        test_rows.append({"model": name, "auc": auc[0], "auc_lo": auc[1], "auc_hi": auc[2],
                          "brier": bri[0], "brier_lo": bri[1], "brier_hi": bri[2],
                          "acc@0.5": s["accuracy"], "sens@0.5": s["sensitivity"],
                          "spec@0.5": s["specificity"],
                          "delta_auc_vs_logreg": d, "delong_p": pval})
    test_table = pd.DataFrame(test_rows).set_index("model").loc[cv_table.index]
    test_table.to_csv(RESULTS / "test_summary.csv")
    print(test_table.round(4))

    p_best = test_p[best]
    op = {"threshold": thr, "chosen_on": "out-of-fold training predictions",
          "target_sensitivity": cfg["target_sensitivity"],
          "test": summary(y_te, p_best, thr),
          "test_at_0.5": summary(y_te, p_best, 0.5),
          "oof_train": summary(y_tr, oof[best], thr)}
    for metric in ("sensitivity", "specificity"):
        def fn(yy, pp, metric=metric):
            return threshold_metrics(yy, pp, thr)[metric]
        op["test"][f"{metric}_ci"] = bootstrap_ci(y_te, p_best, fn, n_boot=nb, seed=seed)[1:]
    dump(op, "operating_point.json")

    plots.roc_pr(y_te, {k: test_p[k] for k in cv_table.index[:4]}, FIGS / "roc_pr_test.png")
    plots.confusion(y_te, p_best, thr, FIGS / "confusion_test.png", title=f"{best} @ t={thr:.2f}")
    plots.decision_curve(y_te, {best: p_best, "logreg_l2": test_p["logreg_l2"]},
                         FIGS / "decision_curve.png")

    for s in sparse:
        cols = s["features"]
        p = small_model().fit(X_tr[cols], y_tr).predict_proba(X_te[cols])[:, 1]
        s["test_auc"], s["test_auc_lo"], s["test_auc_hi"] = bootstrap_ci(
            y_te, p, roc_auc_score, n_boot=nb, seed=seed)
    dump(sparse, "sparse_models.json")

    # 5. conformal --------------------------------------------------------
    log("conformal prediction ...")
    conf, ex = conformal_study(final_models[best], X_tr, y_tr, X_te, y_te, cfg)
    # Cross-conformal variant: calibrate on the out-of-fold predictions for all 455
    # training cases instead of a 25% holdout. Only approximately valid (the OOF
    # scores come from slightly different models than the final one) but it uses 4x
    # the calibration data, which matters when ~40 malignant cases set the quantile.
    conf_cv = {}
    for a in cfg["conformal"]["alphas"]:
        cp = MondrianConformal(alpha=a).fit(oof[best], y_tr)
        conf_cv[str(a)] = {"q": cp.q_, **cp.describe(cp.predict_sets(p_best), y_te)}
        if a == 0.05:
            cv_calibrator = cp
    dump({"split_conformal_50_repeats": conf, "cross_conformal_oof": conf_cv}, "conformal.json")
    plots.conformal_strip(ex["p_test"], ex["sets"], y_te.values, FIGS / "conformal_sets.png")

    # 6. explanations -----------------------------------------------------
    log("explanations ...")
    plots.logreg_coefficients(final_models["logreg_l2"], FEATURES, FIGS / "logreg_coefficients.png")
    try:
        plots.shap_summary(final_models["lightgbm"], X_te, FIGS / "shap_lightgbm.png")
    except Exception as e:  # shap versions break often; not worth failing the run
        log(f"shap skipped: {e}")

    # 7. error analysis ---------------------------------------------------
    pred = (p_best >= thr).astype(int)
    wrong = X_te.loc[pred != y_te.values].copy()
    wrong["true"] = y_te[pred != y_te.values]
    wrong["p_malignant"] = p_best[pred != y_te.values]
    wrong[["true", "p_malignant", "radius_worst", "concave points_worst", "texture_worst"]] \
        .to_csv(RESULTS / "test_errors.csv", index=False)

    # deployed sets use the cross-conformal calibrator (see note above)
    joblib.dump({"model": final_models[best], "name": best, "threshold": thr,
                 "features": FEATURES,
                 "conformal_model": final_models[best], "conformal_q": cv_calibrator.q_,
                 "conformal_alpha": 0.05}, RESULTS / "model.joblib")
    dump({"selected_model": best, "selection_metric": cfg["selection_metric"],
          "best_params": final_params}, "selection.json")
    log("done.")


if __name__ == "__main__":
    main()
