"""All the figures in reports/figures. Kept plain on purpose."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from .metrics import net_benefit

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def correlation_heatmap(X, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    c = X.corr().values
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(X.columns)), X.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(X.columns)), X.columns, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title("Pearson correlation (training split)")
    _save(fig, path)


def cv_boxplot(df, path):
    order = df.groupby("model")["auc"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.boxplot([df.loc[df.model == m, "auc"] for m in order], vert=False,
               tick_labels=order, widths=0.5)
    ax.set_xlabel("ROC-AUC on outer folds (5x5 nested CV)")
    _save(fig, path)


def reliability(y, probs, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for name, p in probs.items():
        fy, fx = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(fx, fy, "o-", ms=3, label=name)
    ax.set_xlabel("predicted P(malignant)")
    ax.set_ylabel("observed fraction malignant")
    ax.set_title("Calibration, out-of-fold (train)")
    ax.legend(fontsize=7)
    _save(fig, path)


def roc_pr(y, probs, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, label=f"{name} ({auc(fpr, tpr):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, label=name)
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (test)")
    a2.set(xlabel="recall", ylabel="precision", title="Precision-recall (test)")
    a1.legend(fontsize=7)
    a2.legend(fontsize=7)
    _save(fig, path)


def confusion(y, p, thr, path, title=""):
    cm = confusion_matrix(y, (p >= thr).astype(int))
    fig, ax = plt.subplots(figsize=(3.2, 3))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["benign", "malignant"])
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set(xlabel="predicted", ylabel="true", title=title)
    _save(fig, path)


def decision_curve(y, probs, path):
    t = np.linspace(0.01, 0.8, 80)
    prev = np.mean(y)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name, p in probs.items():
        ax.plot(t, net_benefit(y, p, t), label=name)
    ax.plot(t, prev - (1 - prev) * t / (1 - t), "k:", label="biopsy all")
    ax.axhline(0, color="grey", lw=0.8, label="biopsy none")
    ax.set_ylim(-0.05, prev + 0.05)
    ax.set(xlabel="threshold probability", ylabel="net benefit", title="Decision curve (test)")
    ax.legend(fontsize=7)
    _save(fig, path)


def stability_bar(freq, path):
    fig, ax = plt.subplots(figsize=(5, 6))
    f = freq.sort_values()
    ax.barh(f.index, f.values, color="#4C72B0")
    ax.axvline(0.8, color="k", ls="--", lw=0.8)
    ax.set_xlabel("selection frequency (L1 logistic, half-samples)")
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, path)


def learning_curve_plot(sizes, scores, path):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    m, s = scores.mean(1), scores.std(1)
    ax.plot(sizes, m, "o-")
    ax.fill_between(sizes, m - s, m + s, alpha=0.2)
    ax.set(xlabel="training cases", ylabel="validation ROC-AUC", title="Learning curve (L2 logistic)")
    _save(fig, path)


def conformal_strip(p, sets, y, path):
    size = sets.sum(1)
    fig, ax = plt.subplots(figsize=(6, 2.4))
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(p))
    colors = np.where(size == 2, "#DD8452", np.where(y == 1, "#C44E52", "#4C72B0"))
    ax.scatter(p, y + jitter, c=colors, s=12)
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set_xlabel("P(malignant)")
    ax.set_title("Test cases; orange = conformal set {B, M} at alpha=0.05 (refer)")
    _save(fig, path)


def logreg_coefficients(model, names, path):
    coef = model.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coef))
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.barh(np.array(names)[order], coef[order],
            color=np.where(coef[order] > 0, "#C44E52", "#4C72B0"))
    ax.set_xlabel("standardised coefficient (log-odds per SD)")
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, path)


def shap_summary(model, X, path):
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    plt.figure()
    shap.summary_plot(sv, X, show=False, max_display=12, plot_size=(6, 5))
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
