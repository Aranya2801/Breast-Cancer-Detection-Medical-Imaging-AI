# Evaluating a breast-FNA classifier beyond accuracy

*Aranya Ghosh, November 2026*

## 1. Motivation

WDBC is one of the most-used datasets in ML teaching, and published accuracies on it run
from about 95% to "100%". Most of that spread comes from the evaluation, not the model:
a single random split, scaling fitted before splitting, the threshold left at 0.5, and
no intervals. I wanted to build the evaluation I'd want to see before trusting a number
like this, and then find out what is actually left to learn once accuracy saturates.

## 2. Data

569 FNA samples (357 benign / 212 malignant). There are 30 real-valued features: 10 nuclear
measurements × {mean, SE, worst}. There are no missing values and no duplicate IDs (the
loader checks both). Correlation is extreme: 21 feature pairs have |r| > 0.9. Radius, perimeter
and area are almost deterministic functions of each other.

![correlation](figures/correlation.png)

## 3. Method

**Split.** A stratified 80/20 split with seed 42. The 114-case test set is used once, after every
choice below has been fixed.

**Model comparison.** Seven models: L2 and L1 logistic regression, RBF-SVM, k-NN, random forest,
LightGBM and a one-hidden-layer MLP. Each sits in a pipeline, so standardisation is fitted per fold.
Hyperparameters come from a 3-fold inner grid search on AUC inside 5×5 repeated stratified outer CV,
which gives 25 unbiased outer estimates per model. The grids are kept small on purpose: with 455
cases, a big search mostly fits noise.

**Selection rule.** The model with the lowest mean outer-fold Brier score goes forward. I chose
Brier over AUC because AUC only measures ranking, while the next steps (threshold,
conformal sets) depend on the probabilities themselves.

**Threshold.** The largest threshold that reaches 98% sensitivity on the *out-of-fold* training
predictions. It is frozen before the test set is scored.

**Uncertainty.** Mondrian (class-conditional) conformal prediction. The non-conformity score is
1 − p̂(true class), and quantiles are taken separately per class, so the coverage guarantee holds
for malignant cases on their own and is not averaged away by the benign majority. Two
calibration schemes:

- *split*: the model is refit on 75% of train and calibrated on the other 25%; repeated with 50
  random splits.
- *cross-conformal*: calibrated on the out-of-fold scores of all 455 training cases and paired
  with the final model. This is only approximately valid, because the OOF scores come from
  slightly different fits, but it has four times the calibration data.

**Statistics.** Stratified percentile bootstrap (2000 resamples) for every test metric.
DeLong's test for paired AUC comparisons, using my own implementation of the fast midrank
version, unit-tested against sklearn's AUC. Decision-curve analysis for clinical net benefit.

**Ablations.** Feature groups (mean / SE / worst); L1 stability selection (C = 0.1, 200
half-samples); small logistic models on the top-k stable features; a learning curve.

## 4. Results

### 4.1 Models are statistically indistinguishable on ranking

| model | CV AUC | CV Brier | test AUC [95% CI] | test Brier | DeLong p vs LR |
|---|---|---|---|---|---|
| MLP | 0.994 ± 0.006 | 0.0200 | 0.996 [0.984, 1.000] | 0.0188 | 0.82 |
| SVM (RBF) | 0.994 ± 0.007 | 0.0215 | 0.996 [0.985, 1.000] | 0.0180 | 1.00 |
| LR (L2) | 0.994 ± 0.006 | 0.0241 | 0.996 [0.987, 1.000] | 0.0213 | – |
| LR (L1) | 0.992 ± 0.009 | 0.0251 | 0.996 [0.989, 1.000] | 0.0220 | 0.83 |
| LightGBM | 0.993 ± 0.007 | 0.0288 | 0.998 [0.991, 1.000] | 0.0263 | 0.30 |
| k-NN | 0.988 ± 0.012 | 0.0343 | 0.995 [0.987, 1.000] | 0.0377 | 0.82 |
| Random forest | 0.988 ± 0.008 | 0.0355 | 0.994 [0.985, 1.000] | 0.0315 | 0.62 |

![cv](figures/cv_auc_boxplot.png)

Every test-AUC interval overlaps every other, and no DeLong test comes close to significance.
The outer-fold spread (SD ≈ 0.006–0.012) is larger than any between-model gap.
LightGBM has the highest test AUC but the worst CV Brier of the top five. Without the
nested CV, "LightGBM is best" would have been the conclusion from this single split.

![roc](figures/roc_pr_test.png)

### 4.2 Calibration separates them

![calibration](figures/calibration_oof.png)

On out-of-fold predictions the MLP and SVM sit close to the diagonal. Random forest is
under-confident in the 0.1–0.3 range, a known effect of averaging trees. Logistic regression is
slightly over-confident around 0.7–0.8. Test ECE of the selected MLP is 0.021.

### 4.3 The default threshold is the wrong one

At t = 0.5 the MLP has perfect test specificity but misses 3 of 42 cancers (sensitivity 0.929).
The threshold chosen on training OOF predictions for 98% sensitivity is t = 0.199. On test:

| | sens. [95% CI] | spec. [95% CI] | TP | FN | FP | TN |
|---|---|---|---|---|---|---|
| t = 0.5 | 0.929 | 1.000 | 39 | 3 | 0 | 72 |
| t = 0.199 | 0.976 [0.929, 1.000] | 0.986 [0.958, 1.000] | 41 | 1 | 1 | 71 |

Lowering the threshold catches two more cancers for one extra false alarm. The decision curve
shows positive net benefit over "biopsy everyone" and "biopsy no one" across the whole 1–80% range
of threshold probability. The selected model and L2 logistic regression are nearly identical here.

![dca](figures/decision_curve.png) ![cm](figures/confusion_test.png)

### 4.4 Conformal prediction: guarantees and where they bite

| α = 0.05 | coverage (B / M) | single label | {B,M} | empty |
|---|---|---|---|---|
| split, 50 repeats (mean ± sd) | 0.988 ± 0.017 / 0.974 ± 0.033 | 86.8% ± 12.3 | 12.7% ± 12.8 | 0.5% |
| cross-conformal (test) | 0.986 / 0.952 | 98.2% | 0% | 1.8% |

Both schemes meet the per-class 95% target. The split version is very inefficient and very
unstable: in some repeats it refers a third of the test set. The cause is the size of the
calibration set. With ~42 malignant calibration cases, the 95% quantile is the second-largest
score, so one or two malignant aspirates that look completely benign push the malignant threshold
to almost 1. Then nearly every benign case also gets "malignant" in its set. With all 170 malignant
OOF scores, the quantile stabilises at 0.64.

Under the cross-conformal sets, 112 of 114 test cases get a single label, with 99.1% accuracy on
those. The 2 "empty-set" cases (p ≈ 0.24 and 0.26) are flagged as atypical. One is the false alarm
from 4.3, the other a correctly suspected cancer. In practice both would go to a pathologist.

At α = 0.10 the quantiles get tighter and 7% of cases get an empty set. For binary problems that
is the expected trade-off, but it shows α = 0.05 is the more sensible setting here.

![conformal](figures/conformal_sets.png)
*(figure: one split-conformal repeat, which shows the inefficiency described above)*

### 4.5 Three features are enough

| features | CV AUC |
|---|---|
| SE only (10) | 0.940 ± 0.026 |
| mean only (10) | 0.985 ± 0.007 |
| worst only (10) | 0.991 ± 0.010 |
| mean + worst (20) | 0.991 ± 0.009 |
| all 30 | 0.994 ± 0.006 |
| top-3 stable: texture_worst, concave points_mean, radius_worst | 0.993 ± 0.006 |
| top-5 stable | 0.991 ± 0.010 |
| top-8 stable | 0.994 ± 0.006 |

![stability](figures/stability_selection.png)

The top three are chosen in 98–99.5% of half-samples, and concave points_worst in 94.5%. After
those, selection frequency drops quickly. A plain logistic regression on those three features
reaches a test AUC of 0.992 [0.980, 1.000]. The features also make sense: one size measure,
one shape irregularity measure and one chromatin texture measure. Street et al. also
settled on three features in the original work (mean texture, worst area, worst smoothness):
again one size, one texture and one boundary-shape measure.

The learning curve flattens after roughly 80 training cases. More data of the same kind
would not help much; different data (other sites, raw images) would.

![lc](figures/learning_curve.png)

### 4.6 Explanations

The standardised logistic coefficients and SHAP values for LightGBM agree on the main
drivers: worst-case size, concave points and texture. Because of the collinearity, the weight
spreads across radius, perimeter and area somewhat arbitrarily, so individual
coefficients shouldn't be over-read. Stability selection is the better guide to
which features matter.

![coef](figures/logreg_coefficients.png) ![shap](figures/shap_lightgbm.png)

### 4.7 Error analysis

The single missed cancer (row 73, p = 0.017) is discussed in the README. All seven models score it
below the threshold, and its features sit in the class overlap. I don't see a modelling fix.

## 5. Takeaways

1. On WDBC the choice of model barely matters. Reporting "model X wins" from one split
   without intervals is mostly reporting noise.
2. Calibration and the operating point matter more than which model you use. Moving from 0.5 to a
   threshold chosen on training data alone cut missed cancers from 3 to 1.
3. Class-conditional conformal prediction gives a usable "refer" signal, but the
   calibration set size for the minority class decides whether it is useful. Split conformal
   with ~40 positives wasn't.
4. Three of the 30 features carry nearly all the signal.

## 6. Limitations and next steps

The data is single-centre and three decades old, and the features were extracted semi-manually. The
test set is small (one cancer = 2.4 points of sensitivity). Nothing here has been validated
externally. The natural extensions are an image-level model on raw cytology images, and
a check of whether the 3-feature model and the conformal calibration transfer to another lab's
data. I haven't done either yet.

## Reproducing

`python scripts/run_experiments.py`. The seeds are fixed, two runs give identical outputs, and the
full run takes about 4 minutes on 2 CPU cores. Every number above is in `results/`.
