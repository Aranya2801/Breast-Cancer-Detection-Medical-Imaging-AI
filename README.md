# Breast cancer detection from FNA image features

Benign vs. malignant classification of breast masses from fine-needle aspirate
(FNA) images, using the Wisconsin Diagnostic Breast Cancer (WDBC) data. The focus
is on *how* the model is evaluated, not only on the headline accuracy. Concretely:
nested cross-validation, a test set that is only opened once, confidence intervals
on everything, a decision threshold chosen for clinical sensitivity, and
conformal prediction so the model can say "I'm not sure, send this to a
pathologist".

WDBC is a small, clean, much-used dataset, and almost any model gets ~97% accuracy
on it. I wanted to see what still needs answering once accuracy stops being the
question:

1. Is the "best model" really better, or is that noise from one split?
2. What threshold would you actually use if a missed cancer costs far more than a false alarm?
3. Can the model tell you when it shouldn't be trusted?
4. How many of the 30 features are really needed?

Full write-up with all figures: **[reports/REPORT.md](reports/REPORT.md)**

## Data

569 aspirates from the University of Wisconsin Hospitals (Wolberg, Street &
Mangasarian, 1993–95): 357 benign and 212 malignant. For each digitised slide, ten
nuclear properties (radius, texture, perimeter, area, smoothness, compactness,
concavity, concave points, symmetry, fractal dimension) were measured on
the outlined nuclei and summarised as **mean**, **standard error** and **worst**
(mean of the three largest values), giving 30 features. The file is `data/raw/wdbc.xlsx`.
See [data/README.md](data/README.md) for provenance and licence.

## Protocol

```
569 cases
 ├─ 20% test (114)  ── locked until the end
 └─ 80% train (455)
      ├─ 5x5 repeated stratified CV (outer)  -> model comparison, out-of-fold probabilities
      │     └─ 3-fold grid search (inner)    -> hyperparameters
      ├─ model choice: lowest mean Brier score (decided before looking at test)
      ├─ decision threshold: 98% sensitivity on out-of-fold predictions
      ├─ conformal calibration: out-of-fold scores, per class (Mondrian)
      └─ ablations: feature groups, stability selection, learning curve
```

All scaling happens inside the CV pipelines. Seeds are fixed. Two full runs give
byte-identical result files.

## Results

**Model comparison** (CV = 25 outer folds on the training set; test = 114 held-out cases,
95% stratified bootstrap CI, 2000 resamples; DeLong p-value vs. L2 logistic regression)

| model | CV AUC | CV Brier | test AUC [95% CI] | test Brier | test acc @0.5 | DeLong p |
|---|---|---|---|---|---|---|
| MLP (1 hidden layer, 32) | 0.994 ± 0.006 | 0.0200 ± 0.0098 | 0.996 [0.984, 1.000] | 0.0188 | 0.974 | 0.82 |
| SVM (RBF) | 0.994 ± 0.007 | 0.0215 ± 0.0086 | 0.996 [0.985, 1.000] | 0.0180 | 0.982 | 1.00 |
| Logistic regression (L2) | 0.994 ± 0.006 | 0.0241 ± 0.0090 | 0.996 [0.987, 1.000] | 0.0213 | 0.965 | – |
| Logistic regression (L1) | 0.992 ± 0.009 | 0.0251 ± 0.0113 | 0.996 [0.989, 1.000] | 0.0220 | 0.974 | 0.83 |
| LightGBM | 0.993 ± 0.007 | 0.0288 ± 0.0120 | 0.998 [0.991, 1.000] | 0.0263 | 0.974 | 0.30 |
| k-NN | 0.988 ± 0.012 | 0.0343 ± 0.0127 | 0.995 [0.987, 1.000] | 0.0377 | 0.939 | 0.82 |
| Random forest | 0.988 ± 0.008 | 0.0355 ± 0.0112 | 0.994 [0.985, 1.000] | 0.0315 | 0.974 | 0.62 |

None of the test-set AUC differences are significant. The fold-to-fold spread in CV is larger than the
gaps between models. The real difference is in **calibration**: the
tree ensembles rank well but their probabilities are worse (higher Brier), which matters
once you put a threshold on them.

**Operating point.** The default 0.5 threshold on the selected model (MLP) misses 3 of 42
cancers on the test set. With the threshold picked on training data for 98% sensitivity (t = 0.199):

| | sensitivity | specificity | missed cancers | false alarms |
|---|---|---|---|---|
| t = 0.5 | 0.929 | 1.000 | 3 | 0 |
| **t = 0.199** | **0.976** [0.929, 1.000] | **0.986** [0.958, 1.000] | **1** | **1** |

**Conformal prediction** (α = 0.05, class-conditional). Calibrated on the 455
out-of-fold training scores, the sets cover the true label for 98.6% of benign and
95.2% of malignant test cases, so the 95% per-class target holds. 98.2% of cases get a single
label (accuracy 99.1% on those). The remaining 2 cases get an empty set, i.e.
they look unlike either class, and are routed to "refer". Both sit right at the
threshold (p ≈ 0.24–0.26), and one of them is the false alarm above.

A plain split-conformal version (25% of train held out for calibration, repeated 50
times) also hits its coverage target, but it refers 12.7% ± 12.8% of cases. With only ~42
malignant calibration cases, one or two malignant aspirates that look completely benign
decide the quantile. This is why the deployed version uses the cross-conformal calibration.

**Feature ablation** (L2 logistic, CV AUC)

| features | n | CV AUC |
|---|---|---|
| standard error only | 10 | 0.940 ± 0.026 |
| mean only | 10 | 0.985 ± 0.007 |
| worst only | 10 | 0.991 ± 0.010 |
| all | 30 | 0.994 ± 0.006 |
| **stability-selected top 3** (texture_worst, concave points_mean, radius_worst) | 3 | 0.993 ± 0.006 (test 0.992 [0.980, 1.000]) |

Three features, picked by L1 stability selection (each chosen in ≥98% of 200 half-samples),
get within noise of the full 30-feature model. 21 feature pairs have |r| > 0.9 (radius,
perimeter and area are essentially the same measurement), so most of the 30 columns are redundant.

<p align="center">
  <img src="reports/figures/cv_auc_boxplot.png" width="45%">
  <img src="reports/figures/calibration_oof.png" width="36%">
</p>
<p align="center">
  <img src="reports/figures/conformal_sets.png" width="55%">
  <img src="reports/figures/decision_curve.png" width="38%">
</p>

## The one case nothing catches

One malignant test aspirate (row 73 of the file) gets p = 0.017 from the selected model and a
confident {benign} conformal set. All seven models put it below the 0.199 threshold (the highest is
random forest at 0.16). Its size and concave-point features fall around the 93rd–96th
percentile of *benign* cases but only the 9th–15th percentile of malignant ones. Its worst
texture is lower than in 96% of the malignant cases. So it is a small, smooth-looking cancer
right in the overlap between the classes. I don't think more modelling on these 30 features
fixes this. It is the strongest argument in this repo for keeping a tool like this as a second
reader.

## Running it

```bash
pip install -r requirements.txt

python scripts/run_experiments.py           # everything, ~4 min on 2 CPU cores
python scripts/run_experiments.py --quick   # smoke test, ~1 min

python scripts/predict.py my_cases.csv      # needs the 30 WDBC column names
streamlit run app/streamlit_app.py

pytest -q
```

Outputs go to `results/` (CSV/JSON + `model.joblib`) and `reports/figures/`.
Settings live in `configs/experiment.yaml`.

## Layout

```
bcd/
  data.py        loading + validation (column check, label check, duplicate ids)
  models.py      7 candidate models and their search grids
  metrics.py     bootstrap CIs, DeLong test, ECE, threshold selection, net benefit
  conformal.py   Mondrian split-conformal classifier
  plots.py       figures
  predict.py     loads the saved bundle, returns probability + conformal set
scripts/
  run_experiments.py
  predict.py
app/streamlit_app.py
configs/experiment.yaml
tests/           unit tests for the data loader, metrics, DeLong and conformal coverage
results/         every number in this README comes from a file in here
reports/         REPORT.md and figures
```

## Limitations

- One institution, collected in the early 1990s, with images digitised and nuclei outlined
  semi-manually. There has been no external validation, so I would expect the numbers to drop on any other lab's data.
- The test set has 114 cases (42 malignant). One case changes sensitivity by 2.4 points, which is
  why the CIs are wide.
- The conformal guarantee assumes new cases are exchangeable with the training data. A different
  scanner or a different staining protocol breaks that assumption.
- This works on features extracted from the images, not on raw pixels. An image-level model
  (raw FNA patches, or mammograms with CBIS-DDSM / VinDr-Mammo) is the obvious next step. An earlier
  version of this README described a mammography ensemble that I had planned but never
  built or trained, so I removed it. Nothing in this repo is about mammography yet.

**Not a medical device. Research and teaching use only.**

## References

- W. N. Street, W. H. Wolberg, O. L. Mangasarian. *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE 1993.
- E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson. *Comparing the areas under two or more correlated ROC curves.* Biometrics, 1988.
- V. Vovk, A. Gammerman, G. Shafer. *Algorithmic Learning in a Random World.* Springer, 2005 (Mondrian conformal prediction).
- N. Meinshausen, P. Bühlmann. *Stability selection.* JRSS-B, 2010.
- A. J. Vickers, E. B. Elkin. *Decision curve analysis.* Medical Decision Making, 2006.

MIT licence. Aranya Ghosh, 2026.
