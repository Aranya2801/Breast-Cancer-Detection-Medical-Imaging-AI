# Data

`raw/wdbc.xlsx` is the Breast Cancer Wisconsin (Diagnostic) dataset.

- Source: UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B
- Creators: W. H. Wolberg, W. N. Street, O. L. Mangasarian (University of Wisconsin)
- Licence: CC BY 4.0
- 569 rows, `id` + 30 features + `diagnosis` (1 = malignant, 0 = benign)

The same data ships with scikit-learn (`sklearn.datasets.load_breast_cancer`). I checked
that the values match. The only difference here is the 1/0 label encoding (sklearn uses
0 = malignant).

Feature naming: `<measurement>_<summary>`, where summary is `mean`, `se` (standard error)
or `worst` (mean of the three largest values in the image).

No patient-identifying information is included. The `id` column is the sample number from
the original study.
