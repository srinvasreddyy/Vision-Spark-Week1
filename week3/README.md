# Week 03 — Supervised Prediction Comparison

**Title:** Supervised Prediction Comparison
**Description:** Compare classification and regression algorithms using validation splits and held-out examples, with built-in and self-created teaching data.

## Deliverables

- `supervised_prediction.py` — reproducible classification and regression comparisons
- `test_supervised_prediction.py` — focused model-setup and boundary-input tests
- `output.txt` — actual generated validation scores, held-out metrics, and predictions
- `requirements.txt` — pinned Python dependency declaration (`scikit-learn 1.10.0`)

## Run

Requires Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python supervised_prediction.py
python -m unittest -v
```

Running the script refreshes `output.txt`. The fixed random seeds make the
splits and reported results reproducible for a given scikit-learn version.

## Inputs, provenance, and methods

- **Classification:** scikit-learn's built-in wine dataset (`load_wine`), with
  13 measured attributes as features and the three cultivar labels as the
  target. A stratified 75/25 development/held-out split is created first.
  Logistic regression, 5-nearest neighbors, and an RBF support-vector
  classifier are compared by stratified 5-fold validation accuracy on the
  development split. Every classifier puts `StandardScaler` inside its
  pipeline to prevent validation-fold leakage. The highest mean validation
  accuracy selects the model; held-out examples are reported only afterward.
- **Regression:** 18 fictional rows are created in code from a quadratic
  numeric relationship with small fixed noise. The single feature is `x`;
  the continuous target is `y`. The 75/25 development/held-out split is shared
  by a mean dummy baseline, ordinary linear regression, and a degree-2
  `PolynomialFeatures` + `LinearRegression` pipeline. Four-fold development
  validation R-squared selects the model. MAE, RMSE, R-squared, and selected
  model predictions are then reported for held-out rows.
- **Boundary checks:** tests cover empty and one-row inputs (rejected because
  they cannot form the required split), mismatched arrays, non-finite values,
  negative and zero values, and duplicate feature rows.

The repository does not contain the referenced Sheet 3 or Sheet 5 documents
or a separately linked walkthrough download. This folder implements the
specified supervised-learning walkthrough using the built-in wine data and
locally created regression inputs; it does not claim to reproduce unavailable
sheet-only examples.

## Results and observations

The generated `output.txt` records the actual scores and held-out examples
from the run. Validation scores are used for model selection, not the held-out
test data. Regression output is numeric because the target represents a
continuous quantity; classification output is one of the wine's labeled
categories.

The polynomial model can capture curvature that a straight-line model cannot,
while the dummy model provides a no-feature baseline. The wine dataset is a
small labeled teaching dataset. The synthetic regression data is intentionally
simple. Neither result implies performance on unrelated real data or in a
deployment; the comparison is limited to these data, splits, and settings.
