"""Reproducible classification and regression model comparison mini-lab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC


RANDOM_STATE = 42
TEST_SIZE = 0.25
OUTPUT_PATH = Path(__file__).resolve().parent / "output.txt"


def make_regression_data() -> tuple[np.ndarray, np.ndarray]:
    """Return a small, deterministic, fictional numeric dataset."""
    x_values = np.array(
        [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -2, 0, 3],
        dtype=float,
    )
    noise = np.array(
        [0.2, -0.8, 0.4, 0.1, -0.5, 0.7, -0.2, 0.3, -0.6,
         0.5, -0.1, 0.8, -0.4, 0.2, -0.7, -0.3, 0.1, 0.6]
    )
    y_values = 4 + 0.8 * x_values + 0.45 * x_values**2 + noise
    return x_values.reshape(-1, 1), y_values


def split_regression_data(
    features: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split aligned numeric data, rejecting inputs too small for a useful holdout."""
    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError("features must be a non-empty 2D numeric array")
    if targets.ndim != 1 or len(features) != len(targets):
        raise ValueError("targets must be a 1D array aligned with features")
    if len(features) < 4:
        raise ValueError("at least four rows are required for a development/test split")
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("features and targets must contain only finite numbers")
    return train_test_split(
        features, targets, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


def build_classifiers() -> dict[str, object]:
    """Build classifiers with scaling learned only from each training fold."""
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "K-nearest neighbors (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "Support vector machine (RBF)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf")
        ),
    }


def build_regressors() -> dict[str, object]:
    """Build baseline, linear, and degree-2 polynomial regression models."""
    return {
        "Dummy mean regressor": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "Polynomial regression (degree 2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
    }


def run_classification() -> tuple[list[str], str]:
    wine = load_wine()
    x_dev, x_test, y_dev, y_test = train_test_split(
        wine.data,
        wine.target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=wine.target,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_classifiers()
    scores: dict[str, np.ndarray] = {}

    lines = [
        "CLASSIFICATION — built-in scikit-learn wine dataset",
        f"Features: {wine.data.shape[1]} measured wine attributes",
        "Target: cultivar class (0, 1, or 2; three labeled classes)",
        f"Split: {len(y_dev)} development rows / {len(y_test)} held-out rows "
        f"(stratified, test_size={TEST_SIZE}, random_state={RANDOM_STATE})",
        "Validation: stratified 5-fold cross-validation on development rows",
        "Scaling: StandardScaler is inside each classifier pipeline",
        "",
        "Validation accuracy (mean +/- standard deviation):",
    ]
    for name, model in models.items():
        scores[name] = cross_val_score(
            model, x_dev, y_dev, cv=folds, scoring="accuracy"
        )
        lines.append(
            f"  {name}: {scores[name].mean():.4f} +/- {scores[name].std():.4f}"
        )

    selected_name = max(models, key=lambda name: scores[name].mean())
    selected_model = models[selected_name].fit(x_dev, y_dev)
    predictions = selected_model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    lines.extend(
        [
            f"Selected using development validation only: {selected_name}",
            f"Held-out accuracy: {accuracy:.4f} ({int((predictions == y_test).sum())}/{len(y_test)} correct)",
            "Held-out examples (true class -> predicted class):",
        ]
    )
    for true_label, predicted_label in zip(y_test[:8], predictions[:8]):
        lines.append(
            f"  {wine.target_names[true_label]} -> {wine.target_names[predicted_label]}"
        )
    lines.append(
        "Observation: cross-validation compares models without using the held-out "
        "examples for selection."
    )
    return lines, selected_name


def run_regression() -> list[str]:
    features, targets = make_regression_data()
    x_dev, x_test, y_dev, y_test = split_regression_data(features, targets)
    folds = KFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    models = build_regressors()
    scores: dict[str, np.ndarray] = {}

    lines = [
        "",
        "REGRESSION — self-created fictional numeric data",
        "Feature: one input value x (includes negative values, zero, and duplicates)",
        "Target: continuous y = 4 + 0.8x + 0.45x^2 + fixed small noise",
        f"Split: {len(y_dev)} development rows / {len(y_test)} held-out rows "
        f"(test_size={TEST_SIZE}, random_state={RANDOM_STATE})",
        "Validation: 4-fold cross-validation on the same development split",
        "",
        "Validation R-squared (mean +/- standard deviation):",
    ]
    for name, model in models.items():
        scores[name] = cross_val_score(model, x_dev, y_dev, cv=folds, scoring="r2")
        lines.append(
            f"  {name}: {scores[name].mean():.4f} +/- {scores[name].std():.4f}"
        )

    selected_name = max(models, key=lambda name: scores[name].mean())
    lines.append(f"Selected using development validation only: {selected_name}")
    lines.append("Held-out metrics (each model fitted on the same development rows):")
    for name, model in models.items():
        model.fit(x_dev, y_dev)
        predictions = model.predict(x_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        lines.append(
            f"  {name}: MAE={mean_absolute_error(y_test, predictions):.4f}, "
            f"RMSE={rmse:.4f}, R-squared={r2_score(y_test, predictions):.4f}"
        )

    selected_model = models[selected_name].fit(x_dev, y_dev)
    selected_predictions = selected_model.predict(x_test)
    lines.append(f"Held-out numeric predictions from {selected_name}:")
    for actual, predicted in zip(y_test, selected_predictions):
        lines.append(f"  actual={actual:.3f} -> predicted={predicted:.3f}")
    lines.extend(
        [
            "Observation: the quadratic pipeline can represent the curved data "
            "pattern; the dummy regressor is a constant-mean baseline.",
            "A regression result is numeric because it estimates a continuous "
            "quantity. Classification instead assigns an input to a labeled "
            "category.",
        ]
    )
    return lines


def build_report() -> str:
    classification_lines, _ = run_classification()
    lines = classification_lines + run_regression()
    lines.extend(
        [
            "",
            "Limits: results describe these fixed splits and teaching datasets only. "
            "They do not establish performance on unrelated real-world data or a "
            "deployment. The synthetic regression sample is small and intentionally "
            "simple.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    report = build_report()
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"\nSaved: {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
