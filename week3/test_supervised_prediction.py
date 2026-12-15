import unittest

import numpy as np

from supervised_prediction import (
    build_classifiers,
    build_regressors,
    make_regression_data,
    split_regression_data,
)


class SupervisedPredictionTests(unittest.TestCase):
    def test_synthetic_data_is_numeric_and_includes_boundary_values(self):
        features, targets = make_regression_data()
        self.assertEqual(features.shape, (18, 1))
        self.assertEqual(targets.shape, (18,))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.isfinite(targets).all())
        self.assertIn(0.0, features)
        self.assertTrue((features < 0).any())
        self.assertLess(len(np.unique(features)), len(features))

    def test_rejects_empty_and_single_row_splits(self):
        with self.assertRaisesRegex(ValueError, "at least four rows"):
            split_regression_data(np.empty((0, 1)), np.array([]))
        with self.assertRaisesRegex(ValueError, "at least four rows"):
            split_regression_data(np.array([[1.0]]), np.array([2.0]))

    def test_rejects_misaligned_or_non_finite_data(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            split_regression_data(np.ones((4, 1)), np.ones(3))
        with self.assertRaisesRegex(ValueError, "finite"):
            split_regression_data(np.array([[0.0], [1.0], [2.0], [np.nan]]), np.ones(4))

    def test_accepts_duplicates_zero_and_negative_values(self):
        features = np.array([[-2.0], [0.0], [0.0], [3.0], [-2.0], [1.0]])
        targets = np.array([3.0, 1.0, 1.0, 5.0, 3.0, 2.0])
        x_dev, x_test, y_dev, y_test = split_regression_data(features, targets)
        self.assertEqual(len(x_dev) + len(x_test), len(features))
        self.assertEqual(len(y_dev) + len(y_test), len(targets))

    def test_classifier_scalers_are_inside_pipelines(self):
        classifiers = build_classifiers()
        self.assertEqual(len(classifiers), 3)
        for model in classifiers.values():
            self.assertEqual(model.steps[0][0], "standardscaler")

    def test_regression_includes_dummy_linear_and_polynomial_models(self):
        regressors = build_regressors()
        self.assertEqual(
            set(regressors),
            {
                "Dummy mean regressor",
                "Linear regression",
                "Polynomial regression (degree 2)",
            },
        )
        self.assertEqual(
            regressors["Polynomial regression (degree 2)"].steps[0][0],
            "polynomialfeatures",
        )


if __name__ == "__main__":
    unittest.main()
