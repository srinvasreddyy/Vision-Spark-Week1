import unittest

from study_statistics import (
    QUIZ_MARKS,
    STUDY_HOURS,
    correlation,
    covariance,
    fit_gradient_descent,
    mean,
    variance,
)


class StudyStatisticsTests(unittest.TestCase):
    def test_population_and_sample_variance(self):
        self.assertAlmostEqual(variance(STUDY_HOURS), 1.55859375)
        self.assertAlmostEqual(variance(STUDY_HOURS, sample=True), 1.78125)

    def test_paired_covariance_and_correlation(self):
        self.assertAlmostEqual(covariance(STUDY_HOURS, QUIZ_MARKS), 18.640625)
        self.assertAlmostEqual(covariance(STUDY_HOURS, QUIZ_MARKS, sample=True), 21.303571428571427)
        self.assertAlmostEqual(correlation(STUDY_HOURS, QUIZ_MARKS), 0.995, places=2)

    def test_constant_vector_has_undefined_correlation(self):
        self.assertIsNone(correlation([5.0] * 8, QUIZ_MARKS))

    def test_learning_rate_point_one_reduces_loss_faster(self):
        slow = fit_gradient_descent(STUDY_HOURS, QUIZ_MARKS, 0.01, 200)
        fast = fit_gradient_descent(STUDY_HOURS, QUIZ_MARKS, 0.1, 200)
        self.assertLess(fast[-1], slow[-1])
        self.assertEqual(len(fast), 201)

    def test_rejects_mismatched_pairs(self):
        with self.assertRaises(ValueError):
            correlation([1.0, 2.0], [1.0])

    def test_mean(self):
        self.assertAlmostEqual(mean(STUDY_HOURS), 2.8125)


if __name__ == "__main__":
    unittest.main()
