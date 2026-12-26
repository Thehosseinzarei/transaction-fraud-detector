"""Unit tests: python -m unittest test_model -v"""

import unittest

import numpy as np

from generate_data import generate
from model import (LogisticRegressionGD, average_precision, build_features,
                   metrics_at, roc_auc, rule_score)


class TestFraudDetector(unittest.TestCase):
    def test_dataset_is_reproducible_and_imbalanced(self):
        a, b = generate(5000, seed=7), generate(5000, seed=7)
        self.assertTrue(a.equals(b))
        self.assertLess(a.is_fraud.mean(), 0.03)
        self.assertGreater(a.is_fraud.sum(), 0)

    def test_rule_score_range(self):
        s = rule_score(generate(2000, seed=1))
        self.assertTrue(((s >= 0) & (s <= 1)).all())

    def test_metrics_perfect_and_useless(self):
        y = np.array([0, 0, 1, 1])
        perfect = metrics_at(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
        self.assertEqual((perfect["precision"], perfect["recall"]), (1.0, 1.0))
        self.assertAlmostEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)

    def test_logistic_regression_learns(self):
        df = generate(20000, seed=3)
        x = build_features(df).to_numpy()
        y = df.is_fraud.to_numpy()
        model = LogisticRegressionGD(epochs=300).fit(x, y)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        self.assertGreater(roc_auc(y, model.predict_proba(x)), 0.85)


if __name__ == "__main__":
    unittest.main()
