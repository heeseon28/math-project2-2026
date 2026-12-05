"""Sanity checks for the from-scratch Gaussian NB.

Run from the repository root:  python3 -m unittest discover -s 2/tests -v
"""
import os
import sys
import math
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bayes  # noqa: E402


def row(power, max_t=20.0, date="2021-07-01", avg_h=60.0):
    # date, avg T, max T, min T, avg H, max H, min H, power
    return [date, 15.0, max_t, 10.0, avg_h, 80, 40, power]


class TrainingTest(unittest.TestCase):
    def test_hand_computed_parameters_and_score(self):
        X = [row(1.0), row(3.0), row(10.0), row(14.0)]
        y = [0, 0, 1, 1]
        p = bayes.training(X, y, features="F1", k=1.0, alpha=1e-5)
        c0, c1 = p["classes"][0], p["classes"][1]
        self.assertAlmostEqual(c0["prior"], 0.5)
        self.assertAlmostEqual(c0["mean"][0], 2.0)
        self.assertAlmostEqual(c1["mean"][0], 12.0)
        self.assertAlmostEqual(c0["variance"][0], 2.0)   # ((1-2)^2+(3-2)^2)/(2-1)
        self.assertAlmostEqual(c1["variance"][0], 8.0)   # ((10-12)^2+(14-12)^2)/1

        x = 5.0
        s0 = math.log(0.5) - 0.5 * (math.log(2 * math.pi * 2.0) + (x - 2.0) ** 2 / 2.0)
        s1 = math.log(0.5) - 0.5 * (math.log(2 * math.pi * 8.0) + (x - 12.0) ** 2 / 8.0)
        self.assertAlmostEqual(bayes.decision_score(row(x), p), s1 - s0)
        self.assertEqual(bayes.predict(row(x), p), 0)
        self.assertEqual(bayes.predict(row(13.0), p), 1)

    def test_k_moves_threshold(self):
        X = [row(1.0), row(3.0), row(10.0), row(14.0)]
        y = [0, 0, 1, 1]
        diff = bayes.decision_score(row(6.0), bayes.training(X, y, features="F1"))
        low = bayes.training(X, y, features="F1", k=math.exp(diff) / 2)
        high = bayes.training(X, y, features="F1", k=math.exp(diff) * 2)
        self.assertEqual(bayes.predict(row(6.0), low), 1)
        self.assertEqual(bayes.predict(row(6.0), high), 0)

    def test_constant_feature_uses_variance_floor(self):
        X = [row(5.0), row(5.0), row(9.0), row(9.0)]
        y = [0, 0, 1, 1]
        p = bayes.training(X, y, features="F1", alpha=1e-3)
        overall = bayes._sample_variance([5.0, 5.0, 9.0, 9.0])
        self.assertAlmostEqual(p["classes"][0]["variance"][0], 1e-3 * overall)
        self.assertIn(bayes.predict(row(1e6), p), (0, 1))

    def test_too_few_class_samples(self):
        with self.assertRaises(ValueError):
            bayes.training([row(1.0), row(2.0), row(3.0)], [0, 0, 1], features="F1")

    def test_season_features(self):
        s, c = bayes.season_features("2021-01-01")
        self.assertAlmostEqual(s, 0.0)
        self.assertAlmostEqual(c, 1.0)
        s, c = bayes.season_features("2020-12-31")      # leap year: d=365, L=366
        self.assertAlmostEqual(math.atan2(s, c), 2 * math.pi * 365 / 366 - 2 * math.pi)

    def test_feature_order(self):
        inst = row(250.0, max_t=31.0, avg_h=70.0)
        self.assertEqual(bayes.extract_features(inst, bayes.FEATURE_SETS["F4"]), [250.0, 31.0, 70.0])


class EvaluateTest(unittest.TestCase):
    def test_no_predicted_outliers(self):
        m = bayes.evaluate([0, 0, 0], [0, 1, 1])
        self.assertIsNone(m["precision"])
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1"], 0.0)

    def test_no_actual_outliers(self):
        m = bayes.evaluate([0, 1, 0], [0, 0, 0])
        self.assertIsNone(m["recall"])
        self.assertEqual(m["fp"], 1)

    def test_metrics(self):
        m = bayes.evaluate([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
