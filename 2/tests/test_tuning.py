"""Regression checks for precision-first selection and out-of-fold scoring."""
import importlib
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))


def candidate(name, precision, recall, features=None):
    return dict(candidate=name, precision=precision, recall=recall,
                features=features or ['power'], k=1.0, alpha=1e-5)


class TuningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = importlib.import_module('tune_features')

    def test_precision_never_overrides_recall_constraint(self):
        rows = [candidate('too_few', 1.0, .85), candidate('eligible', .8, .9),
                candidate('higher_recall', .7, 1.0)]
        self.assertEqual(self.t.select_best(rows, .9)['candidate'], 'eligible')

    def test_infeasible_or_undefined_precision_is_not_selected(self):
        self.assertIsNone(self.t.select_best([candidate('low', 1, .89)], .9))
        self.assertIsNone(self.t.select_best([candidate('none', None, 0)], 0))
        self.assertIsNone(self.t.select_best([], .9))

    def test_ties_choose_recall_then_fewer_features_deterministically(self):
        a = candidate('a', .8, .9)
        b = candidate('b', .8, 1, ['power', 'max (temperature)'])
        c = candidate('c', .8, 1)
        self.assertEqual(self.t.select_best([a, b, c], .9), c)
        self.assertEqual(self.t.select_best([c, b, a], .9), c)

    def test_constraints_and_nonfinite_parameters_rejected(self):
        for floor in [-.1, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                self.t.select_best([], floor)
        for k in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                self.t.threshold_predictions([0.0], k)

    def test_threshold_uses_strict_log_odds_boundary(self):
        self.assertEqual(self.t.threshold_predictions([-1, 0, 1], 1), [0, 0, 1])
        self.assertEqual(self.t.threshold_predictions([math.log(2), math.log(4)], 2), [0, 1])

    def test_all_127_original_subsets_and_no_target_or_date(self):
        sets = self.t.automatic_candidates()
        self.assertEqual(len(sets), 127)
        self.assertEqual(len({tuple(x) for x in sets.values()}), 127)
        universe = {'avg (temperature)', 'max (temperature)', 'min (temperature)',
                    'avg (humidity)', 'max (humidity)', 'min (humidity)', 'power'}
        self.assertTrue(all(set(x) <= universe and x for x in sets.values()))
        self.assertIn(universe, [set(x) for x in sets.values()])

    def test_held_out_row_cannot_change_other_scores_from_same_fold(self):
        # Mutating one validation row must not alter its fold's fitted model.
        # A fit over all rows would change the other validation row's score.
        row = lambda p: ['2021-07-01', 15., 20., 10., 60., 80, 40, p]
        X = [row(p) for p in [1, 2, 3, 4, 10, 11, 12, 13]]
        y = [0, 0, 0, 0, 1, 1, 1, 1]
        folds = [[0, 4], [1, 5], [2, 6], [3, 7]]
        scores = self.t.oof_scores(X, y, ['power'], 1e-5, folds)
        changed = [r[:] for r in X]
        changed[0][-1] = 1000000
        after = self.t.oof_scores(changed, y, ['power'], 1e-5, folds)
        self.assertEqual(len(scores), 8)
        self.assertEqual(scores[4], after[4])
        self.assertNotEqual(scores[0], after[0])

    def temporal_fixture(self, labels):
        rows = [['2021-07-01', 15., 20., 10., 60., 80., 40., float(i)]
                for i in range(len(labels))]
        folds = self.t.stratified_folds(labels)
        choice = dict(features=['power'], alpha=1e-5, k=1)
        return self.t.detailed_results(rows, labels, folds, {'example': choice})[2]

    def test_short_temporal_windows_report_actual_sizes(self):
        rows = self.temporal_fixture([i % 2 for i in range(250)])
        self.assertEqual([(r['n_train'], r['n_valid']) for r in rows],
                         [(180, 60), (240, 10)])
        self.assertTrue(all(r['status'] == 'ok' for r in rows))

    def test_temporal_prefix_without_positives_does_not_abort_cv(self):
        rows = self.temporal_fixture([0] * 180 + [i % 2 for i in range(70)])
        self.assertEqual(rows[0]['status'], 'unavailable')
        self.assertIsNone(rows[0]['recall'])
        self.assertTrue(rows[0]['reason'])
        self.assertEqual(rows[1]['status'], 'ok')

    def test_invalid_fold_partition_rejected(self):
        with self.assertRaises(ValueError):
            self.t.oof_scores([[0]] * 4, [0, 0, 1, 1], ['power'], 1e-5,
                              [[0, 1], [1, 2]])


if __name__ == '__main__':
    unittest.main()
