"""Focused invariants for the cooperative sensing pipeline."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np

import cooperative_data
from cooperative_data import energy_feature, make_split, observation_features
from cooperative_experiment import (calibrate, calibrate_with_errors, decisions,
                                    fixed_training_split, fused)
from cooperative_multiseed import aggregate_fixed


class CooperativeTests(unittest.TestCase):
    def test_trial_grouping_and_independent_observations(self):
        sources = []
        original = cooperative_data.receiver_signal
        def capture_source(source, snr, rng):
            sources.append(source.copy())
            return original(source, snr, rng)
        with patch.object(cooperative_data, 'receiver_signal', side_effect=capture_source):
            data = make_split(-10, 3, 4, True, 50, np.random.default_rng(123))
        self.assertEqual(data['h0'].shape, (3, 4, 64, 4))
        self.assertEqual(data['h1'].shape, (3, 4, 64, 4))
        self.assertEqual(data['trial_ids'].tolist(), [50, 51, 52])
        self.assertFalse(np.array_equal(data['h1'][0, 0], data['h1'][0, 1]))
        self.assertFalse(np.array_equal(data['h0'][0, 0], data['h0'][0, 1]))
        self.assertTrue(np.isfinite(data['h0']).all())
        self.assertTrue(np.isfinite(data['h1']).all())
        for trial in range(3):
            for user in range(1, 4):
                np.testing.assert_array_equal(sources[4*trial], sources[4*trial+user])
        self.assertFalse(np.array_equal(sources[0], sources[4]))

    def test_fusion_truth_tables_and_single_user_equivalence(self):
        bits = np.array([[0, 0, 0, 0], [1, 0, 0, 0],
                         [1, 1, 0, 0], [1, 1, 1, 0],
                         [1, 1, 1, 1]], dtype=bool)
        self.assertEqual(fused(bits, 'or').tolist(), [False, True, True, True, True])
        self.assertEqual(fused(bits, 'and').tolist(), [False, False, False, False, True])
        self.assertEqual(fused(bits, 'majority').tolist(), [False, False, False, True, True])
        one = np.array([[0.2], [0.8]], dtype=float)
        for rule in ('or', 'and', 'majority', 'average'):
            np.testing.assert_array_equal(decisions(one, rule, 0.5), [False, True])

    def test_calibration_uses_global_false_alarm(self):
        rng = np.random.default_rng(4)
        cal0 = rng.normal(size=(2000, 8))
        for rule in ('or', 'and', 'majority', 'average'):
            threshold, pfa = calibrate(cal0, rule, 0.1)
            self.assertAlmostEqual(pfa, decisions(cal0, rule, threshold).mean())
            self.assertLessEqual(abs(pfa - 0.1), 0.01)

    def test_reporting_error_or_floor(self):
        pe = 0.1
        rng = np.random.default_rng(3)
        received = rng.random((100000, 8)) < pe
        empirical = fused(received, 'or').mean()
        self.assertAlmostEqual(empirical, 1 - (1-pe)**8, delta=0.01)

    def test_recalibration_with_errors_exposes_or_floor(self):
        pe, k = 0.1, 8
        cal0 = np.random.default_rng(5).normal(size=(4000, k))
        rng = np.random.default_rng(6)
        _, or_pfa, or_floor = calibrate_with_errors(cal0, 'or', pe, rng)
        self.assertAlmostEqual(or_floor, 1 - (1 - pe) ** k, delta=0.03)
        self.assertGreater(or_pfa, 0.5)  # 0.1 is unreachable for OR
        _, majority_pfa, _ = calibrate_with_errors(cal0, 'majority', pe, rng)
        self.assertLessEqual(abs(majority_pfa - 0.1), 0.01)

    def test_energy_feature_matches_feature_column(self):
        y = np.random.default_rng(7).normal(size=1280)
        np.testing.assert_allclose(observation_features(y)[:, 0],
                                   energy_feature(y), rtol=1e-6)

    def test_training_split_is_persisted_by_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / 'snr_-10'
            folder.mkdir()
            np.savez(folder / 'train.npz', trial_ids=np.arange(20))
            first, digest = fixed_training_split(root, [-10])
            second, repeated_digest = fixed_training_split(root, [-10])
            self.assertEqual(first, second)
            self.assertEqual(digest, repeated_digest)
            part = first['partitions']['-10']
            self.assertFalse(set(part['train_trial_ids']) & set(part['val_trial_ids']))
            self.assertEqual(len(part['train_trial_ids']), 16)
            self.assertEqual(len(part['val_trial_ids']), 4)

    def test_seed_aggregation_flags_noncomparable_pfa(self):
        payloads = {}
        for seed, pd, pfa, valid in ((1, 0.6, 0.10, True),
                                     (2, 0.7, 0.11, True),
                                     (3, 0.8, 0.15, False)):
            payloads[seed] = {'fixed_pfa': [{'snr': -10, 'k': 4, 'detector': 'dl',
                                             'fusion': 'majority', 'pd': pd,
                                             'test_pfa': pfa, 'pfa_comparable': valid}]}
        row = aggregate_fixed(payloads)[0]
        self.assertAlmostEqual(row['pd_mean'], 0.7)
        self.assertEqual(row['comparable_seeds'], 2)
        self.assertFalse(row['all_pfa_comparable'])


if __name__ == '__main__':
    unittest.main()
