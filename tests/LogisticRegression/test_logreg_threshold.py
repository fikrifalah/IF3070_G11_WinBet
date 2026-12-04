import unittest

import numpy as np
import pandas as pd

from src.LogisticRegression.logreg_threshold import ThresholdPreprocessor, ambang


SETTINGS = dict(n_thresholds=6, n_derived=4, derived_thresholds=4, smoothing=5.0)


def _synthetic_data(seed, rows=300):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "panjang_url": rng.normal(60, 15, rows),
        "jumlah_hyperlink": rng.exponential(80, rows).round(),
        "alamat_ip": rng.integers(0, 2, rows),
        "usia_domain": rng.integers(0, 5000, rows),
        "peringkat_halaman": rng.integers(0, 6, rows),
    }).astype(float)
    logit = (frame["panjang_url"] - 60) * (2 * frame["alamat_ip"] - 1) / 8
    labels = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int).to_numpy()
    frame.loc[::7, "usia_domain"] = -1
    frame.loc[::11, "panjang_url"] = np.nan
    return frame, labels


class AmbangTests(unittest.TestCase):
    def test_few_unique_values_give_midpoints(self):
        np.testing.assert_allclose(ambang(np.array([4.0, 1.0, 1.0, 2.0]), 3), [1.5, 3.0])
        self.assertEqual(len(ambang(np.array([7.0, 7.0]), 3)), 0)

    def test_many_unique_values_give_quantiles_below_maximum(self):
        np.testing.assert_allclose(ambang(np.arange(11.0), 3), [2.5, 5.0, 7.5])
        values = np.array([0.0, 1.0, 2.0, 3.0] + [5.0] * 8)
        np.testing.assert_allclose(ambang(values, 2), [13 / 3])


class ThresholdPreprocessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.labels = _synthetic_data(0)
        cls.new_frame, _ = _synthetic_data(1, rows=50)
        cls.preprocessor = ThresholdPreprocessor(**SETTINGS).fit(cls.frame, cls.labels)

    def test_transform_has_no_nan_and_consistent_columns(self):
        fitted = self.preprocessor.transform(self.frame)
        new = self.preprocessor.transform(self.new_frame)
        self.assertEqual(fitted.shape, (300, len(self.preprocessor.feature_names_)))
        self.assertEqual(new.shape, (50, len(self.preprocessor.feature_names_)))
        self.assertTrue(np.isfinite(fitted).all() and np.isfinite(new).all())
        np.testing.assert_allclose(fitted.mean(axis=0), 0.0, atol=1e-12)
        self.assertTrue(np.all(fitted.std(axis=0) > 0))
        self.assertIn("usia_domain_kosong", self.preprocessor.feature_names_)

    def test_two_fits_give_identical_matrix_and_derived_features(self):
        second = ThresholdPreprocessor(**SETTINGS).fit(self.frame, self.labels)
        np.testing.assert_array_equal(
            second.transform(self.frame), self.preprocessor.transform(self.frame)
        )
        self.assertEqual(second.derived_, self.preprocessor.derived_)
        self.assertEqual(second.feature_names_, self.preprocessor.feature_names_)

    def test_transform_of_other_data_does_not_change_fit_data_result(self):
        before = self.preprocessor.transform(self.frame)
        self.preprocessor.transform(self.new_frame * 1000 + 5)
        np.testing.assert_array_equal(self.preprocessor.transform(self.frame), before)
        np.testing.assert_array_equal(self.preprocessor.transform(self.frame.iloc[:10]), before[:10])

    def test_selected_derived_features_do_not_exceed_n_derived(self):
        self.assertEqual(len(self.preprocessor.derived_), 4)
        fewer = ThresholdPreprocessor(**{**SETTINGS, "n_derived": 2}).fit(self.frame, self.labels)
        self.assertEqual(fewer.derived_, self.preprocessor.derived_[:2])
        none = ThresholdPreprocessor(**{**SETTINGS, "n_derived": 0}).fit(self.frame, self.labels)
        self.assertEqual(none.derived_, [])
        self.assertTrue(np.isfinite(none.transform(self.new_frame)).all())

    def test_transform_before_fit_is_rejected(self):
        with self.assertRaises(ValueError):
            ThresholdPreprocessor().transform(self.frame)
