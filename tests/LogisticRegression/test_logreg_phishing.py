import unittest

import numpy as np
import pandas as pd

from src.LogisticRegression.logreg_phishing import Preprocessor, fit_pca


def _synthetic_frame(seed, rows=200):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "panjang_url": rng.normal(60, 15, rows),
        "jumlah_hyperlink": rng.exponential(80, rows).round() * rng.integers(0, 2, rows),
        "alamat_ip": rng.integers(0, 2, rows),
        "usia_domain": rng.integers(-1, 5000, rows),
        "durasi_registrasi_domain": rng.integers(-1, 900, rows),
        "laporan_statistik": rng.integers(0, 4, rows),
        "peringkat_halaman": rng.integers(0, 12, rows),
        "jumlah_www": rng.integers(0, 4, rows),
        "jumlah_subdomain": rng.integers(0, 5, rows),
    }).astype(float)
    frame.loc[::7, "usia_domain"] = -1
    frame.loc[::11, "panjang_url"] = np.nan
    frame.loc[::13, "peringkat_halaman"] = np.nan
    return frame


class PreprocessorTests(unittest.TestCase):
    def test_transform_has_no_nan_and_consistent_columns(self):
        fit_frame, new_frame = _synthetic_frame(0), _synthetic_frame(1, rows=50)
        for flags in (
            {},
            dict(log=False, zero_indicator=False, onehot=False, square=False),
            dict(onehot=False),
            dict(square=False),
        ):
            with self.subTest(flags=flags):
                preprocessor = Preprocessor(**flags).fit(fit_frame)
                fitted, new = preprocessor.transform(fit_frame), preprocessor.transform(new_frame)
                self.assertEqual(fitted.shape, (200, len(preprocessor.feature_names_)))
                self.assertEqual(new.shape, (50, len(preprocessor.feature_names_)))
                self.assertTrue(np.isfinite(fitted).all() and np.isfinite(new).all())
                np.testing.assert_allclose(fitted.mean(axis=0), 0.0, atol=1e-9)
                np.testing.assert_allclose(fitted.std(axis=0), 1.0)

    def test_statistics_come_only_from_fit_data(self):
        fit_frame, new_frame = _synthetic_frame(0), _synthetic_frame(1, rows=50)
        preprocessor = Preprocessor().fit(fit_frame)
        before = preprocessor.transform(fit_frame)
        preprocessor.transform(new_frame * 1000 + 5)
        np.testing.assert_array_equal(preprocessor.transform(fit_frame), before)
        np.testing.assert_array_equal(preprocessor.transform(fit_frame.iloc[:10]), before[:10])

    def test_missing_sentinel_is_imputed_with_fit_median(self):
        fit_frame = _synthetic_frame(0)
        preprocessor = Preprocessor(log=False, zero_indicator=False, onehot=False, square=False)
        preprocessor.fit(fit_frame)
        median = fit_frame.loc[fit_frame["usia_domain"] != -1, "usia_domain"].median()
        rows = fit_frame.iloc[:2].copy()
        rows["usia_domain"] = [-1, median]
        transformed = preprocessor.transform(rows)
        column = preprocessor.feature_names_.index("usia_domain")
        self.assertEqual(transformed[0, column], transformed[1, column])

    def test_unseen_category_is_encoded_as_all_zero(self):
        fit_frame = _synthetic_frame(0)
        preprocessor = Preprocessor().fit(fit_frame)
        rows = fit_frame.iloc[:2].copy()
        rows["peringkat_halaman"] = [99.0, 0.0]
        rows["laporan_statistik"] = [-5.0, 0.0]
        rows[["panjang_url", "jumlah_hyperlink", "alamat_ip"]] = [[50.0, 3.0, 1.0]] * 2
        rows[["usia_domain", "durasi_registrasi_domain"]] = [[100.0, 30.0]] * 2
        rows[["jumlah_www", "jumlah_subdomain"]] = [[1.0, 2.0]] * 2
        transformed = preprocessor.transform(rows)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_array_equal(transformed[0], transformed[1])

    def test_transform_before_fit_is_rejected(self):
        with self.assertRaises(ValueError):
            Preprocessor().transform(_synthetic_frame(0))


class PCATests(unittest.TestCase):
    def test_components_keep_requested_variance(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 6)) * np.array([10.0, 5.0, 2.0, 1.0, 0.5, 0.1])
        mean, components = fit_pca(X, variance=0.95)
        projected = (X - mean) @ components.T
        kept = projected.var(axis=0).sum() / X.var(axis=0).sum()
        self.assertGreaterEqual(kept, 0.95)
        self.assertLess(projected[:, :-1].var(axis=0).sum() / X.var(axis=0).sum(), 0.95)
        np.testing.assert_allclose(components @ components.T, np.eye(len(components)), atol=1e-12)
