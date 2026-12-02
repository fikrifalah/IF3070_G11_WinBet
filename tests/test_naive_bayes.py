import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from src.naive_bayes import NaiveBayes
from src.nb_preprocessing import NBPreprocessor

TENNIS = [
    ["sunny", "hot", "high", "false", "no"],
    ["sunny", "hot", "high", "true", "no"],
    ["overcast", "hot", "high", "false", "yes"],
    ["rainy", "mild", "high", "false", "yes"],
    ["rainy", "cool", "normal", "false", "yes"],
    ["rainy", "cool", "normal", "true", "no"],
    ["overcast", "cool", "normal", "true", "yes"],
    ["sunny", "mild", "high", "false", "no"],
    ["sunny", "cool", "normal", "false", "yes"],
    ["rainy", "mild", "normal", "false", "yes"],
    ["sunny", "mild", "normal", "true", "yes"],
    ["overcast", "mild", "high", "true", "yes"],
    ["overcast", "hot", "normal", "false", "yes"],
    ["rainy", "mild", "high", "true", "no"],
]
X_TENNIS = [row[:4] for row in TENNIS]
Y_TENNIS = [row[4] for row in TENNIS]
QUERY = [["sunny", "cool", "high", "true"]]


class NaiveBayesTests(unittest.TestCase):
    def test_play_tennis_matches_slide(self):
        model = NaiveBayes(alpha=1e-12, categorical=[0, 1, 2, 3]).fit(X_TENNIS, Y_TENNIS)
        score = np.exp(model.joint_log_likelihood(QUERY))[0]
        scores = dict(zip(model.classes, score))
        self.assertAlmostEqual(scores["yes"], 9 / 14 * 2 / 9 * 3 / 9 * 3 / 9 * 3 / 9, places=8)
        self.assertAlmostEqual(scores["no"], 5 / 14 * 3 / 5 * 1 / 5 * 4 / 5 * 3 / 5, places=8)
        self.assertEqual(model.predict(QUERY).tolist(), ["no"])

    def test_laplace_avoids_zero_probability(self):
        # P(overcast | no) = 0 tanpa smoothing
        model = NaiveBayes(alpha=1.0, categorical=[0, 1, 2, 3]).fit(X_TENNIS, Y_TENNIS)
        no = list(model.classes).index("no")
        overcast = model.cat_values[0]["overcast"]
        self.assertAlmostEqual(np.exp(model.cat_log_prob[0][no, overcast]), 1 / 8)

    def test_gaussian_matches_sklearn(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 1, (60, 3)), rng.normal(1.5, 2, (40, 3))])
        y = np.array([0] * 60 + [1] * 40)
        ours = NaiveBayes().fit(X, y).predict_proba(X)
        theirs = GaussianNB().fit(X, y).predict_proba(X)
        np.testing.assert_allclose(ours, theirs, atol=1e-6)

    def test_missing_value_is_skipped(self):
        model = NaiveBayes(categorical=[0, 1, 2, 3]).fit(X_TENNIS, Y_TENNIS)
        smaller = NaiveBayes(categorical=[0, 1, 2]).fit([r[:3] for r in X_TENNIS], Y_TENNIS)
        with_gap = model.predict_proba([["sunny", "cool", "high", None]])
        without = smaller.predict_proba([["sunny", "cool", "high"]])
        np.testing.assert_allclose(with_gap, without)

    def test_unseen_category_does_not_break(self):
        model = NaiveBayes(categorical=[0, 1, 2, 3]).fit(X_TENNIS, Y_TENNIS)
        prob = model.predict_proba([["foggy", "cool", "high", "true"]])
        self.assertAlmostEqual(prob.sum(), 1.0)

    def test_save_and_load(self):
        model = NaiveBayes(categorical=[0, 1, 2, 3]).fit(X_TENNIS, Y_TENNIS)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nb.pkl"
            model.save(path)
            restored = NaiveBayes.load(path)
        np.testing.assert_array_equal(restored.predict_proba(QUERY), model.predict_proba(QUERY))


class PreprocessorTests(unittest.TestCase):
    def frame(self, values):
        data = {"usia_domain": values, "lalu_lintas_web": values, "durasi_registrasi_domain": values}
        return pd.DataFrame(data)

    def test_sentinel_becomes_missing(self):
        prep = NBPreprocessor(mode="gaussian", max_levels=0).fit(self.frame([-1, 10, 20, 30]))
        X = prep.transform(self.frame([-1, 5, 5, 5])).astype(float)
        self.assertTrue(np.isnan(X[0]).all())

    def test_bins_are_learned_from_train_only(self):
        prep = NBPreprocessor(mode="binning", max_levels=0, n_bins=2).fit(self.frame([1, 2, 3, 4]))
        edges = prep.edges["usia_domain"].copy()
        prep.transform(self.frame([100, 200, 300, 400]))
        np.testing.assert_array_equal(prep.edges["usia_domain"], edges)
        self.assertEqual(len(prep.categorical_index()), 3)

    def test_correlated_feature_is_dropped(self):
        frame = self.frame([1, 2, 3, 4, 5])
        frame["acak"] = [5, 1, 4, 2, 3]
        prep = NBPreprocessor(max_levels=0, max_corr=0.9).fit(frame)
        self.assertEqual(prep.dropped, ["lalu_lintas_web", "durasi_registrasi_domain"])
        self.assertEqual(prep.transform(frame).shape, (5, 2))


if __name__ == "__main__":
    unittest.main()
