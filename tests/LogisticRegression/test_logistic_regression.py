import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from src.LogisticRegression.logistic_regression import LogisticRegression


def _synthetic_data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 5))
    logit = -0.8 + X @ np.array([2.0, -1.5, 0.0, 0.0, 0.7])
    y = (rng.random(500) < 1 / (1 + np.exp(-logit))).astype(int)
    return (X - X.mean(axis=0)) / X.std(axis=0), y


class LogisticRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = _synthetic_data()

    def test_worked_example_matches_hand_calculation(self):
        model = LogisticRegression(
            learning_rate=0.1, n_epochs=1, batch_size=1, shuffle=False, record_history=True
        ).fit([[62, 58], [52, 41]], [1, 0])
        self.assertAlmostEqual(model.intercept_, -0.05)
        np.testing.assert_allclose(model.coef_, [-2.1, -1.2])
        np.testing.assert_allclose(
            model.param_history_, [[0, 0, 0], [0.05, 3.1, 2.9], [-0.05, -2.1, -1.2]], atol=1e-12
        )
        self.assertEqual(model.predict([[52, 41], [62, 58]]).tolist(), [0, 0])

    def test_predict_proba_has_two_columns_and_predict_follows_threshold(self):
        model = LogisticRegression(learning_rate=0.1, n_epochs=20).fit(self.X, self.y)
        probabilities = model.predict_proba(self.X)
        self.assertEqual(probabilities.shape, (500, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        for threshold in (0.5, 1 / 3):
            with self.subTest(threshold=threshold):
                model.threshold = threshold
                expected = (probabilities[:, 1] >= threshold).astype(int)
                self.assertEqual(model.predict(self.X).tolist(), expected.tolist())

    def test_elasticnet_limits_match_l1_and_l2(self):
        settings = dict(learning_rate=0.1, n_epochs=30, batch_size=32, lam=5.0)
        for penalty, l1_ratio in (("l1", 1.0), ("l2", 0.0)):
            with self.subTest(penalty=penalty):
                plain = LogisticRegression(penalty=penalty, **settings).fit(self.X, self.y)
                elastic = LogisticRegression(
                    penalty="elasticnet", l1_ratio=l1_ratio, **settings
                ).fit(self.X, self.y)
                np.testing.assert_array_equal(elastic.coef_, plain.coef_)
                self.assertEqual(elastic.intercept_, plain.intercept_)

    def test_huge_lam_zeroes_coefficients_and_keeps_intercept_at_log_odds(self):
        positive_share = self.y.mean()
        log_odds = np.log(positive_share / (1 - positive_share))
        for penalty in ("l1", "elasticnet"):
            with self.subTest(penalty=penalty):
                model = LogisticRegression(
                    penalty=penalty, lam=1e6, learning_rate=0.1, n_epochs=3000, batch_size=None
                ).fit(self.X, self.y)
                self.assertEqual(model.coef_.tolist(), [0.0] * 5)
                self.assertAlmostEqual(model.intercept_, log_odds, places=6)

    def test_l1_sets_some_coefficients_to_exact_zero(self):
        model = LogisticRegression(
            penalty="l1", lam=30.0, learning_rate=0.5, n_epochs=1000, batch_size=None
        ).fit(self.X, self.y)
        self.assertEqual(model.coef_[[2, 3]].tolist(), [0.0, 0.0])
        self.assertTrue(np.all(model.coef_[[0, 1]] != 0.0))

    def test_coefficients_match_sklearn_saga(self):
        lam = 10.0
        for penalty, l1_ratio in (("l1", None), ("l2", None), ("elasticnet", 0.5)):
            with self.subTest(penalty=penalty):
                model = LogisticRegression(
                    penalty=penalty, lam=lam, l1_ratio=0.5,
                    learning_rate=0.5, n_epochs=2000, batch_size=None,
                ).fit(self.X, self.y)
                reference = SklearnLogisticRegression(
                    solver="saga", C=1 / lam, penalty=penalty, l1_ratio=l1_ratio,
                    max_iter=100_000, tol=1e-10, random_state=42,
                ).fit(self.X, self.y)
                np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-6)
                self.assertAlmostEqual(model.intercept_, reference.intercept_[0], places=6)

    def test_same_random_state_gives_identical_weights(self):
        first = LogisticRegression(n_epochs=5, random_state=7).fit(self.X, self.y)
        second = LogisticRegression(n_epochs=5, random_state=7).fit(self.X, self.y)
        other = LogisticRegression(n_epochs=5, random_state=8).fit(self.X, self.y)
        np.testing.assert_array_equal(first.coef_, second.coef_)
        self.assertEqual(first.intercept_, second.intercept_)
        self.assertFalse(np.array_equal(first.coef_, other.coef_))

    def test_save_load_preserves_predict_proba(self):
        model = LogisticRegression(penalty="elasticnet", lam=5.0, n_epochs=10).fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "logreg.pkl"
            model.save(path)
            loaded = LogisticRegression.load(path)
        np.testing.assert_array_equal(loaded.predict_proba(self.X), model.predict_proba(self.X))

    def test_save_before_fit_and_load_of_other_object_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.pkl"
            with self.assertRaises(ValueError):
                LogisticRegression().save(path)
            with path.open("wb") as file:
                pickle.dump({"coef_": [1.0]}, file)
            with self.assertRaises(TypeError):
                LogisticRegression.load(path)

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            LogisticRegression(penalty="l3")
        with self.assertRaises(ValueError):
            LogisticRegression(penalty="l2", lam=-1.0)
        with self.assertRaises(ValueError):
            LogisticRegression().predict(self.X)
        with self.assertRaises(ValueError):
            LogisticRegression().fit(self.X, np.where(self.y == 1, 2, 0))


class AdamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = _synthetic_data()

    def test_unknown_optimizer_is_rejected(self):
        with self.assertRaises(ValueError):
            LogisticRegression(optimizer="momentum")

    def test_final_loss_is_not_above_sga(self):
        settings = dict(learning_rate=0.1, n_epochs=200, batch_size=None, lam=10.0)
        for penalty in (None, "l1", "l2"):
            with self.subTest(penalty=penalty):
                sga = LogisticRegression(penalty=penalty, **settings).fit(self.X, self.y)
                adam = LogisticRegression(
                    optimizer="adam", penalty=penalty, **settings
                ).fit(self.X, self.y)
                self.assertLessEqual(adam.loss_history_[-1], sga.loss_history_[-1])

    def test_coefficients_match_sklearn_saga(self):
        lam = 10.0
        for penalty, l1_ratio in (("l1", None), ("l2", None), ("elasticnet", 0.5)):
            with self.subTest(penalty=penalty):
                model = LogisticRegression(
                    optimizer="adam", penalty=penalty, lam=lam, l1_ratio=0.5,
                    learning_rate=0.1, n_epochs=500, batch_size=None,
                ).fit(self.X, self.y)
                reference = SklearnLogisticRegression(
                    solver="saga", C=1 / lam, penalty=penalty, l1_ratio=l1_ratio,
                    max_iter=100_000, tol=1e-10, random_state=42,
                ).fit(self.X, self.y)
                np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-6)
                self.assertAlmostEqual(model.intercept_, reference.intercept_[0], places=6)

    def test_elasticnet_limits_match_l1_and_l2(self):
        settings = dict(optimizer="adam", learning_rate=0.1, n_epochs=30, batch_size=32, lam=5.0)
        for penalty, l1_ratio in (("l1", 1.0), ("l2", 0.0)):
            with self.subTest(penalty=penalty):
                plain = LogisticRegression(penalty=penalty, **settings).fit(self.X, self.y)
                elastic = LogisticRegression(
                    penalty="elasticnet", l1_ratio=l1_ratio, **settings
                ).fit(self.X, self.y)
                np.testing.assert_array_equal(elastic.coef_, plain.coef_)
                self.assertEqual(elastic.intercept_, plain.intercept_)

    def test_huge_lam_zeroes_coefficients_and_keeps_intercept_at_log_odds(self):
        positive_share = self.y.mean()
        log_odds = np.log(positive_share / (1 - positive_share))
        model = LogisticRegression(
            optimizer="adam", penalty="l1", lam=1e6, learning_rate=0.1, n_epochs=500,
            batch_size=None,
        ).fit(self.X, self.y)
        self.assertEqual(model.coef_.tolist(), [0.0] * 5)
        self.assertAlmostEqual(model.intercept_, log_odds, places=6)

    def test_same_random_state_and_refit_give_identical_weights(self):
        first = LogisticRegression(optimizer="adam", n_epochs=5, random_state=7).fit(self.X, self.y)
        second = LogisticRegression(optimizer="adam", n_epochs=5, random_state=7).fit(self.X, self.y)
        other = LogisticRegression(optimizer="adam", n_epochs=5, random_state=8).fit(self.X, self.y)
        np.testing.assert_array_equal(first.coef_, second.coef_)
        self.assertEqual(first.intercept_, second.intercept_)
        self.assertFalse(np.array_equal(first.coef_, other.coef_))
        np.testing.assert_array_equal(second.fit(self.X, self.y).coef_, first.coef_)

    def test_save_load_preserves_predict_proba(self):
        model = LogisticRegression(
            optimizer="adam", penalty="elasticnet", lam=5.0, n_epochs=10
        ).fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models" / "logreg_adam.pkl"
            model.save(path)
            loaded = LogisticRegression.load(path)
        self.assertEqual(loaded.optimizer, "adam")
        np.testing.assert_array_equal(loaded.predict_proba(self.X), model.predict_proba(self.X))
