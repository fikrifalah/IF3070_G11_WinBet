import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.dtl import CARTClassifier
from src.dtl.dtl_evaluation import compare_models


class CARTTests(unittest.TestCase):
    def test_numeric_threshold(self):
        model = CARTClassifier(max_depth=1).fit([[20], [30], [70], [80]], [0, 0, 1, 1])
        self.assertEqual(model.predict([[50], [51]]).tolist(), [0, 1])

    def test_minimum_leaf_counts_missing_rows_in_the_chosen_branch(self):
        X = [[0], [0], [10], [None]]
        model = CARTClassifier(max_depth=1, min_samples_leaf=2).fit(X, [0, 0, 1, 1])
        self.assertEqual(model.predict([[0], [10], [None]]).tolist(), [0, 1, 1])

    def test_minimum_leaf_prevents_splitting_off_one_training_row(self):
        model = CARTClassifier(max_depth=1, min_samples_leaf=3).fit([[0], [1], [2], [3]], [0, 0, 0, 1])
        np.testing.assert_array_equal(model.predict_proba([[0], [3]])[:, 1], [0.25, 0.25])

    def test_categorical_split_groups_multiple_values(self):
        model = CARTClassifier(max_depth=1).fit(
            [["a"], ["b"], ["c"], ["d"]], ["sah", "phishing", "phishing", "sah"]
        )
        self.assertEqual(
            model.predict([["a"], ["b"], ["c"], ["d"]]).tolist(),
            ["sah", "phishing", "phishing", "sah"],
        )

    def test_numeric_codes_can_be_declared_categorical(self):
        model = CARTClassifier(max_depth=1, categorical_features=(0,)).fit(
            [[1], [2], [3], [4]], [0, 1, 1, 0]
        )
        self.assertEqual(model.predict([[1], [2], [3], [4]]).tolist(), [0, 1, 1, 0])

    def test_numeric_missing_can_be_separated_from_constant_values(self):
        model = CARTClassifier(max_depth=1).fit([[25], [None], [25], [np.nan]], [0, 1, 0, 1])
        self.assertEqual(model.predict([[None], [25], [np.nan]]).tolist(), [1, 0, 1])

    def test_missing_and_unseen_categories_follow_the_learned_branch(self):
        model = CARTClassifier(max_depth=1).fit(
            [["a"], ["a"], ["b"], [None], [np.nan]], [0, 0, 1, 1, 1]
        )
        self.assertEqual(
            model.predict([["a"], ["b"], ["unseen"], [None]]).tolist(), [0, 1, 1, 1]
        )

    def test_category_absent_from_a_node_uses_its_fallback(self):
        model = CARTClassifier(max_depth=2).fit(
            [[0, "a"]] * 3 + [[0, "b"]] + [[1, "a"]] * 5 + [[1, "c"]],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        )
        self.assertEqual(model.predict([[0, "c"], [0, "b"], [1, "c"]]).tolist(), [0, 1, 1])

    def test_save_load_preserves_predictions_for_mixed_features(self):
        model = CARTClassifier().fit(
            [[20, "a"], [20, "b"], [70, "a"], [None, "b"]], [0, 1, 1, 1]
        )
        features = [[20, "a"], [20, "b"], [70, "a"], [None, "b"]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cart.pkl"
            model.save(path)
            loaded = CARTClassifier.load(path)
        self.assertEqual(loaded.predict(features).tolist(), [0, 1, 1, 1])

    def test_predict_proba_uses_leaf_frequency_in_class_order(self):
        X = [[0], [0], [0], [3], [3], [3]]
        model = CARTClassifier(max_depth=1).fit(X, [0, 0, 1, 0, 1, 1])
        np.testing.assert_allclose(model.predict_proba([[0], [3]]), [[2/3, 1/3], [1/3, 2/3]])

    def test_predict_proba_preserves_single_class_and_save_load(self):
        model = CARTClassifier().fit([[10], [20]], ["phishing", "phishing"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cart.pkl"
            model.save(path)
            loaded = CARTClassifier.load(path)
            np.testing.assert_array_equal(loaded.predict_proba([[None], [100]]), [[1.0], [1.0]])

    def test_single_class_training_produces_a_leaf(self):
        model = CARTClassifier().fit([[10], [20]], ["sah", "sah"])
        self.assertEqual(model.predict([[None], [99]]).tolist(), ["sah", "sah"])


    def test_missing_label_is_rejected_when_other_labels_are_strings(self):
        with self.assertRaises(ValueError):
            CARTClassifier().fit([[10], [20]], ["sah", np.nan])


class ComparisonTests(unittest.TestCase):
    def test_both_models_use_the_validation_set(self):
        train = pd.DataFrame({"length": [10, 12, 14, 60, 70, 80], "kind": ["a", "a", "b", "b", None, "a"]})
        valid = pd.DataFrame({"length": [15, 65, 75, 20], "kind": ["a", "unseen", None, "b"]})
        results = compare_models(train, [0, 0, 0, 1, 1, 1], valid, [0, 1, 1, 1])
        self.assertEqual(set(results), {"CART from scratch", "scikit-learn"})
        for result in results.values():
            self.assertAlmostEqual(result["accuracy"], 0.75)
            self.assertAlmostEqual(result["roc_auc"], 5/6)
            self.assertEqual(result["confusion_matrix"].tolist(), [[1, 0], [1, 2]])

    def test_comparison_preserves_category_values_with_different_types(self):
        train = pd.DataFrame({"category": [1, 1, "1", "1"]}, dtype=object)
        valid = pd.DataFrame({"category": ["1", 1]}, dtype=object)
        results = compare_models(train, [0, 0, 1, 1], valid, [1, 0])
        for result in results.values():
            self.assertEqual(result["accuracy"], 1.0)

class SubmissionTests(unittest.TestCase):
    def test_submission_matches_test_probabilities_to_template_ids(self):
        from src.dtl.dtl_phishing import make_submission

        test_ids = pd.Series(["0002", "0001"])
        template = pd.DataFrame({"id": ["0001", "0002"], "target": [0.5, 0.5]})
        submission = make_submission(test_ids, template, np.array([0.2, 0.8]))
        self.assertEqual(submission.to_dict("list"), {"id": ["0001", "0002"], "target": [0.8, 0.2]})

    def test_submission_rejects_different_ids_and_invalid_probabilities(self):
        from src.dtl.dtl_phishing import make_submission

        test_ids = pd.Series(["0001", "0002"])
        template = pd.DataFrame({"id": ["0001", "0003"], "target": [0.5, 0.5]})
        with self.assertRaises(ValueError):
            make_submission(test_ids, template, np.array([0.2, 0.8]))

        template["id"] = test_ids
        with self.assertRaises(ValueError):
            make_submission(test_ids, template, np.array([0.2, np.nan]))
