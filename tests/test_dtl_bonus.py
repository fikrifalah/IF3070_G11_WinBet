from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.dtl import CARTClassifier
from src.dtl.dtl_bonus import evaluate_thresholds, plot_tree, prune_cart


class DTLBonusTests(unittest.TestCase):
    def setUp(self):
        self.features = np.arange(8).reshape(-1, 1)
        self.labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        self.tree = CARTClassifier(max_depth=3).fit(self.features, self.labels)

    def test_top_n_counts_splits_and_keeps_png_image(self):
        with TemporaryDirectory() as directory:
            image = Path(directory) / "tree.png"
            self.assertEqual(plot_tree(self.tree, ["nilai"], 1, image), 1)
            self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(plot_tree(self.tree, ["nilai"], 2, image), 2)
            self.assertEqual(plot_tree(self.tree, ["nilai"], 10, image), 3)
            with self.assertRaises(ValueError):
                plot_tree(self.tree, ["nilai"], 0, image)

    def test_pruning_keeps_probabilities_from_the_collapsed_node(self):
        unpruned = prune_cart(self.tree, self.features, 0)
        pruned = prune_cart(self.tree, self.features, 1)
        np.testing.assert_array_equal(unpruned.predict(self.features), self.labels)
        np.testing.assert_array_equal(pruned.predict_proba(self.features)[:, 1], 0.5)
        np.testing.assert_array_equal(self.tree.predict(self.features), self.labels)

    def test_lower_threshold_changes_false_negatives_and_false_positives(self):
        results = evaluate_thresholds(np.array([0, 1, 1, 0]), np.array([0.49, 0.35, 0.60, 0.20]))
        self.assertEqual(list(results["false_negative"]), [1, 0])
        self.assertEqual(list(results["false_positive"]), [0, 1])
        self.assertEqual(list(results["cost"]), [2, 1])
