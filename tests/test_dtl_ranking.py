import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


class ProjectedCARTTests(unittest.TestCase):
    def test_probabilities_follow_the_projection_and_survive_save_load(self):
        from src.dtl.dtl_ranking import ProjectedCART

        values = np.arange(48, dtype=float)
        features = pd.DataFrame({
            "panjang_url": values + 20,
            "laporan_statistik": values % 3,
            "indeks_google": values % 2,
        })
        labels = (values >= 24).astype(int)
        features.loc[1, "panjang_url"] = np.nan
        model = ProjectedCART().fit(features, labels)
        new_data = pd.concat([
            features,
            pd.DataFrame({"panjang_url": [np.nan], "laporan_statistik": [9], "indeks_google": [1]}),
        ], ignore_index=True)
        scores = model._projection.transform(new_data)
        probabilities = model.predict_proba(new_data)
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue((np.diff(probabilities[np.argsort(scores), 1]) >= 0).all())
        self.assertGreater(probabilities[47, 1], probabilities[0, 1])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "cart.pkl"
            model.save(path)
            restored = ProjectedCART.load(path)
            np.testing.assert_array_equal(restored.predict_proba(new_data), probabilities)
