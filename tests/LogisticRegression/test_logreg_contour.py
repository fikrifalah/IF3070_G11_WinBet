import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.LogisticRegression.logreg_contour import RUNS, log_loss, loss_surface, make_video, trajectory


def _synthetic_data(rows=60):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 12, rows).astype(float)
    y = (rng.random(rows) < 1 / (1 + np.exp(-(0.4 * x - 1.5)))).astype(float)
    return x, y


class ContourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = _synthetic_data()

    def test_log_loss_at_origin_is_ln_two(self):
        self.assertAlmostEqual(float(log_loss(self.x, self.y, 0.0, 0.0)), np.log(2))

    def test_trajectory_has_one_row_per_step_and_starts_at_origin(self):
        for name, params in RUNS.items():
            with self.subTest(name=name):
                path = trajectory(self.x, self.y, 5, **params)
                self.assertEqual(path.shape, (6, 2))
                self.assertEqual(path[0].tolist(), [0.0, 0.0])
                self.assertTrue(np.isfinite(path).all())

    def test_loss_surface_grid_contains_every_trajectory_point(self):
        paths = [trajectory(self.x, self.y, 5, **params) for params in RUNS.values()]
        theta0, theta1, surface = loss_surface(self.x, self.y, paths, size=20)
        points = np.vstack(paths)
        self.assertEqual(surface.shape, (20, 20))
        self.assertLessEqual(theta0.min(), points[:, 0].min())
        self.assertGreaterEqual(theta0.max(), points[:, 0].max())
        self.assertLessEqual(theta1.min(), points[:, 1].min())
        self.assertGreaterEqual(theta1.max(), points[:, 1].max())
        self.assertAlmostEqual(
            surface[3, 7], float(log_loss(self.x, self.y, theta0[7], theta1[3]))
        )

    def test_make_video_writes_mp4_and_png(self):
        with tempfile.TemporaryDirectory() as directory:
            results = make_video(self.x, self.y, directory, n_steps=5, fps=5)
            for name in ("kontur_loss.mp4", "kontur_loss.png"):
                self.assertGreater((Path(directory) / name).stat().st_size, 0)
        self.assertEqual(list(results.columns), ["lintasan", "theta0", "theta1", "log_loss"])
        self.assertEqual(results["lintasan"].tolist(), list(RUNS))
