import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.dtl import CARTClassifier
from src.dtl_phishing import make_submission, read_features


NOMINAL_COLUMNS = {"laporan_statistik", "peringkat_halaman", "jumlah_www", "jumlah_subdomain"}
RIDGE = 0.1
OVERLAP_WIDTH = 0.65


def _scaler(values):
    scale = values.std(axis=0)
    keep = scale > 1e-10
    return keep, values[:, keep].mean(axis=0), scale[keep]


def _scale(values, scaler):
    keep, mean, scale = scaler
    return (values[:, keep] - mean) / scale


def _fisher_direction(values, labels, weights):
    classes = []
    for label in (0, 1):
        rows = values[labels == label]
        group_weights = weights[labels == label]
        mean = np.average(rows, axis=0, weights=group_weights)
        centered = rows - mean
        classes.append((mean, (centered * group_weights[:, None]).T @ centered))
    (negative, scatter_negative), (positive, scatter_positive) = classes
    covariance = (scatter_negative + scatter_positive) / weights.sum()
    covariance.flat[:: values.shape[1] + 1] += RIDGE
    return np.linalg.solve(covariance, positive - negative)


class _SplitProjection:
    """Pelajari fitur gabungan untuk split dari statistik partisi latih."""

    def fit(self, features, labels):
        self.columns = list(features.columns)
        self.index_google = self.columns.index("indeks_google")
        raw = self._values(features)
        observed = [column[~np.isnan(column)] for column in raw.T]
        levels = [np.unique(column) for column in observed]
        self.medians = np.array([np.median(column) if len(column) else 0.0 for column in observed])
        self.nominal = [
            (i, levels[i][1:]) for i, name in enumerate(self.columns)
            if name in NOMINAL_COLUMNS and len(levels[i]) > 1
        ]
        self.binary = [
            i for i, name in enumerate(self.columns)
            if name not in NOMINAL_COLUMNS and np.array_equal(levels[i], [0, 1])
        ]
        self.numeric = [
            i for i, name in enumerate(self.columns)
            if name not in NOMINAL_COLUMNS and i not in self.binary and len(levels[i]) > 1
        ]
        self.missing = [i for i in self.binary + self.numeric if np.isnan(raw[:, i]).any()]
        filled = np.where(np.isnan(raw), self.medians, raw)
        numeric = filled[:, self.numeric]
        zero_share = (numeric == 0).mean(axis=0)
        self.zero = (zero_share > 0.05) & (zero_share < 0.95)
        skew_numerator = ((numeric - numeric.mean(axis=0)) ** 3).mean(axis=0)
        self.log = (numeric.min(axis=0) >= 0) & (skew_numerator > numeric.std(axis=0) ** 3)
        self._log_counts(numeric)
        self.numeric_mean = numeric.mean(axis=0)
        self.numeric_scale = np.maximum(numeric.std(axis=0), 1e-8)

        self.hinges = []
        for i, column in enumerate(observed):
            if len(levels[i]) < 12:
                continue
            nonzero = column[column != 0]
            lower, upper = np.quantile(nonzero, [0.01, 0.99])
            if lower < upper:
                cuts = np.unique(np.quantile(nonzero, [0.15, 0.35, 0.65, 0.85]))
                self.hinges.append((i, np.median(nonzero), lower, upper, cuts))

        self.base_scaler = _scaler(self._base(raw))
        design = self._design(raw)
        self.design_scaler = _scaler(design)
        values = _scale(design, self.design_scaler)
        if not values.shape[1]:
            self.weights = np.empty(0)
            return self

        # Breiman dkk. (1984), Bab 5, membahas split CART dengan kombinasi fitur.
        # https://books.google.com/books?id=8k1DvQEACAAJ
        direction = _fisher_direction(values, labels, np.ones(len(values)))
        score = values @ direction
        midpoint = (np.median(score[labels == 0]) + np.median(score[labels == 1])) / 2
        spread = score.std() * OVERLAP_WIDTH
        # Satu kali estimasi ulang dengan bobot lebih besar di sekitar tumpang tindih kelas.
        if spread > 0:
            weights = 1 / (1 + ((score - midpoint) / spread) ** 2)
            direction = _fisher_direction(values, labels, weights)
        self.weights = direction
        return self

    def _values(self, features):
        if list(features.columns) != self.columns:
            raise ValueError("Kolom fitur harus sama dan berurutan seperti pada data latih")
        raw = features.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(raw).any():
            raise ValueError("Fitur numerik harus bernilai hingga")
        return raw

    def _log_counts(self, numeric):
        numeric[:, self.log] = np.log1p(np.maximum(numeric[:, self.log], 0))

    def _base(self, raw):
        missing = np.isnan(raw)
        filled = np.where(missing, self.medians, raw)
        numeric = filled[:, self.numeric]
        is_zero = numeric[:, self.zero] == 0
        self._log_counts(numeric)
        numeric = (numeric - self.numeric_mean) / self.numeric_scale
        categories = [raw[:, i, None] == levels for i, levels in self.nominal]
        return np.column_stack([missing[:, self.missing], filled[:, self.binary],
                                numeric, numeric ** 2, is_zero, *categories])

    def _design(self, raw):
        base = _scale(self._base(raw), self.base_scaler)
        # Sinyal URL dan halaman dapat berbeda antara situs terindeks dan belum terindeks.
        indexed = raw[:, self.index_google] == 1
        ramps = []
        for i, median, lower, upper, cuts in self.hinges:
            values = np.where(np.isnan(raw[:, i]), median, raw[:, i]).clip(lower, upper)
            ramps.append(np.maximum(0, values[:, None] - cuts))
        return np.column_stack([base, base * indexed[:, None], *ramps])

    def transform(self, features):
        return _scale(self._design(self._values(features)), self.design_scaler) @ self.weights


class ProjectedCART(CARTClassifier):
    """CART Gini dengan ambang pada satu gabungan fitur yang dipelajari saat fit."""

    def __init__(self):
        super().__init__(max_depth=10, min_samples_leaf=12)

    def fit(self, X, y):
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(X) or not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Data latih harus berisi satu label 0 atau 1 per baris dan kedua kelas")
        projection = _SplitProjection().fit(X, labels)
        scores = projection.transform(X)
        super().fit(scores[:, None], labels)
        self._pool_leaves(scores, labels)
        self._projection = projection
        return self

    def _pool_leaves(self, scores, labels):
        leaves = []

        def visit(node, rows):
            if node.split is None:
                leaves.append((len(rows), int(labels[rows].sum()), [node]))
                return
            left = node.split.goes_left(scores[rows])
            visit(node.left, rows[left])
            visit(node.right, rows[~left])

        visit(self._root, np.arange(len(scores)))
        blocks = []
        for leaf in leaves:
            blocks.append(leaf)
            # Gabungkan daun bersebelahan bila proporsinya melawan urutan proyeksi (PAVA).
            # de Leeuw dkk. (2009): https://www.jstatsoft.org/article/view/v032i05
            while len(blocks) > 1:
                n_left, k_left, left = blocks[-2]
                n_right, k_right, right = blocks[-1]
                if k_left * n_right <= k_right * n_left:
                    break
                blocks[-2:] = [(n_left + n_right, k_left + k_right, left + right)]
        for count, positives, nodes in blocks:
            for node in nodes:
                node.positive_share = positives / count
                node.label = int(2 * positives > count)

    def _predict_positive_share(self, X):
        if not hasattr(self, "_projection"):
            raise ValueError("Latih model sebelum memanggil predict")
        return super()._predict_positive_share(self._projection.transform(X)[:, None])


def run_ranking(data_dir, output_dir):
    """Uji konfigurasi tetap dan ekspor satu pohon yang dilatih pada data penuh."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    train, test, template = [
        pd.read_csv(data_dir / name, dtype={"id": str})
        for name in ("train.csv", "test.csv", "sample_submission.csv")
    ]
    if train["id"].isna().any() or not train["id"].is_unique or set(train["id"]) & set(test["id"]):
        raise ValueError("ID train harus unik dan terpisah dari test")
    X, X_test, y = read_features(train), read_features(test), train["target"].to_numpy()
    if not X.columns.equals(X_test.columns):
        raise ValueError("Urutan dan nama fitur train dan test harus sama")
    indexes = np.arange(len(y))

    def auc(fit, valid):
        model = ProjectedCART().fit(X.iloc[fit], y[fit])
        return roc_auc_score(y[valid], model.predict_proba(X.iloc[valid])[:, 1])

    fit, valid = train_test_split(indexes, test_size=0.2, random_state=42, stratify=y)
    scores = [{"split": "holdout_42", "roc_auc": auc(fit, valid)}]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=137)
    folds = [auc(fit, valid) for fit, valid in cv.split(X, y)]
    scores.extend({"split": f"fold_{i}", "roc_auc": score} for i, score in enumerate(folds, 1))
    scores.append({"split": "mean_5fold", "roc_auc": np.mean(folds)})
    metrics = pd.DataFrame(scores)

    model = ProjectedCART().fit(X, y)
    probabilities = model.predict_proba(X_test)[:, 1]
    submission = make_submission(test["id"], template, probabilities)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "cart_ranked.pkl"
    model.save(path)
    restored = ProjectedCART.load(path)
    np.testing.assert_array_equal(restored.predict_proba(X_test)[:, 1], probabilities)
    metrics.to_csv(output_dir / "ranking_metrics.csv", index=False)
    submission.to_csv(output_dir / "submission_cart_ranked.csv", index=False)
    return metrics


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluasi CART proyeksi dan ekspor kandidat Kaggle.")
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "DTL")
    args = parser.parse_args()
    print(run_ranking(args.data_dir, args.output_dir).to_string(index=False))


if __name__ == "__main__":
    from src.dtl_ranking import main as run_main

    run_main()
