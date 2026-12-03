from dataclasses import dataclass
from math import isnan
from numbers import Integral, Real
from pathlib import Path
import pickle

import numpy as np


class _CARTUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Pickle dari struktur lama menyimpan nama modul sebelum dipindahkan.
        if module == "src.dtl":
            module = "src.dtl.dtl"
        elif module == "src.dtl_ranking":
            module = "src.dtl.dtl_ranking"
        return super().find_class(module, name)


@dataclass
class _Split:
    feature: int
    threshold: float | None
    left_categories: frozenset[int] | None
    missing_left: bool
    right_categories: frozenset[int] | None = None

    def goes_left(self, values):
        if self.left_categories is not None:
            if self.missing_left:
                return ~np.isin(values, tuple(self.right_categories))
            return np.isin(values, tuple(self.left_categories))
        return np.where(np.isnan(values), self.missing_left, values <= self.threshold)


@dataclass
class _Node:
    label: int
    split: _Split | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None
    positive_share: float | None = None


def _is_missing(value):
    return value is None or (isinstance(value, Real) and isnan(value))


def _as_matrix(features):
    matrix = np.asarray(features, dtype=object)
    if matrix.ndim != 2:
        raise ValueError("X harus berupa matriks dua dimensi")
    return matrix


class CARTClassifier:
    """Pohon Gini untuk klasifikasi biner dengan fitur numerik dan kategori."""

    def __init__(self, max_depth=12, categorical_features=(), min_samples_leaf=1):
        if not isinstance(max_depth, Integral) or max_depth < 0:
            raise ValueError("max_depth harus bilangan bulat non-negatif")
        if not isinstance(min_samples_leaf, Integral) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf harus bilangan bulat positif")
        self.max_depth = max_depth
        self.categorical_features = tuple(categorical_features)
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        """Latih model. Nilai kosong ditulis sebagai None atau NaN."""
        matrix = _as_matrix(X)
        labels = np.asarray(y, dtype=object)
        if not matrix.shape[0] or not matrix.shape[1]:
            raise ValueError("Data latih harus berisi baris dan fitur")
        if labels.ndim != 1 or len(labels) != len(matrix):
            raise ValueError("y harus berisi satu label untuk setiap baris X")
        if any(_is_missing(label) for label in labels):
            raise ValueError("Label latih tidak boleh kosong")
        classes, label_codes = np.unique(np.asarray(y), return_inverse=True)
        if len(classes) > 2:
            raise ValueError("CARTClassifier mendukung paling banyak dua kelas")
        for feature in self.categorical_features:
            if not isinstance(feature, Integral) or not 0 <= feature < matrix.shape[1]:
                raise ValueError("categorical_features harus berisi indeks kolom X")

        encoders = []
        for feature, column in enumerate(matrix.T):
            observed = [value for value in column if not _is_missing(value)]
            numeric = observed and all(isinstance(value, Real) for value in observed)
            if feature in self.categorical_features or not numeric:
                levels = dict.fromkeys(observed)
                encoders.append({level: code for code, level in enumerate(levels)})
            else:
                encoders.append(None)

        encoded = self._encode(matrix, encoders)
        root = self._grow_tree(encoded, label_codes, encoders, depth=0)
        self.classes_ = classes
        self._encoders = encoders
        self._root = root
        return self

    @staticmethod
    def _encode(matrix, encoders):
        encoded = np.empty(matrix.shape, dtype=float)
        for feature, (column, encoder) in enumerate(zip(matrix.T, encoders)):
            if encoder is None:
                values = [np.nan if _is_missing(value) else float(value) for value in column]
                if np.isinf(values).any():
                    raise ValueError("Fitur numerik harus bernilai hingga")
            else:
                values = [
                    np.nan if _is_missing(value) else encoder.get(value, np.nan)
                    for value in column
                ]
            encoded[:, feature] = values
        return encoded

    def _grow_tree(self, features, labels, encoders, depth):
        positive_count = int(labels.sum())
        node = _Node(label=int(2 * positive_count > len(labels)), positive_share=positive_count / len(labels))
        if positive_count in (0, len(labels)) or depth >= self.max_depth:
            return node

        split = self._find_split(features, labels, encoders, positive_count)
        if split is None:
            return node

        left = split.goes_left(features[:, split.feature])
        node.split = split
        node.left = self._grow_tree(features[left], labels[left], encoders, depth + 1)
        node.right = self._grow_tree(features[~left], labels[~left], encoders, depth + 1)
        return node

    def _find_split(self, features, labels, encoders, positive_count):
        best_score = np.inf
        best_split = None
        for feature, column in enumerate(features.T):
            present = ~np.isnan(column)
            values, known_labels = column[present], labels[present]
            if not len(values):
                continue

            if encoders[feature] is None:
                order = np.argsort(values)
                sorted_values = values[order]
                cuts = np.flatnonzero(sorted_values[1:] > sorted_values[:-1]) + 1
                left_size = np.r_[0, cuts]
                left_positive = np.r_[0, np.cumsum(known_labels[order])[cuts - 1]]
            else:
                categories, indices, counts = np.unique(
                    values.astype(int), return_inverse=True, return_counts=True
                )
                positives = np.bincount(indices, weights=known_labels, minlength=len(counts))
                # Urutkan kategori menurut proporsi positif agar seluruh partisi tidak perlu dicoba.
                # Lihat Au, JMLR (2018), https://jmlr.csail.mit.edu/papers/volume19/16-474/16-474.pdf
                order = np.argsort(positives / counts, kind="stable")
                categories = categories[order]
                left_size = np.r_[0, np.cumsum(counts[order])[:-1]]
                left_positive = np.r_[0, np.cumsum(positives[order])[:-1]]

            missing_size = len(labels) - len(values)
            missing_positive = positive_count - known_labels.sum()
            scores = self._split_scores(
                left_size, left_positive, missing_size, missing_positive, len(labels), positive_count
            )
            direction, cut = np.unravel_index(np.argmin(scores), scores.shape)
            if scores[direction, cut] >= best_score:
                continue
            best_score = scores[direction, cut]
            missing_left = bool(direction) if missing_size else 2 * left_size[cut] >= len(values)

            if encoders[feature] is not None:
                best_split = _Split(
                    feature, None, frozenset(categories[:cut]), missing_left,
                    frozenset(categories[cut:]),
                )
            else:
                # Kandidat pertama memisahkan nilai kosong dari semua nilai yang diketahui.
                threshold = -np.inf
                if cut:
                    index = cuts[cut - 1]
                    low, high = sorted_values[index - 1], sorted_values[index]
                    midpoint = low / 2 + high / 2
                    threshold = midpoint if low <= midpoint < high else low
                best_split = _Split(feature, threshold, None, missing_left)
        return best_split

    def _split_scores(self, size, positive, missing_size, missing_positive, total, total_positive):
        left_size = np.stack([size, size + missing_size])
        left_positive = np.stack([positive, positive + missing_positive])
        right_size = total - left_size
        right_positive = total_positive - left_positive
        minimum = getattr(self, "min_samples_leaf", 1)
        valid = (left_size >= minimum) & (right_size >= minimum)

        # Gini tiap anak dikali ukuran anak. Pembagi total sama untuk seluruh kandidat.
        left = np.divide(
            2 * left_positive * (left_size - left_positive),
            left_size,
            out=np.full(left_size.shape, np.inf),
            where=valid,
        )
        right = np.divide(
            2 * right_positive * (right_size - right_positive),
            right_size,
            out=np.full(right_size.shape, np.inf),
            where=valid,
        )
        return left + right

    def _predict_positive_share(self, X):
        matrix = _as_matrix(X)
        if not hasattr(self, "_root"):
            raise ValueError("Latih model sebelum memanggil predict")
        if matrix.shape[1] != len(self._encoders):
            raise ValueError("Jumlah fitur X harus sama dengan saat fit")

        encoded = self._encode(matrix, self._encoders)
        positive_share = np.empty(len(encoded), dtype=float)
        pending = [(self._root, np.arange(len(encoded)))]
        while pending:
            node, rows = pending.pop()
            if node.split is None:
                positive_share[rows] = node.label if node.positive_share is None else node.positive_share
            else:
                left = node.split.goes_left(encoded[rows, node.split.feature])
                pending.append((node.left, rows[left]))
                pending.append((node.right, rows[~left]))
        return positive_share

    def predict(self, X):
        positive_share = self._predict_positive_share(X)
        return self.classes_[(positive_share > 0.5).astype(int)]

    def predict_proba(self, X):
        """Kembalikan proporsi kelas di daun dengan urutan kolom classes_."""
        positive_share = self._predict_positive_share(X)
        if len(self.classes_) == 1:
            return np.ones((len(positive_share), 1))
        return np.column_stack((1.0 - positive_share, positive_share))

    def save(self, path):
        if not hasattr(self, "_root"):
            raise ValueError("Latih model sebelum menyimpannya")
        with Path(path).open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        """Muat model dari file pickle yang Anda percaya."""
        with Path(path).open("rb") as file:
            model = _CARTUnpickler(file).load()
        if not isinstance(model, cls):
            raise ValueError("File tidak berisi CARTClassifier")
        return model
