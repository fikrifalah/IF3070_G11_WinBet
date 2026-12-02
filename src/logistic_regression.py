from numbers import Integral
from pathlib import Path
import pickle

import numpy as np


def _as_matrix(X):
    """Mengubah X menjadi matriks float dua dimensi."""
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X harus berupa matriks dua dimensi")
    if not np.isfinite(matrix).all():
        raise ValueError("X tidak boleh berisi NaN atau nilai tak hingga")
    return matrix


def _sigmoid(z):
    """Fungsi sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    """Regresi logistik biner dengan mini-batch SGA atau Adam."""

    def __init__(
        self,
        learning_rate=0.01,
        n_epochs=100,
        batch_size=32,
        shuffle=True,
        tol=None,
        random_state=42,
        threshold=0.5,
        penalty=None,
        lam=0.0,
        l1_ratio=0.5,
        record_history=False,
        optimizer="sga",
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        """Menyimpan hyperparameter."""
        if optimizer not in ("sga", "adam"):
            raise ValueError('optimizer harus "sga" atau "adam"')
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1) or epsilon <= 0:
            raise ValueError("beta1 dan beta2 harus di antara 0 dan 1, epsilon harus positif")
        if penalty not in (None, "l1", "l2", "elasticnet"):
            raise ValueError('penalty harus None, "l1", "l2", atau "elasticnet"')
        if lam < 0:
            raise ValueError("lam harus non-negatif")
        if not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio harus berada di antara 0 dan 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate harus positif")
        if not isinstance(n_epochs, Integral) or n_epochs < 1:
            raise ValueError("n_epochs harus bilangan bulat positif")
        if batch_size is not None and (not isinstance(batch_size, Integral) or batch_size < 1):
            raise ValueError("batch_size harus None atau bilangan bulat positif")
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.tol = tol
        self.random_state = random_state
        self.threshold = threshold
        self.penalty = penalty
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.record_history = record_history
        self.optimizer = optimizer
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

    def fit(self, X, y):
        """Melatih model dengan mini-batch SGA atau Adam."""
        X = _as_matrix(X)
        y = np.asarray(y, dtype=float)
        if not X.shape[0] or not X.shape[1]:
            raise ValueError("Data latih harus berisi baris dan fitur")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y harus berisi satu label untuk setiap baris X")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y hanya boleh berisi 0 dan 1")

        rng = np.random.default_rng(self.random_state)
        n_samples = len(X)
        self.n_samples_ = n_samples
        batch_size = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        # inisialisasi bobot
        self.intercept_ = 0.0
        self.coef_ = np.zeros(X.shape[1])
        self.loss_history_ = []
        # state Adam
        self._adam_step = 0
        self._first_moment = np.zeros(X.shape[1] + 1)
        self._second_moment = np.zeros(X.shape[1] + 1)
        param_history = [np.r_[self.intercept_, self.coef_]]

        for _ in range(self.n_epochs):
            # shuffle data
            order = rng.permutation(n_samples) if self.shuffle else np.arange(n_samples)
            for start in range(0, n_samples, batch_size):
                rows = order[start:start + batch_size]
                self._step(X[rows], y[rows])
                if self.record_history:
                    param_history.append(np.r_[self.intercept_, self.coef_])
            self.loss_history_.append(self._loss(X, y))
            # early stopping
            if (
                self.tol is not None
                and len(self.loss_history_) > 1
                and abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.tol
            ):
                break

        self.param_history_ = np.array(param_history) if self.record_history else None
        return self

    def _probability(self, X):
        """Menghitung probabilitas kelas 1."""
        return _sigmoid(self.intercept_ + X @ self.coef_)

    def _penalty_strengths(self):
        """Menghitung kekuatan penalti L1 dan L2."""
        if self.penalty is None:
            return 0.0, 0.0
        # sumber: Zou & Hastie (2005)
        rho = {"l1": 1.0, "l2": 0.0, "elasticnet": self.l1_ratio}[self.penalty]
        scale = self.lam / self.n_samples_
        return scale * rho, scale * (1.0 - rho)

    def _adam(self, gradient):
        """Menghitung arah dan ukuran langkah Adam."""
        # sumber: Kingma & Ba (2015), Adam: A Method for Stochastic Optimization
        self._adam_step += 1
        self._first_moment = self.beta1 * self._first_moment + (1 - self.beta1) * gradient
        self._second_moment = self.beta2 * self._second_moment + (1 - self.beta2) * gradient ** 2
        first = self._first_moment / (1 - self.beta1 ** self._adam_step)
        second = self._second_moment / (1 - self.beta2 ** self._adam_step)
        return first, self.learning_rate / (np.sqrt(second) + self.epsilon)

    def _step(self, X, y):
        """Memperbarui bobot dan bias dari satu mini-batch."""
        error = y - self._probability(X)
        l1, l2 = self._penalty_strengths()
        # gradien
        coef_direction = X.T @ error / len(y) - l2 * self.coef_
        bias_direction = float(error.mean())
        coef_rate = bias_rate = self.learning_rate
        if self.optimizer == "adam":
            direction, rate = self._adam(np.r_[bias_direction, coef_direction])
            bias_direction, coef_direction = float(direction[0]), direction[1:]
            bias_rate, coef_rate = float(rate[0]), rate[1:]
        # update bobot
        self.coef_ += coef_rate * coef_direction
        if l1 > 0:
            # soft-thresholding
            # sumber: Parikh & Boyd (2014), Proximal Algorithms
            shrunk = np.abs(self.coef_) - coef_rate * l1
            self.coef_ = np.sign(self.coef_) * np.maximum(shrunk, 0.0)
        # update bias
        self.intercept_ += bias_rate * bias_direction

    def _loss(self, X, y):
        """Menghitung log-loss ditambah penalti."""
        p = np.clip(self._probability(X), 1e-15, 1 - 1e-15)
        l1, l2 = self._penalty_strengths()
        # penalti
        # sumber: Hastie, Tibshirani & Friedman (2009), The Elements of Statistical Learning
        penalty = l1 * np.abs(self.coef_).sum() + l2 / 2 * np.square(self.coef_).sum()
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + penalty)

    def predict_proba(self, X):
        """Mengembalikan probabilitas kelas 0 dan kelas 1."""
        if not hasattr(self, "coef_"):
            raise ValueError("Latih model sebelum memanggil predict_proba")
        X = _as_matrix(X)
        if X.shape[1] != len(self.coef_):
            raise ValueError("Jumlah fitur X harus sama dengan saat fit")
        p = self._probability(X)
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        """Memprediksi kelas dengan threshold."""
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def save(self, path):
        """Menyimpan model terlatih ke file pickle."""
        if not hasattr(self, "coef_"):
            raise ValueError("Latih model sebelum menyimpannya")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        """Memuat model dari file pickle yang tepercaya."""
        with Path(path).open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError("File tidak berisi LogisticRegression")
        return model
