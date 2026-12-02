# Naive Bayes from scratch untuk fitur kategorikal dan numerik.
#
# Acuan salindia M09: P(v | a1..an) ∝ P(v) · Π P(ai | v)
# Tambahan di luar salindia (MATERI §9.1):
# - Laplace smoothing agar P(ai | v) tidak pernah 0
# - likelihood Gaussian untuk fitur numerik
# - perhitungan di ruang log agar perkalian banyak peluang kecil tidak underflow
# - nilai kosong (None/NaN) dilewati, baik saat fit maupun saat prediksi

import pickle

import numpy as np


def is_missing(value):
    return value is None or (isinstance(value, float) and value != value)


class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9, categorical=()):
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.categorical = list(categorical)  # indeks kolom yang diperlakukan sebagai kategori

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.n_features = X.shape[1]
        self.numeric = [j for j in range(self.n_features) if j not in self.categorical]

        # Prior P(v) = freq(v) / N
        class_count = np.array([np.sum(y == c) for c in self.classes], dtype=float)
        self.log_prior = np.log(class_count / class_count.sum())

        # Fitur kategori: P(ai = x | v) = (freq(x, v) + alpha) / (freq(v) + alpha * |V|)
        # freq(v) hanya menghitung baris yang nilainya tidak kosong.
        self.cat_values = []   # per fitur: {nilai: nomor kolom tabel}
        self.cat_log_prob = []  # per fitur: tabel log P(x | v), bentuk (kelas, nilai)
        self.cat_log_unseen = []  # per fitur: log P untuk nilai yang tidak muncul saat train
        for j in self.categorical:
            column = X[:, j]
            present = np.array([not is_missing(v) for v in column])
            values = list(dict.fromkeys(column[present].tolist()))
            index = {v: k for k, v in enumerate(values)}

            freq = np.zeros((len(self.classes), len(values)))
            for c, label in enumerate(self.classes):
                for v in column[present & (y == label)]:
                    freq[c, index[v]] += 1
            total = freq.sum(axis=1, keepdims=True) + self.alpha * len(values)

            self.cat_values.append(index)
            self.cat_log_prob.append(np.log((freq + self.alpha) / total))
            self.cat_log_unseen.append(np.log(self.alpha / total[:, 0]))

        # Fitur numerik: mean dan variansi per kelas dari nilai yang tidak kosong.
        if self.numeric:
            values = X[:, self.numeric].astype(float)
            self.mean = np.array([np.nanmean(values[y == c], axis=0) for c in self.classes])
            self.var = np.array([np.nanvar(values[y == c], axis=0) for c in self.classes])
            # Sama seperti GaussianNB scikit-learn: tambahkan porsi kecil dari variansi
            # terbesar agar variansi tidak nol dan pembagian tetap aman.
            self.epsilon = self.var_smoothing * np.nanmax(np.nanvar(values, axis=0))
            self.var = self.var + self.epsilon
        return self

    def joint_log_likelihood(self, X):
        # log P(v) + Σ log P(ai | v) untuk setiap baris dan setiap kelas
        X = np.asarray(X, dtype=object)
        jll = np.tile(self.log_prior, (len(X), 1))

        for j, index, table, unseen in zip(
            self.categorical, self.cat_values, self.cat_log_prob, self.cat_log_unseen
        ):
            for i, v in enumerate(X[:, j]):
                if is_missing(v):
                    continue
                k = index.get(v)
                jll[i] += unseen if k is None else table[:, k]

        if self.numeric:
            values = X[:, self.numeric].astype(float)
            present = ~np.isnan(values)
            for c in range(len(self.classes)):
                log_pdf = -0.5 * (
                    np.log(2 * np.pi * self.var[c]) + (values - self.mean[c]) ** 2 / self.var[c]
                )
                jll[:, c] += np.where(present, log_pdf, 0.0).sum(axis=1)
        return jll

    def predict_proba(self, X):
        # Normalisasi agar peluang tiap baris berjumlah 1 (log-sum-exp supaya stabil)
        jll = self.joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)
        prob = np.exp(jll)
        return prob / prob.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self.joint_log_likelihood(X), axis=1)]

    def save(self, path):
        with open(path, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):
        with open(path, "rb") as file:
            return pickle.load(file)
