import pickle
import numpy as np

def is_missing(value):
    return value is None or (isinstance(value, float) and value != value)

class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9, categorical=()):
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.categorical = list(categorical)

    def fit(self, X, y):
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        self.classes = np.unique(y)
        self.n_features = X.shape[1]
        self.numeric = [j for j in range(self.n_features) if j not in self.categorical]

        # P(v) = freq(v) / N
        class_count = np.array([np.sum(y == c) for c in self.classes], dtype=float)
        self.log_prior = np.log(class_count / class_count.sum())

        # P(ai = x | v) = (freq(x, v) + alpha) / (freq(v) + alpha * |V|)
        self.cat_values = []
        self.cat_log_prob = []
        self.cat_log_unseen = []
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

        if self.numeric:
            values = X[:, self.numeric].astype(float)
            self.mean = np.array([np.nanmean(values[y == c], axis=0) for c in self.classes])
            self.var = np.array([np.nanvar(values[y == c], axis=0) for c in self.classes])
            self.epsilon = self.var_smoothing * np.nanmax(np.nanvar(values, axis=0))
            self.var = self.var + self.epsilon
        return self

    def feature_log_likelihood(self, X):
        # log P(ai | v) untuk setiap baris, fitur, dan kelas; 0 jika ai kosong
        X = np.asarray(X, dtype=object)
        result = np.zeros((len(X), self.n_features, len(self.classes)))

        for j, index, table, unseen in zip(
            self.categorical, self.cat_values, self.cat_log_prob, self.cat_log_unseen
        ):
            for i, v in enumerate(X[:, j]):
                if is_missing(v):
                    continue
                k = index.get(v)
                result[i, j] = unseen if k is None else table[:, k]

        if self.numeric:
            values = X[:, self.numeric].astype(float)
            present = ~np.isnan(values)
            for c in range(len(self.classes)):
                log_pdf = -0.5 * (
                    np.log(2 * np.pi * self.var[c]) + (values - self.mean[c]) ** 2 / self.var[c]
                )
                result[:, self.numeric, c] = np.where(present, log_pdf, 0.0)
        return result

    def joint_log_likelihood(self, X):
        # log P(v) + Σ log P(ai | v) untuk setiap baris dan kelas
        return self.log_prior + self.feature_log_likelihood(X).sum(axis=1)

    def predict_proba(self, X):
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
