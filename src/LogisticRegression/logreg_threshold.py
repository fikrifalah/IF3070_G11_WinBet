import argparse
from itertools import combinations
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.LogisticRegression.logistic_regression import LogisticRegression
from src.LogisticRegression.logreg_phishing import SENTINEL_COLUMNS, evaluate, make_submission, read_features


LAMBDAS = (10.0, 30.0, 100.0)
OPERATIONS = {
    "jumlah": lambda a, b: a + b,
    "selisih": lambda a, b: a - b,
    "kali": lambda a, b: a * b,
    "rasio": lambda a, b: a / (np.abs(b) + 1),
    "rasio_balik": lambda a, b: b / (np.abs(a) + 1),
}


def ambang(values, count):
    """Menghitung ambang dari titik tengah nilai unik atau dari kuantil."""
    unique = np.unique(values)
    if len(unique) <= count + 1:
        return (unique[:-1] + unique[1:]) / 2
    cuts = np.unique(np.quantile(values, np.linspace(0, 1, count + 2)[1:-1]))
    return cuts[cuts < unique[-1]]


def new_model(lam):
    """Membuat model Adam dengan penalti L2."""
    return LogisticRegression(
        optimizer="adam", batch_size=None, learning_rate=0.03, n_epochs=300,
        penalty="l2", lam=lam, random_state=42,
    )


def score_candidate(values, residual, count, smoothing):
    """Menghitung skor kandidat dari jumlah residual tiap bin."""
    # sumber: Lou, Caruana, Gehrke & Hooker (2013), Accurate Intelligible Models with Pairwise Interactions
    thresholds = ambang(values, count)
    if not len(thresholds):
        return 0.0
    bins = np.searchsorted(thresholds, values, side="left")
    sums = np.bincount(bins, weights=residual)
    counts = np.bincount(bins)
    return float(np.sum(sums ** 2 / (counts + smoothing)))


def _candidates(values, unique_counts):
    """Menghasilkan kandidat fitur turunan dari tiap pasangan kolom."""
    usable = [column for column, count in enumerate(unique_counts) if count > 1]
    for first, second in combinations(usable, 2):
        for name, operation in OPERATIONS.items():
            if name in ("jumlah", "selisih") and min(unique_counts[first], unique_counts[second]) <= 2:
                continue
            yield first, second, name, operation(values[:, first], values[:, second])


class ThresholdPreprocessor:
    """Preprocessing fitur phishing dengan encoding ambang kumulatif."""

    def __init__(
        self, n_thresholds=32, n_derived=100, derived_thresholds=16, smoothing=20.0,
        screening_lam=10.0,
    ):
        """Menyimpan pengaturan preprocessing."""
        self.n_thresholds = n_thresholds
        self.n_derived = n_derived
        self.derived_thresholds = derived_thresholds
        self.smoothing = smoothing
        self.screening_lam = screening_lam

    def _clean(self, frame):
        """Mengubah penanda nilai kosong menjadi NaN."""
        sentinels = {column: {-1: np.nan} for column in SENTINEL_COLUMNS if column in frame}
        return frame.astype(float).replace(sentinels)

    def fit(self, frame, labels):
        """Mempelajari ambang, fitur turunan, dan rerata kolom dari data fit."""
        features = self._clean(frame)
        labels = np.asarray(labels, dtype=float)
        self._columns = list(features.columns)
        # imputasi median
        self._medians = features.median()
        missing = features.isna()
        values = features.fillna(self._medians).to_numpy()
        # ambang fitur utama
        self._thresholds = [
            ambang(features[column].dropna().to_numpy(), self.n_thresholds)
            for column in self._columns
        ]
        self._nan_columns = [column for column in self._columns if missing[column].mean() > 0.005]
        main = self._main(missing, values)
        # model penyaring
        centered = main - main.mean(axis=0)
        screening = new_model(self.screening_lam).fit(centered, labels)
        residual = labels - screening.predict_proba(centered)[:, 1]
        # fitur turunan
        self._select(values, residual)
        matrix = np.hstack([main, self._derive(values)])
        # buang kolom konstan
        self._keep = matrix.min(axis=0) < matrix.max(axis=0)
        self._means = matrix[:, self._keep].mean(axis=0)
        self.feature_names_ = [name for name, keep in zip(self._names(), self._keep) if keep]
        return self

    def _select(self, values, residual):
        """Memilih kandidat fitur turunan dengan skor tertinggi."""
        unique_counts = [len(np.unique(column)) for column in values.T]
        candidates = [
            (first, second, name, score_candidate(
                vector, residual, self.derived_thresholds, self.smoothing
            ))
            for first, second, name, vector in _candidates(values, unique_counts)
        ]
        order = np.argsort([-score for *_, score in candidates], kind="stable")
        self._derived, self.derived_ = [], []
        for index in order[:self.n_derived]:
            first, second, name, score = candidates[index]
            vector = OPERATIONS[name](values[:, first], values[:, second])
            thresholds = ambang(vector, self.derived_thresholds)
            if len(thresholds):
                self._derived.append((first, second, name, thresholds))
                self.derived_.append({
                    "first_column": self._columns[first],
                    "second_column": self._columns[second],
                    "operation": name,
                    "score": score,
                })

    def _main(self, missing, values):
        """Menyusun fitur ambang dan indikator nilai kosong."""
        blocks = [
            values[:, [column]] > thresholds for column, thresholds in enumerate(self._thresholds)
        ]
        blocks.append(missing[self._nan_columns].to_numpy())
        return np.hstack(blocks).astype(float)

    def _derive(self, values):
        """Menyusun fitur ambang dari fitur turunan terpilih."""
        blocks = [np.empty((len(values), 0))] + [
            OPERATIONS[name](values[:, first], values[:, second])[:, None] > thresholds
            for first, second, name, thresholds in self._derived
        ]
        return np.hstack(blocks).astype(float)

    def _names(self):
        """Menyusun nama semua fitur sebelum kolom konstan dibuang."""
        names = [
            f"{column} > {threshold:g}"
            for column, thresholds in zip(self._columns, self._thresholds)
            for threshold in thresholds
        ]
        names += [f"{column}_kosong" for column in self._nan_columns]
        names += [
            f"{self._columns[first]} {name} {self._columns[second]} > {threshold:g}"
            for first, second, name, thresholds in self._derived
            for threshold in thresholds
        ]
        return names

    def transform(self, frame):
        """Mengubah data menjadi matriks fitur ambang yang dikurangi rerata."""
        if not hasattr(self, "feature_names_"):
            raise ValueError("Fit preprocessor sebelum memanggil transform")
        features = self._clean(frame[self._columns])
        values = features.fillna(self._medians).to_numpy()
        matrix = np.hstack([self._main(features.isna(), values), self._derive(values)])
        return matrix[:, self._keep] - self._means


def report(message, start):
    """Mencetak kemajuan beserta waktu berjalan."""
    print(f"[{time.perf_counter() - start:7.1f} dtk] {message}", flush=True)


def cross_validate(features, labels, start):
    """Menghitung ROC AUC tiap lam dengan CV 3 fold."""
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = {lam: [] for lam in LAMBDAS}
    for fold, (fit_rows, valid_rows) in enumerate(splitter.split(features, labels), 1):
        y_fit, y_valid = labels.iloc[fit_rows].to_numpy(), labels.iloc[valid_rows].to_numpy()
        preprocessor = ThresholdPreprocessor().fit(features.iloc[fit_rows], y_fit)
        X_fit = preprocessor.transform(features.iloc[fit_rows])
        X_valid = preprocessor.transform(features.iloc[valid_rows])
        report(f"CV fold {fold}: preprocessor selesai, {X_fit.shape[1]} fitur", start)
        for lam in LAMBDAS:
            model = new_model(lam).fit(X_fit, y_fit)
            scores[lam].append(roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1]))
            report(f"CV fold {fold}: lam={lam:g}, ROC AUC {scores[lam][-1]:.6f}", start)
    return pd.DataFrame([
        {"lam": lam, "mean_roc_auc": np.mean(values), "std_roc_auc": np.std(values)}
        for lam, values in scores.items()
    ])


def compare_models(X_fit, y_fit, X_valid, y_valid, lam):
    """Membandingkan model from scratch dan scikit-learn di holdout."""
    custom = new_model(lam).fit(X_fit, y_fit)
    baseline = SklearnLogisticRegression(C=1 / lam, max_iter=5000, tol=1e-8).fit(X_fit, y_fit)
    custom_probabilities = custom.predict_proba(X_valid)[:, 1]
    baseline_probabilities = baseline.predict_proba(X_valid)[:, 1]
    shared = {"lam": lam, "n_features": X_fit.shape[1]}
    return pd.DataFrame([
        {"model": "from scratch", **shared, **evaluate(y_valid, custom_probabilities, custom.coef_)},
        {
            "model": "scikit-learn", **shared,
            **evaluate(y_valid, baseline_probabilities, baseline.coef_[0]),
            "max_probability_diff": np.abs(baseline_probabilities - custom_probabilities).max(),
        },
    ])


def run_experiment(data_dir, output_dir):
    """Menjalankan CV, evaluasi holdout, dan pembuatan submission."""
    start = time.perf_counter()
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    train, test, template = [
        pd.read_csv(data_dir / file, dtype={"id": str})
        for file in ("train.csv", "test.csv", "sample_submission.csv")
    ]
    labels = train["target"]
    if labels.isna().any() or set(labels) != {0, 1}:
        raise ValueError("Label train harus berisi dua kelas, 0 dan 1")
    if train["id"].isna().any() or not train["id"].is_unique or set(train["id"]) & set(test["id"]):
        raise ValueError("ID train harus unik dan terpisah dari test")
    features, test_features = read_features(train), read_features(test)
    if not features.columns.equals(test_features.columns):
        raise ValueError("Urutan dan nama fitur train dan test harus sama")

    X_train, X_valid, y_train, y_valid = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    # tuning
    cv_results = cross_validate(X_train, y_train, start)
    cv_results.to_csv(output_dir / "cv_results.csv", index=False)
    best = float(cv_results.loc[cv_results["mean_roc_auc"].idxmax(), "lam"])
    report(f"CV selesai, lam terbaik {best:g}", start)
    # evaluasi holdout
    preprocessor = ThresholdPreprocessor().fit(X_train, y_train)
    metrics = compare_models(
        preprocessor.transform(X_train), y_train.to_numpy(),
        preprocessor.transform(X_valid), y_valid.to_numpy(), best,
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    report("Evaluasi holdout selesai", start)

    # model final
    preprocessor = ThresholdPreprocessor().fit(features, labels)
    model = new_model(best).fit(preprocessor.transform(features), labels)
    probabilities = model.predict_proba(preprocessor.transform(test_features))[:, 1]
    submission = make_submission(test["id"], template, probabilities)
    report(f"Model final selesai, {len(preprocessor.feature_names_)} fitur", start)

    model_path, preprocessor_path = output_dir / "logreg.pkl", output_dir / "preprocessor.pkl"
    model.save(model_path)
    with preprocessor_path.open("wb") as file:
        pickle.dump(preprocessor, file, protocol=pickle.HIGHEST_PROTOCOL)
    # muat ulang
    restored_model = LogisticRegression.load(model_path)
    with preprocessor_path.open("rb") as file:
        restored_preprocessor = pickle.load(file)
    restored = restored_model.predict_proba(restored_preprocessor.transform(test_features))[:, 1]
    np.testing.assert_array_equal(restored, probabilities)
    derived = pd.DataFrame(preprocessor.derived_)
    derived.to_csv(output_dir / "derived_features.csv", index=False)
    submission.to_csv(output_dir / "submission.csv", index=False)
    report("Submission dan model tersimpan", start)
    return best, cv_results, metrics, derived


def main():
    """Menjalankan eksperimen dari command line."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Evaluasi dan buat submission Logistic Regression dengan encoding ambang."
    )
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "Logistic Regression" / "threshold")
    args = parser.parse_args()
    best, cv_results, metrics, derived = run_experiment(args.data_dir, args.output_dir)
    print(cv_results.to_string(index=False))
    print(f"lam terpilih: {best:g}")
    print(metrics.to_string(index=False))
    print(derived.head(10).to_string(index=False))
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    from src.LogisticRegression.logreg_threshold import main as run_main

    run_main()
