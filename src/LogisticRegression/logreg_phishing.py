import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.LogisticRegression.logistic_regression import LogisticRegression


SENTINEL_COLUMNS = ("usia_domain", "durasi_registrasi_domain")
CATEGORICAL_COLUMNS = ("laporan_statistik", "peringkat_halaman", "jumlah_www", "jumlah_subdomain")
LAMBDAS = (1.0, 3.0, 10.0, 30.0, 100.0)
L1_RATIOS = (0.25, 0.5, 0.75)
CANDIDATES = (
    [{"penalty": None, "lam": 0.0}]
    + [{"penalty": penalty, "lam": lam} for penalty in ("l2", "l1") for lam in LAMBDAS]
    + [
        {"penalty": "elasticnet", "lam": lam, "l1_ratio": ratio}
        for lam in LAMBDAS for ratio in L1_RATIOS
    ]
)
ABLATION_MODEL = {"penalty": "l2", "lam": 10.0}
ABLATIONS = (
    ("dasar", dict(log=False, zero_indicator=False, onehot=False, square=False)),
    ("+ log", dict(log=True, zero_indicator=False, onehot=False, square=False)),
    ("+ log + indikator nol", dict(log=True, zero_indicator=True, onehot=False, square=False)),
    ("+ log + indikator nol + one-hot", dict(log=True, zero_indicator=True, onehot=True, square=False)),
    ("+ kuadrat", dict()),
    ("+ kuadrat + PCA 95%", dict(pca=True)),
)


def _fit_scaler(matrix):
    """Menghitung rerata dan simpangan baku kolom yang tidak konstan."""
    deviation = matrix.std(ddof=0)
    deviation = deviation[deviation > 1e-12]
    return matrix[deviation.index].mean(), deviation


def _scale(matrix, scaler):
    """Menstandarisasi kolom dengan statistik tersimpan."""
    mean, deviation = scaler
    return (matrix[deviation.index] - mean) / deviation


class Preprocessor:
    """Preprocessing fitur phishing untuk regresi logistik."""

    def __init__(self, log=True, zero_indicator=True, onehot=True, square=True):
        """Menyimpan pilihan langkah preprocessing."""
        self.log = log
        self.zero_indicator = zero_indicator
        self.onehot = onehot
        self.square = square

    def _clean(self, frame):
        """Mengubah penanda nilai kosong menjadi NaN."""
        sentinels = {column: {-1: np.nan} for column in SENTINEL_COLUMNS if column in frame}
        return frame.astype(float).replace(sentinels)

    def fit(self, frame):
        """Mempelajari statistik preprocessing dari data fit."""
        features = self._clean(frame)
        # kelompok kolom
        categorical = [c for c in features.columns if self.onehot and c in CATEGORICAL_COLUMNS]
        binary = [
            c for c in features.columns
            if c not in categorical and features[c].dropna().isin((0, 1)).all()
        ]
        numeric = [c for c in features.columns if c not in categorical and c not in binary]
        values = features[numeric]
        zero_share = (values == 0).mean()
        self._numeric = numeric
        self._binary = binary
        self._log_columns = [
            c for c in numeric if self.log and values[c].min() >= 0 and values[c].skew() > 1
        ]
        self._zero_columns = [
            c for c in numeric if self.zero_indicator and 0.05 <= zero_share[c] <= 0.95
        ]
        # imputasi median
        self._medians = features.median()
        filled = features.fillna(self._medians)
        self._categories = {c: sorted(filled[c].unique()) for c in categorical}

        # standarisasi
        matrix = self._assemble(features)
        self._scalers = [_fit_scaler(matrix)]
        matrix = _scale(matrix, self._scalers[0])
        if self.square:
            matrix = self._add_squares(matrix)
            self._scalers.append(_fit_scaler(matrix))
            matrix = _scale(matrix, self._scalers[1])
        self.feature_names_ = list(matrix.columns)
        return self

    def _assemble(self, features):
        """Menyusun matriks fitur sebelum standarisasi."""
        filled = features.fillna(self._medians)
        numeric = filled[self._numeric].copy()
        # log1p
        numeric[self._log_columns] = np.log1p(numeric[self._log_columns].clip(lower=0))
        # one-hot
        onehot = pd.DataFrame(
            {
                f"{column}_{category:g}": (filled[column] == category).astype(float)
                for column, categories in self._categories.items()
                for category in categories[1:]
            },
            index=filled.index,
        )
        # indikator nol
        zero = (filled[self._zero_columns] == 0).astype(float).add_suffix("_nol")
        return pd.concat([numeric, filled[self._binary], onehot, zero], axis=1)

    def _add_squares(self, matrix):
        """Menambahkan kuadrat kolom numerik."""
        columns = [c for c in self._numeric if c in matrix.columns]
        return pd.concat([matrix, (matrix[columns] ** 2).add_suffix("_kuadrat")], axis=1)

    def transform(self, frame):
        """Mengubah data menjadi matriks fitur terstandarisasi."""
        if not hasattr(self, "feature_names_"):
            raise ValueError("Fit preprocessor sebelum memanggil transform")
        matrix = _scale(self._assemble(self._clean(frame)), self._scalers[0])
        if self.square:
            matrix = _scale(self._add_squares(matrix), self._scalers[1])
        return matrix.to_numpy()


def fit_pca(X, variance=0.95):
    """Menghitung rerata dan komponen PCA untuk proporsi varian tertentu."""
    # sumber: Jolliffe (2002), Principal Component Analysis
    mean = X.mean(axis=0)
    _, singular_values, components = np.linalg.svd(X - mean, full_matrices=False)
    explained = np.cumsum(singular_values ** 2) / np.sum(singular_values ** 2)
    count = int(np.searchsorted(explained, variance)) + 1
    return mean, components[:count]


def build_matrices(fit_frame, frames, pca=False, **flags):
    """Membuat matriks fitur dengan statistik dari data fit."""
    preprocessor = Preprocessor(**flags).fit(fit_frame)
    matrices = [preprocessor.transform(frame) for frame in (fit_frame, *frames)]
    if pca:
        mean, components = fit_pca(matrices[0])
        matrices = [(matrix - mean) @ components.T for matrix in matrices]
    return matrices


def read_features(frame):
    """Mengambil kolom fitur."""
    return frame.drop(columns=["id", "target"], errors="ignore")


def new_model(penalty=None, lam=0.0, l1_ratio=0.5):
    """Membuat model dengan konfigurasi training eksperimen."""
    return LogisticRegression(
        batch_size=None, learning_rate=1.0, n_epochs=500, random_state=42,
        penalty=penalty, lam=lam, l1_ratio=l1_ratio,
    )


def make_folds(features, labels, **options):
    """Membuat matriks fitur tiap fold CV."""
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    folds = []
    for fit_rows, valid_rows in splitter.split(features, labels):
        X_fit, X_valid = build_matrices(
            features.iloc[fit_rows], [features.iloc[valid_rows]], **options
        )
        folds.append(
            (X_fit, labels.iloc[fit_rows].to_numpy(), X_valid, labels.iloc[valid_rows].to_numpy())
        )
    return folds


def cross_validate(folds, params):
    """Menghitung ROC AUC dan jumlah koefisien nol tiap fold."""
    scores, zeros = [], []
    for X_fit, y_fit, X_valid, y_valid in folds:
        model = new_model(**params).fit(X_fit, y_fit)
        scores.append(roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1]))
        zeros.append(int(np.sum(model.coef_ == 0)))
    return scores, zeros


def tune(folds):
    """Mencoba semua kandidat regularisasi dengan CV."""
    rows = []
    for params in CANDIDATES:
        scores, zeros = cross_validate(folds, params)
        rows.append({
            **params,
            "mean_roc_auc": np.mean(scores),
            "std_roc_auc": np.std(scores),
            "mean_zero_coefficients": np.mean(zeros),
        })
    columns = ["penalty", "lam", "l1_ratio", "mean_roc_auc", "std_roc_auc", "mean_zero_coefficients"]
    results = pd.DataFrame(rows, columns=columns)
    results["penalty"] = results["penalty"].fillna("none")
    return results


def evaluate(labels, probabilities, coefficients):
    """Menghitung metrik holdout untuk kelas phishing."""
    predictions = (probabilities >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[1], zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision[0],
        "recall": recall[0],
        "f1": f1[0],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "zero_coefficients": int(np.sum(coefficients == 0)),
    }


def compare_models(X_fit, y_fit, X_valid, y_valid, best_rows):
    """Membandingkan model from scratch dan scikit-learn di holdout."""
    rows = []
    for index, row in best_rows.iterrows():
        params = CANDIDATES[index]
        config = {"penalty": row["penalty"], "lam": row["lam"], "l1_ratio": row["l1_ratio"]}
        custom = new_model(**params).fit(X_fit, y_fit)
        baseline = SklearnLogisticRegression(
            solver="saga", penalty=params["penalty"],
            C=1 / params["lam"] if params["penalty"] else 1.0,
            l1_ratio=params.get("l1_ratio"), max_iter=10_000, random_state=42,
        ).fit(X_fit, y_fit)
        rows.append({
            "model": "from scratch", **config,
            **evaluate(y_valid, custom.predict_proba(X_valid)[:, 1], custom.coef_),
        })
        rows.append({
            "model": "scikit-learn", **config,
            **evaluate(y_valid, baseline.predict_proba(X_valid)[:, 1], baseline.coef_[0]),
            "max_coef_diff": np.abs(baseline.coef_[0] - custom.coef_).max(),
        })
    return pd.DataFrame(rows)


def run_ablation(X_train, y_train, X_valid, y_valid):
    """Mengukur pengaruh tiap langkah preprocessing."""
    rows = []
    for name, options in ABLATIONS:
        scores, _ = cross_validate(make_folds(X_train, y_train, **options), ABLATION_MODEL)
        fit_matrix, valid_matrix = build_matrices(X_train, [X_valid], **options)
        model = new_model(**ABLATION_MODEL).fit(fit_matrix, y_train)
        rows.append({
            "preprocessing": name,
            "n_features": fit_matrix.shape[1],
            "cv_roc_auc": np.mean(scores),
            "holdout_roc_auc": roc_auc_score(y_valid, model.predict_proba(valid_matrix)[:, 1]),
        })
    return pd.DataFrame(rows)


def make_submission(test_ids, template, probabilities):
    """Menyusun submission sesuai urutan ID template."""
    if (
        list(template.columns) != ["id", "target"]
        or test_ids.isna().any()
        or template["id"].isna().any()
        or not test_ids.is_unique
        or not template["id"].is_unique
        or set(test_ids) != set(template["id"])
    ):
        raise ValueError("Setiap ID test harus muncul tepat sekali pada template")
    probabilities = np.asarray(probabilities, dtype=float)
    if (
        probabilities.shape != (len(test_ids),)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Tiap ID test harus memiliki satu probabilitas antara 0 dan 1")
    by_id = pd.Series(probabilities, index=test_ids)
    return template.assign(target=template["id"].map(by_id))


def run_experiment(data_dir, output_dir):
    """Menjalankan tuning, evaluasi, ablation, dan pembuatan submission."""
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
    # tuning
    cv_results = tune(make_folds(X_train, y_train))
    best_rows = cv_results.loc[cv_results.groupby("penalty", sort=False)["mean_roc_auc"].idxmax()]
    best = CANDIDATES[cv_results["mean_roc_auc"].idxmax()]
    # evaluasi holdout
    fit_matrix, valid_matrix = build_matrices(X_train, [X_valid])
    metrics = compare_models(fit_matrix, y_train, valid_matrix, y_valid, best_rows)
    ablation = run_ablation(X_train, y_train, X_valid, y_valid)

    # model final
    preprocessor = Preprocessor().fit(features)
    model = new_model(**best).fit(preprocessor.transform(features), labels)
    probabilities = model.predict_proba(preprocessor.transform(test_features))[:, 1]
    submission = make_submission(test["id"], template, probabilities)

    output_dir.mkdir(parents=True, exist_ok=True)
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
    cv_results.to_csv(output_dir / "cv_results.csv", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    ablation.to_csv(output_dir / "ablation.csv", index=False)
    submission.to_csv(output_dir / "submission.csv", index=False)
    return best, cv_results, metrics, ablation


def main():
    """Menjalankan eksperimen dari command line."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Evaluasi dan buat kandidat submission Logistic Regression phishing."
    )
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "Logistic Regression")
    args = parser.parse_args()
    best, cv_results, metrics, ablation = run_experiment(args.data_dir, args.output_dir)
    print(cv_results.sort_values("mean_roc_auc", ascending=False).head(10).to_string(index=False))
    print(f"Konfigurasi terpilih: {best}")
    print(metrics.to_string(index=False))
    print(ablation.to_string(index=False))
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    from src.LogisticRegression.logreg_phishing import main as run_main

    run_main()
