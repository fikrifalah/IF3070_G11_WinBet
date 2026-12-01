import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src.dtl import CARTClassifier


def compare_models(X_train, y_train, X_valid, y_valid, categorical_columns=(), max_depth=12):
    """Bandingkan kedua model pada split validasi yang sama."""
    if list(X_train.columns) != list(X_valid.columns):
        raise ValueError("Kolom latih dan validasi harus sama dan berurutan")

    categories = set(X_train.select_dtypes(exclude="number").columns) | set(categorical_columns)
    unknown = categories.difference(X_train.columns)
    if unknown:
        raise ValueError(f"Kolom kategori tidak ditemukan: {sorted(unknown)}")
    categorical = [name for name in X_train.columns if name in categories]
    numeric = [name for name in X_train.columns if name not in categories]

    feature_indices = [X_train.columns.get_loc(name) for name in categorical]
    custom = CARTClassifier(max_depth=max_depth, categorical_features=feature_indices)
    custom.fit(X_train.to_numpy(dtype=object, na_value=None), y_train)

    train = X_train.copy()
    valid = X_valid.copy()
    for name in categorical:
        codes = {value: index for index, value in enumerate(X_train[name].dropna().unique())}
        train[name] = X_train[name].map(codes)
        valid[name] = X_valid[name].map(codes)

    # Encoder dan imputer pembanding dipelajari dari data latih.
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    baseline = make_pipeline(
        preprocessing,
        DecisionTreeClassifier(criterion="gini", max_depth=custom.max_depth, random_state=42),
    )
    baseline.fit(train, y_train)

    labels = np.unique(np.concatenate([y_train, y_valid]))
    results = {}
    for name, model, X in (
        ("CART from scratch", custom, X_valid.to_numpy(dtype=object, na_value=None)),
        ("scikit-learn", baseline, valid),
    ):
        probabilities = model.predict_proba(X)
        predictions = model.classes_[np.argmax(probabilities, axis=1)]
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_valid, predictions, labels=labels[-1:], zero_division=0
        )
        auc = None
        curve = None
        if len(model.classes_) == 2 and np.unique(y_valid).size == 2:
            auc = roc_auc_score(y_valid, probabilities[:, 1])
            curve = roc_curve(y_valid, probabilities[:, 1], pos_label=labels[-1])[:2]
        results[name] = {
            "accuracy": accuracy_score(y_valid, predictions),
            "precision": precision[0],
            "recall": recall[0],
            "f1": f1[0],
            "roc_auc": auc,
            "roc_curve": curve,
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_valid, predictions, labels=labels),
            "report": classification_report(y_valid, predictions, labels=labels, zero_division=0),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Bandingkan CART dengan scikit-learn.")
    parser.add_argument("csv", help="CSV berlabel untuk train dan validasi")
    parser.add_argument("--target", required=True, help="Nama kolom label")
    parser.add_argument("--drop", nargs="+", default=[], help="Kolom yang tidak menjadi fitur")
    parser.add_argument("--categorical", nargs="+", default=[], help="Kolom tambahan bertipe kategori")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    labels = data[args.target]
    features = data.drop(columns=[args.target, *args.drop])
    X_train, X_valid, y_train, y_valid = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    results = compare_models(X_train, y_train, X_valid, y_valid, args.categorical)
    for name, result in results.items():
        print(name)
        print(f"Urutan kelas: {result['labels'].tolist()}")
        print(result["confusion_matrix"])
        print(f"ROC AUC: {result['roc_auc']}")
        print(result["report"])


if __name__ == "__main__":
    main()
