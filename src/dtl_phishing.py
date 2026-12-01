import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.dtl import CARTClassifier
from src.dtl_evaluation import compare_models


CATEGORICAL_COLUMNS = (
    "alamat_ip", "token_https", "domain_punycode", "port_nonstandar",
    "tld_di_path", "tld_di_subdomain", "subdomain_abnormal", "awalan_akhiran",
    "domain_acak", "layanan_pemendek", "ekstensi_path", "domain_di_merek",
    "merek_di_subdomain", "merek_di_path", "tld_mencurigakan", "laporan_statistik",
    "formulir_login", "favicon_eksternal", "penggunaan_iframe", "jendela_popup",
    "event_onmouseover", "klik_kanan", "judul_kosong", "domain_di_judul",
    "domain_dengan_copyright", "domain_terdaftar_whois", "catatan_dns", "indeks_google",
)
MISSING_SENTINELS = ("durasi_registrasi_domain", "usia_domain", "lalu_lintas_web")
DEPTH_CANDIDATES = (4, 6, 8, 10, 12)


def read_features(frame):
    sentinel_values = {column: {-1: np.nan} for column in MISSING_SENTINELS}
    features = frame.drop(columns=["id", "target"], errors="ignore")
    return features.replace(sentinel_values)


def make_submission(test_ids, template, probabilities):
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


def new_cart(features, depth):
    category_indices = tuple(features.columns.get_loc(name) for name in CATEGORICAL_COLUMNS)
    return CARTClassifier(max_depth=depth, categorical_features=category_indices)


def select_depth(features, labels):
    X = features.to_numpy(dtype=object, na_value=None)
    y = labels.to_numpy()
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(X, y))
    results = []
    for depth in DEPTH_CANDIDATES:
        scores = []
        for train_rows, valid_rows in folds:
            model = new_cart(features, depth).fit(X[train_rows], y[train_rows])
            probabilities = model.predict_proba(X[valid_rows])[:, 1]
            scores.append(roc_auc_score(y[valid_rows], probabilities))
        results.append({"max_depth": depth, "mean_roc_auc": float(np.mean(scores))})
    return pd.DataFrame(results)


def plot_validation(results, path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    names = list(results)
    figure = make_subplots(
        rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]],
        subplot_titles=["Kurva ROC", *names], vertical_spacing=0.19,
    )
    colors = ("#124D78", "#AC4A25")
    largest_count = max(int(result["confusion_matrix"].max()) for result in results.values())
    classes = ["Sah (0)", "Phishing (1)"]
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                       line={"color": "#808080", "dash": "dot"}, row=1, col=1)
    for column, (name, result) in enumerate(results.items(), start=1):
        false_positive_rate, true_positive_rate = result["roc_curve"]
        figure.add_scatter(
            x=false_positive_rate, y=true_positive_rate, mode="lines", row=1, col=1,
            name=f"{name} (AUC {result['roc_auc']:.4f})",
            line={"color": colors[column - 1], "width": 3},
        )
        figure.add_trace(
            go.Heatmap(
                z=result["confusion_matrix"], x=classes, y=classes, zmin=0,
                zmax=largest_count, colorscale="Blues", texttemplate="%{z}", showscale=False,
            ),
            row=2, col=column,
        )
        figure.update_xaxes(title_text="Prediksi", row=2, col=column)
        figure.update_yaxes(title_text="Label asli", autorange="reversed", row=2, col=column)
    figure.update_xaxes(title_text="False positive rate", range=[0, 1], row=1, col=1)
    figure.update_yaxes(title_text="True positive rate", range=[0, 1], row=1, col=1)
    figure.update_layout(
        title="Validasi DTL pada data phishing IF3070", template="plotly_white", height=760,
        legend={"orientation": "h", "y": -0.16}, margin={"b": 105},
    )
    figure.write_html(path, include_plotlyjs=True, div_id="winbet-dtl-validation")


def run_experiment(data_dir, output_dir):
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
    scores = select_depth(X_train, y_train)
    depth = int(scores.loc[scores["mean_roc_auc"].idxmax(), "max_depth"])
    results = compare_models(X_train, y_train, X_valid, y_valid, CATEGORICAL_COLUMNS, depth)
    metric_columns = ("roc_auc", "accuracy", "precision", "recall", "f1")
    metrics = pd.DataFrame(
        [{"model": name, **{column: result[column] for column in metric_columns}}
         for name, result in results.items()]
    )

    # Skor di atas memakai holdout. Kandidat Kaggle dilatih ulang dengan seluruh data berlabel.
    model = new_cart(features, depth).fit(features.to_numpy(dtype=object, na_value=None), labels)
    X_test = test_features.to_numpy(dtype=object, na_value=None)
    probabilities = model.predict_proba(X_test)[:, 1]
    submission = make_submission(test["id"], template, probabilities)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "cart.pkl"
    model.save(model_path)
    restored = CARTClassifier.load(model_path)
    np.testing.assert_array_equal(restored.predict_proba(X_test)[:, 1], probabilities)
    scores.to_csv(output_dir / "depth_cv.csv", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    submission.to_csv(output_dir / "submission.csv", index=False)
    plot_validation(results, output_dir / "validation.html")
    return depth, scores, metrics


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluasi dan buat kandidat submission DTL phishing.")
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "DTL")
    args = parser.parse_args()
    depth, scores, metrics = run_experiment(args.data_dir, args.output_dir)
    print(scores.to_string(index=False))
    print(f"Kedalaman terpilih: {depth}")
    print(metrics.to_string(index=False))
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    main()
