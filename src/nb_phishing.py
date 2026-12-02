import argparse
import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from src.naive_bayes import NaiveBayes
from src.nb_evaluation import compare_models, evaluate, fit_scratch, plot_validation
from src.nb_selection import select_features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / f"{ROOT.name}-local" / "kaggle-classification"
DEFAULT_OUTPUT = ROOT / "output" / "naive_bayes"
SEED = 42

# konfigurasi yang dibandingkan
CONFIGS = [
    {"mode": mode, "log_numeric": log_numeric, "n_bins": n_bins, "max_corr": max_corr, "alpha": alpha}
    for mode, log_numeric, n_bins, max_corr in (
        ("gaussian", False, None, None),
        ("gaussian", True, None, None),
        ("gaussian", True, None, 0.9),
        ("binning", True, 5, None),
        ("binning", True, 10, None),
        ("binning", True, 10, 0.9),
        ("binning", True, 20, None),
        ("binning", True, 20, 0.9),
        ("binning", True, 30, None),
        ("binning", True, 30, 0.9),
        ("binning", True, 50, None),
        ("binning", True, 50, 0.9),
    )
    for alpha in (0.1, 1.0)
]

def config_name(config):
    if config["mode"] == "binning":
        name = f"binning {config['n_bins']} bin"
    else:
        name = "gaussian " + ("log1p" if config["log_numeric"] else "mentah")
    if config["max_corr"] is not None:
        name += f", buang korelasi > {config['max_corr']}"
    return f"{name}, alpha={config['alpha']}"

def load_data(data_dir):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv", dtype={"id": str})
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    template = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": str})
    return train, test, template

def cross_validate(frame, labels, folds):
    rows = []
    for config in CONFIGS:
        scores = []
        for train_rows, valid_rows in folds:
            # preprocessor dilatih ulang di setiap fold, hanya dari bagian latih fold itu
            train_part, valid_part = frame.iloc[train_rows], frame.iloc[valid_rows]
            prep, model = fit_scratch(train_part, labels.iloc[train_rows], config)
            prob = model.predict_proba(prep.transform(valid_part))[:, 1]
            scores.append(roc_auc_score(labels.iloc[valid_rows], prob))
        rows.append({"config": config_name(config), "mean_roc_auc": np.mean(scores),
                     "std_roc_auc": np.std(scores)})
    return pd.DataFrame(rows)


def make_submission(test, template, prob, threshold=None):
    target = prob if threshold is None else (prob >= threshold).astype(int)
    by_id = pd.Series(target, index=test["id"])
    return template.assign(target=template["id"].map(by_id))


def run_experiment(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, threshold=None,
                   use_selection=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, test, template = load_data(data_dir)
    labels = train["target"]

    train_part, holdout, y_part, y_holdout = train_test_split(
        train, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train_part, y_part))
    cv_scores = cross_validate(train_part, y_part, folds)
    config = CONFIGS[cv_scores["mean_roc_auc"].idxmax()]  # urutan baris sama dengan CONFIGS

    # forward selection memakai fold yang sama, holdout tidak ikut
    selected, history = select_features(train_part, y_part, folds, config)
    final_config = {**config, "keep": selected} if use_selection else config

    results = compare_models(train_part, y_part, holdout, y_holdout, final_config)
    base_prep, base_model = fit_scratch(train_part, y_part, config)
    results["NB tanpa forward selection"] = evaluate(
        y_holdout, base_model.predict_proba(base_prep.transform(holdout))[:, 1]
    )
    metrics = pd.DataFrame([
        {"model": name, **{k: result[k] for k in ("roc_auc", "accuracy", "precision", "recall", "f1")}}
        for name, result in results.items()
    ])

    # model akhir dilatih ulang dengan seluruh data berlabel
    prep, model = fit_scratch(train, labels, final_config)
    prob = model.predict_proba(prep.transform(test))[:, 1]
    submission = make_submission(test, template, prob, threshold)

    model.save(output_dir / "naive_bayes.pkl")
    with open(output_dir / "preprocessor.pkl", "wb") as file:
        pickle.dump(prep, file)
    restored = NaiveBayes.load(output_dir / "naive_bayes.pkl")
    with open(output_dir / "preprocessor.pkl", "rb") as file:
        restored_prep = pickle.load(file)
    same = np.array_equal(restored.predict_proba(restored_prep.transform(test))[:, 1], prob)

    selection = pd.DataFrame(history)
    cv_scores.to_csv(output_dir / "cv_scores.csv", index=False)
    selection.to_csv(output_dir / "feature_selection.csv", index=False)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    submission.to_csv(output_dir / "submission.csv", index=False)
    plot_validation(results, output_dir / "validation.png")
    return {"config": config, "dropped": base_prep.dropped, "selected": selected,
            "selection": selection, "cv_scores": cv_scores, "metrics": metrics,
            "results": results, "submission": submission, "save_load_ok": same}


def main():
    parser = argparse.ArgumentParser(description="Eksperimen Naive Bayes untuk data phishing.")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(os.environ.get("WINBET_PHISHING_DATA", DEFAULT_DATA)))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=None,
                        help="isi jika submission harus berupa label 0/1")
    parser.add_argument("--no-selection", action="store_true",
                        help="model akhir memakai semua fitur, tanpa forward selection")
    args = parser.parse_args()

    run = run_experiment(args.data_dir, args.output_dir, args.threshold, not args.no_selection)
    print(run["cv_scores"][["config", "mean_roc_auc", "std_roc_auc"]].to_string(index=False))
    print(f"\nKonfigurasi terpilih: {config_name(run['config'])}")
    print(f"Dibuang filter korelasi: {run['dropped'] or 'tidak ada'}")
    print(f"\nForward selection memilih {len(run['selected'])} fitur:")
    print(run["selection"].to_string(index=False))
    print()
    print(run["metrics"].to_string(index=False))
    print(f"Save/load menghasilkan prediksi yang sama: {run['save_load_ok']}")
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    main()
