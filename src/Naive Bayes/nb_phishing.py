import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from naive_bayes import NaiveBayes
from nb_evaluation import compare_models, evaluate, fit_scratch
from nb_selection import select_features

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATA = Path(os.environ.get("WINBET_PHISHING_DATA", ROOT / "src" / "data" / "classification"))
DEFAULT_OUTPUT = ROOT / "output" / "Naive Bayes"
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


def run_experiment(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, test, template = load_data(data_dir)
    labels = train["target"]

    train_part, holdout, y_part, y_holdout = train_test_split(
        train, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train_part, y_part))
    cv_scores = cross_validate(train_part, y_part, folds)
    config = CONFIGS[cv_scores["mean_roc_auc"].idxmax()]

    # forward selection memakai fold yang sama, holdout tidak ikut
    selected, history = select_features(train_part, y_part, folds, config)
    final_config = {**config, "keep": selected}

    results, holdout_prep, holdout_model = compare_models(train_part, y_part, holdout, y_holdout, final_config)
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
    assert template["id"].is_unique and test["id"].is_unique and set(template["id"]) == set(test["id"])
    submission = template.assign(target=template["id"].map(pd.Series(prob, index=test["id"])))
    assert submission["target"].between(0, 1).all()

    # preprocessor ikut disimpan di dalam model supaya hasil load bisa langsung dipakai
    model.preprocessor = prep
    model.save(output_dir / "naive_bayes.pkl")
    restored = NaiveBayes.load(output_dir / "naive_bayes.pkl")
    reloaded = pd.Series(restored.predict_proba(restored.preprocessor.transform(test))[:, 1], index=test["id"])
    assert np.array_equal(reloaded.loc[submission["id"]].to_numpy(), submission["target"].to_numpy())
    submission.to_csv(output_dir / "submission.csv", index=False)
    return {"config": config, "dropped": base_prep.dropped, "selected": selected,
            "selection": pd.DataFrame(history), "cv_scores": cv_scores, "metrics": metrics,
            "results": results, "submission": submission, "holdout": holdout,
            "y_holdout": y_holdout, "holdout_prep": holdout_prep, "holdout_model": holdout_model}


if __name__ == "__main__":
    run = run_experiment()
    print(config_name(run["config"]), f"+ {len(run['selected'])} fitur terpilih")
    print(run["metrics"].round(4).to_string(index=False))
