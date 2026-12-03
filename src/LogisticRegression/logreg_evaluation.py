import argparse
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from src.LogisticRegression.logistic_regression import LogisticRegression
from src.LogisticRegression.logreg_phishing import CANDIDATES, Preprocessor, evaluate, new_model, read_features


BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PENALTY_COLORS = {"l1": BLUE, "l2": ORANGE, "elasticnet": AQUA}
MINI_BATCHES = ((256, 0.3), (32, 0.1))
CLASS_NAMES = ["sah", "phishing"]
ABLATION_LABELS = {
    "+ kuadrat": "+ log + indikator nol + one-hot + kuadrat",
    "+ kuadrat + PCA 95%": "semua + PCA 95%",
}


def apply_style():
    """Mengatur gaya dasar semua gambar."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "font.size": 10,
        "axes.titlesize": 12,
        "legend.frameon": False,
    })


def save(figure, path):
    """Menyimpan gambar sebagai PNG."""
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def new_baseline(params):
    """Membuat model pembanding scikit-learn."""
    return SklearnLogisticRegression(
        solver="saga", penalty=params["penalty"],
        C=1 / params["lam"] if params["penalty"] else 1.0,
        l1_ratio=params.get("l1_ratio"), max_iter=10_000, random_state=42,
    )


def fit_pair(params, custom, baseline, X_fit, y_fit, X_valid):
    """Melatih sepasang model lalu memprediksi holdout."""
    custom.fit(X_fit, y_fit)
    baseline.fit(X_fit, y_fit)
    return {
        "params": params,
        "custom": custom,
        "baseline": baseline,
        "custom_probabilities": custom.predict_proba(X_valid)[:, 1],
        "baseline_probabilities": baseline.predict_proba(X_valid)[:, 1],
    }


def fit_pairs(best_rows, X_fit, y_fit, X_valid):
    """Melatih model from scratch dan scikit-learn terbaik tiap penalty."""
    pairs = {}
    for index, row in best_rows.iterrows():
        params = CANDIDATES[index]
        pairs[row["penalty"]] = fit_pair(
            params, new_model(**params), new_baseline(params), X_fit, y_fit, X_valid
        )
    return pairs


def fit_converged_pair(params, X_fit, y_fit, X_valid):
    """Melatih kedua model sampai konvergen penuh."""
    custom = LogisticRegression(
        batch_size=None, learning_rate=1.0, n_epochs=5000, random_state=42, **params
    )
    baseline = new_baseline(params).set_params(tol=1e-8, max_iter=100_000)
    return fit_pair(params, custom, baseline, X_fit, y_fit, X_valid)


def check_metrics(pairs, metrics, y_valid):
    """Memastikan metrik holdout sama dengan metrics.csv."""
    saved = metrics[metrics["model"] == "from scratch"].set_index("penalty")
    for penalty, pair in pairs.items():
        current = evaluate(y_valid, pair["custom_probabilities"], pair["custom"].coef_)
        for name in ("roc_auc", "accuracy", "precision", "recall", "f1"):
            np.testing.assert_allclose(current[name], saved.loc[penalty, name], rtol=1e-9)


def agreement_table(pairs, setting):
    """Mengukur kesamaan hasil from scratch dan scikit-learn."""
    rows = []
    for penalty, pair in pairs.items():
        custom, baseline = pair["custom_probabilities"], pair["baseline_probabilities"]
        difference = np.abs(custom - baseline)
        rows.append({
            "setting": setting,
            "penalty": penalty,
            "lam": pair["params"]["lam"],
            "l1_ratio": pair["params"].get("l1_ratio"),
            "max_probability_diff": difference.max(),
            "mean_probability_diff": difference.mean(),
            "same_prediction_percent": 100 * np.mean((custom >= 0.5) == (baseline >= 0.5)),
            "max_coef_diff": np.abs(pair["custom"].coef_ - pair["baseline"].coef_[0]).max(),
            "zero_coefficients_scratch": int(np.sum(pair["custom"].coef_ == 0)),
            "zero_coefficients_sklearn": int(np.sum(pair["baseline"].coef_[0] == 0)),
        })
    return pd.DataFrame(rows)


def fit_mini_batches(params, X_fit, y_fit):
    """Melatih konfigurasi terbaik dengan beberapa ukuran batch."""
    models = {}
    for batch_size, learning_rate in MINI_BATCHES:
        models[batch_size] = LogisticRegression(
            batch_size=batch_size, learning_rate=learning_rate, n_epochs=100,
            random_state=42, **params,
        ).fit(X_fit, y_fit)
    return models


def fit_adam(params, X_fit, y_fit):
    """Melatih konfigurasi terbaik dengan Adam."""
    return LogisticRegression(
        optimizer="adam", batch_size=None, learning_rate=0.1, n_epochs=500,
        random_state=42, **params,
    ).fit(X_fit, y_fit)


def optimizer_table(models, converged, X_valid, y_valid):
    """Membandingkan hasil tiap optimizer pada konfigurasi terbaik."""
    lowest = min(min(model.loss_history_) for model in models.values())
    rows = []
    for name, model in models.items():
        losses = np.array(model.loss_history_)
        reached = np.flatnonzero(losses <= lowest + 1e-4)
        probabilities = model.predict_proba(X_valid)[:, 1]
        difference = np.abs(probabilities - converged["baseline_probabilities"])
        rows.append({
            "optimizer": name,
            "learning_rate": model.learning_rate,
            "final_loss": losses[-1],
            "first_epoch_near_lowest": reached[0] + 1 if len(reached) else None,
            "holdout_roc_auc": roc_auc_score(y_valid, probabilities),
            "zero_coefficients": int(np.sum(model.coef_ == 0)),
            "max_probability_diff_sklearn": difference.max(),
        })
    table = pd.DataFrame(rows)
    table["first_epoch_near_lowest"] = table["first_epoch_near_lowest"].astype("Int64")
    return table


def plot_optimizer_loss(models, optimum, path):
    """Menggambar loss dan selisihnya terhadap loss optimum tiap optimizer."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for (name, model), color in zip(models.items(), (BLUE, ORANGE)):
        losses = np.array(model.loss_history_)
        epochs = np.arange(1, len(losses) + 1)
        axes[0].plot(epochs, losses, color=color, linewidth=2,
                     label=f"{name} (learning rate {model.learning_rate:g})")
        axes[1].plot(epochs, np.maximum(losses - optimum, 1e-8), color=color, linewidth=2)
    axes[0].axhline(optimum, color=MUTED, linestyle="--", linewidth=1,
                    label=f"Loss optimum ({optimum:.5f})")
    axes[1].set_yscale("log")
    for axis, title, label in zip(
        axes,
        ("Loss per epoch SGA dan Adam", "Selisih terhadap loss optimum"),
        ("Loss pada data latih", "Loss dikurangi loss optimum"),
    ):
        axis.set_xscale("log")
        axis.set_xticks([1, 10, 100, 500], ["1", "10", "100", "500"])
        axis.minorticks_off()
        axis.set(xlabel="Epoch (skala log)", ylabel=label, xlim=(1, 500), title=title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    save(figure, path)


def plot_roc(pair, y_valid, path):
    """Menggambar kurva ROC kedua model."""
    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.5, label="Tebakan acak")
    for name, key, color, linestyle in (
        ("From scratch", "custom_probabilities", BLUE, "-"),
        ("scikit-learn", "baseline_probabilities", ORANGE, "--"),
    ):
        false_positive_rate, true_positive_rate, _ = roc_curve(y_valid, pair[key])
        axis.plot(
            false_positive_rate, true_positive_rate, color=color, linestyle=linestyle, linewidth=2,
            label=f"{name} (AUC {roc_auc_score(y_valid, pair[key]):.4f})",
        )
    axis.set(
        xlabel="False positive rate", ylabel="True positive rate", title="Kurva ROC pada holdout",
        xlim=(0, 1), ylim=(0, 1.005), aspect="equal",
    )
    axis.legend(loc="lower right")
    save(figure, path)


def plot_confusion(pair, y_valid, path):
    """Menggambar confusion matrix kedua model."""
    colormap = LinearSegmentedColormap.from_list("biru", ["#cce3fd", "#0e3d7e"])
    matrices = [
        confusion_matrix(y_valid, (pair[key] >= 0.5).astype(int), labels=[0, 1])
        for key in ("custom_probabilities", "baseline_probabilities")
    ]
    largest = max(matrix.max() for matrix in matrices)
    figure, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for axis, name, matrix in zip(axes, ("From scratch", "scikit-learn"), matrices):
        axis.imshow(matrix, cmap=colormap, vmin=0, vmax=largest)
        axis.grid(False)
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                 xlabel="Prediksi", title=name)
        for row in range(2):
            for column in range(2):
                color = "white" if matrix[row, column] > largest / 2 else INK
                axis.text(column, row, matrix[row, column], ha="center", va="center",
                          color=color, fontsize=14)
    axes[0].set_ylabel("Label asli")
    figure.suptitle("Confusion matrix pada holdout (threshold 0.5)")
    save(figure, path)


def plot_loss(full_batch, mini_batches, path):
    """Menggambar loss per epoch untuk tiap ukuran batch."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    epochs = np.arange(1, 101)
    axis.plot(epochs, full_batch.loss_history_[:100], color=BLUE, linewidth=2,
              label=f"Batch penuh (learning rate {full_batch.learning_rate:g})")
    for (batch_size, model), color in zip(mini_batches.items(), (ORANGE, AQUA)):
        axis.plot(epochs, model.loss_history_, color=color, linewidth=2,
                  label=f"Batch {batch_size} (learning rate {model.learning_rate:g})")
    axis.set(xlabel="Epoch", ylabel="Loss pada data latih", xlim=(1, 100),
             title="Loss per epoch menurut ukuran batch")
    axis.legend(loc="upper right")
    save(figure, path)


def plot_coefficients(pair, path):
    """Menggambar scatter koefisien kedua model."""
    custom, baseline = pair["custom"].coef_, pair["baseline"].coef_[0]
    low, high = min(custom.min(), baseline.min()), max(custom.max(), baseline.max())
    margin = 0.05 * (high - low)
    limits = (low - margin, high + margin)
    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.plot(limits, limits, color=MUTED, linestyle=":", linewidth=1.5, label="Garis y = x")
    axis.scatter(custom, baseline, s=28, color=BLUE, edgecolor="white", linewidth=0.8,
                 label="Koefisien fitur")
    axis.set(xlabel="Koefisien from scratch", ylabel="Koefisien scikit-learn", xlim=limits,
             ylim=limits, aspect="equal", title="Koefisien from scratch dan scikit-learn")
    axis.legend(loc="upper left")
    save(figure, path)


def plot_top_coefficients(model, feature_names, path, count=15):
    """Menggambar koefisien dengan nilai mutlak terbesar."""
    order = np.argsort(np.abs(model.coef_))[-count:]
    values = model.coef_[order]
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    axis.barh([feature_names[index] for index in order], values, height=0.7,
              color=[RED if value > 0 else BLUE for value in values])
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.grid(False, axis="y")
    axis.tick_params(axis="y", colors=INK)
    axis.set(xlabel="Koefisien", title=f"{count} koefisien terbesar model from scratch")
    axis.legend(
        handles=[Patch(color=RED, label="Positif (ke arah phishing)"),
                 Patch(color=BLUE, label="Negatif (ke arah sah)")],
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
    )
    save(figure, path)


def plot_regularization(cv_results, best_rows, path):
    """Menggambar pengaruh lam pada AUC dan jumlah koefisien nol."""
    best_ratio = best_rows.set_index("penalty").loc["elasticnet", "l1_ratio"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for penalty, color in PENALTY_COLORS.items():
        rows = cv_results[cv_results["penalty"] == penalty]
        label = penalty
        if penalty == "elasticnet":
            rows = rows[rows["l1_ratio"] == best_ratio]
            label = f"elasticnet (l1_ratio {best_ratio:g})"
        for axis, column in zip(axes, ("mean_roc_auc", "mean_zero_coefficients")):
            axis.plot(rows["lam"], rows[column], color=color, linewidth=2, marker="o",
                      markersize=6, label=label)
    lams = sorted(cv_results.loc[cv_results["lam"] > 0, "lam"].unique())
    for axis, title, label in zip(
        axes, ("Rerata CV AUC", "Rerata jumlah koefisien nol"), ("ROC AUC", "Jumlah koefisien nol")
    ):
        axis.set_xscale("log")
        axis.set_xticks(lams, [f"{lam:g}" for lam in lams])
        axis.minorticks_off()
        axis.set(xlabel="lam", ylabel=label, title=title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    save(figure, path)


def plot_ablation(ablation, path):
    """Menggambar AUC tiap langkah preprocessing."""
    positions = np.arange(len(ablation))
    names = ablation["preprocessing"].replace(ABLATION_LABELS)
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for column, color, label, offset, alignment in (
        ("cv_roc_auc", BLUE, "CV AUC", 10, "bottom"),
        ("holdout_roc_auc", ORANGE, "Holdout AUC", -10, "top"),
    ):
        axis.plot(positions, ablation[column], color=color, linewidth=1, marker="o",
                  markersize=8, label=label)
        for position, value in zip(positions, ablation[column]):
            axis.annotate(f"{value:.4f}", (position, value), xytext=(0, offset),
                          textcoords="offset points", ha="center", va=alignment, fontsize=8)
    axis.grid(False, axis="x")
    axis.tick_params(axis="x", colors=INK)
    axis.set_xticks(positions, [textwrap.fill(name, 13) for name in names])
    axis.margins(x=0.08, y=0.15)
    axis.set(ylabel="ROC AUC", title="Ablation preprocessing (l2, lam 10)")
    axis.legend(loc="upper left", ncol=2)
    save(figure, path)


def run_evaluation(data_dir, output_dir):
    """Membuat tabel kesamaan dan semua gambar evaluasi."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    cv_results, metrics, ablation = [
        pd.read_csv(output_dir / file) for file in ("cv_results.csv", "metrics.csv", "ablation.csv")
    ]
    if len(cv_results) != len(CANDIDATES):
        raise ValueError("cv_results.csv tidak cocok dengan daftar kandidat")
    train = pd.read_csv(data_dir / "train.csv", dtype={"id": str})
    features, labels = read_features(train), train["target"]
    X_train, X_valid, y_train, y_valid = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    preprocessor = Preprocessor().fit(X_train)
    X_fit, X_holdout = preprocessor.transform(X_train), preprocessor.transform(X_valid)

    # latih ulang
    best_rows = cv_results.loc[cv_results.groupby("penalty", sort=False)["mean_roc_auc"].idxmax()]
    pairs = fit_pairs(best_rows, X_fit, y_train, X_holdout)
    check_metrics(pairs, metrics, y_valid)
    best_penalty = cv_results.loc[cv_results["mean_roc_auc"].idxmax(), "penalty"]
    best = pairs[best_penalty]
    mini_batches = fit_mini_batches(best["params"], X_fit, y_train)
    converged = fit_converged_pair(best["params"], X_fit, y_train, X_holdout)
    agreement = pd.concat(
        [agreement_table(pairs, "eksperimen"),
         agreement_table({best_penalty: converged}, "konvergen penuh")],
        ignore_index=True,
    )
    # optimizer
    optimizers = {"SGA": best["custom"], "Adam": fit_adam(best["params"], X_fit, y_train)}
    comparison = optimizer_table(optimizers, converged, X_holdout, y_valid)
    optimum = min(
        min(model.loss_history_) for model in (*optimizers.values(), converged["custom"])
    )

    # gambar
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    agreement.to_csv(output_dir / "sklearn_agreement.csv", index=False)
    plot_roc(best, y_valid, plots_dir / "roc_curve.png")
    plot_confusion(best, y_valid, plots_dir / "confusion_matrix.png")
    plot_loss(best["custom"], mini_batches, plots_dir / "loss_curve.png")
    plot_coefficients(best, plots_dir / "coefficients.png")
    plot_top_coefficients(best["custom"], preprocessor.feature_names_, plots_dir / "top_coefficients.png")
    plot_regularization(cv_results, best_rows, plots_dir / "regularization.png")
    plot_ablation(ablation, plots_dir / "ablation.png")
    comparison.to_csv(output_dir / "optimizer_comparison.csv", index=False)
    plot_optimizer_loss(optimizers, optimum, plots_dir / "optimizer_loss.png")
    return agreement, comparison


def main():
    """Menjalankan evaluasi dari command line."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Buat tabel dan gambar evaluasi Logistic Regression phishing."
    )
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "Logistic Regression")
    args = parser.parse_args()
    agreement, comparison = run_evaluation(args.data_dir, args.output_dir)
    print(agreement.to_string(index=False))
    print(comparison.to_string(index=False))
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    main()
