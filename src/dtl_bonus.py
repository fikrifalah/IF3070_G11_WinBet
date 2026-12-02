import argparse
from collections import deque
from copy import copy
from dataclasses import replace
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.dtl import CARTClassifier
from src.dtl_phishing import new_cart, read_features, select_depth


PRUNING_DEPTH = 12
PRUNING_ALPHAS = (0.0, 0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.01, 0.03)
FALSE_NEGATIVE_COST = 2
FALSE_POSITIVE_COST = 1


def _split_label(node, model, feature_names):
    split = node.split
    name = feature_names[split.feature].replace("_", " ")
    if split.left_categories is not None:
        encoder = model._encoders[split.feature]
        if split.missing_left:
            categories = [str(value) for value, code in encoder.items() if code in split.right_categories]
            rule = f"{name} di luar {{{', '.join(categories)}}}"
        else:
            categories = [str(value) for value, code in encoder.items() if code in split.left_categories]
            rule = f"{name} ∈ {{{', '.join(categories)}}}"
    elif np.isneginf(split.threshold):
        return f"{name} kosong?"
    else:
        rule = f"{name} ≤ {split.threshold:.6g}"
    return f"{rule}\nKosong → {'Ya' if split.missing_left else 'Tidak'}"


def plot_tree(model, feature_names, top_n, path):
    """Simpan gambar dengan paling banyak top_n split, diurutkan dari akar."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if not isinstance(top_n, Integral) or top_n < 1:
        raise ValueError("top_n harus bilangan bulat positif")

    nodes = {"": model._root}
    queue = deque([""])
    expanded = set()
    while queue and len(expanded) < top_n:
        key = queue.popleft()
        node = nodes[key]
        if node.split is not None:
            expanded.add(key)
            nodes[key + "L"] = node.left
            nodes[key + "R"] = node.right
            queue.extend((key + "L", key + "R"))

    # Setiap ujung yang terlihat mendapat satu slot agar subpohon tidak bertumpuk.
    positions = {}
    next_column = 0

    def place(key):
        nonlocal next_column
        if key in expanded:
            x = (place(key + "L") + place(key + "R")) / 2
        else:
            x = next_column
            next_column += 1
        positions[key] = (x, -len(key))
        return x

    place("")
    depth = max(map(len, nodes))
    figure = Figure(figsize=(max(5, 2.55 * next_column), max(2.4, 1.1 * (depth + 1))))
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.set_axis_off()
    ax.set(xlim=(-0.65, next_column - 0.35), ylim=(-depth - 0.45, 0.45))

    for key, node in nodes.items():
        x, y = positions[key]
        if key:
            parent_x, parent_y = positions[key[:-1]]
            ax.plot([parent_x, x], [parent_y, y], color="#64748b", linewidth=1.1, zorder=1)
            ax.text((parent_x + x) / 2, (parent_y + y) / 2, "Ya" if key[-1] == "L" else "Tidak",
                    ha="center", va="center", fontsize=8, backgroundcolor="white", zorder=2)
        if key in expanded:
            text, color = _split_label(node, model, feature_names), "#e3eff9"
        elif node.split is not None:
            text, color = "Cabang disembunyikan", "#f1f5f9"
        else:
            label = model.classes_[node.label]
            share = float(label == 1) if len(model.classes_) == 1 else node.positive_share
            text = f"Kelas {label}\nP(phishing) = {share:.1%}"
            color = "#feece5" if label == 1 else "#e7f4ea"
        ax.text(x, y, text, ha="center", va="center", fontsize=9, zorder=3,
                bbox={"boxstyle": "round,pad=0.45", "facecolor": color, "edgecolor": "#8296a9"})

    ax.set_title(f"CART phishing • {len(expanded)} split ditampilkan", pad=10, fontsize=13)
    figure.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.12)
    return len(expanded)


def prune_cart(model, X_train, alpha):
    """Minimalkan biaya subtree untuk alpha tertentu memakai data yang sama dengan fit."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha harus bernilai hingga dan non-negatif")
    pruned = copy(model)
    encoded = model._encode(X_train, model._encoders)

    def prune(node, rows):
        # Gini tertimbang + penalti satu daun. Bandingkan dengan biaya kedua subtree.
        # Breiman dkk. (1984), Bab 3: https://books.google.com/books?id=8k1DvQEACAAJ
        # Varian Gini: https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning
        probability = node.positive_share
        leaf_cost = 2 * probability * (1 - probability) * len(rows) / len(encoded) + alpha
        if node.split is None:
            return node, leaf_cost

        goes_left = node.split.goes_left(encoded[rows, node.split.feature])
        left, left_cost = prune(node.left, rows[goes_left])
        right, right_cost = prune(node.right, rows[~goes_left])
        if leaf_cost <= left_cost + right_cost:
            return replace(node, split=None, left=None, right=None), leaf_cost
        return replace(node, left=left, right=right), left_cost + right_cost

    pruned._root, _ = prune(model._root, np.arange(len(encoded)))
    return pruned


def _leaves(node):
    if node.split is None:
        return 1
    return _leaves(node.left) + _leaves(node.right)


def _classification_metrics(labels, predictions, probabilities):
    _, false_positive, false_negative, _ = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "roc_auc": roc_auc_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "cost": FALSE_POSITIVE_COST * false_positive + FALSE_NEGATIVE_COST * false_negative,
    }


def evaluate_thresholds(labels, probabilities):
    # Elkan (2001), biaya harapan minimum: https://ijcai.org/proceedings/2001/133
    cost_threshold = FALSE_POSITIVE_COST / (FALSE_POSITIVE_COST + FALSE_NEGATIVE_COST)
    return pd.DataFrame([
        {"threshold": threshold,
         **_classification_metrics(labels, probabilities > threshold, probabilities)}
        for threshold in (0.5, cost_threshold)
    ])


def _select_alpha(features, X_train, y_train):
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rows = []
    for fit_rows, score_rows in folds.split(X_train, y_train):
        X_fold = X_train[fit_rows]
        model = new_cart(features, PRUNING_DEPTH).fit(X_fold, y_train[fit_rows])
        for alpha in PRUNING_ALPHAS:
            tree = prune_cart(model, X_fold, alpha) if alpha else model
            probabilities = tree.predict_proba(X_train[score_rows])[:, 1]
            rows.append({"alpha": alpha, "mean_roc_auc": roc_auc_score(y_train[score_rows], probabilities),
                         "mean_leaves": _leaves(tree._root)})
    scores = pd.DataFrame(rows).groupby("alpha", as_index=False).mean()
    candidates = scores[scores["alpha"] > 0]
    selected = candidates.sort_values(["mean_roc_auc", "mean_leaves"], ascending=[False, True]).iloc[0]
    return float(selected["alpha"]), scores


def run_bonus(train, output_dir, top_n=5, baseline_depth=None):
    features = read_features(train)
    labels = train["target"]
    train_x, valid_x, train_y, valid_y = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    if baseline_depth is None:
        depths = select_depth(train_x, train_y)
        baseline_depth = int(depths.loc[depths["mean_roc_auc"].idxmax(), "max_depth"])
    X_train = train_x.to_numpy(dtype=object, na_value=None)
    X_valid = valid_x.to_numpy(dtype=object, na_value=None)
    y_train, y_valid = train_y.to_numpy(), valid_y.to_numpy()

    baseline = new_cart(features, baseline_depth).fit(X_train, y_train)
    large_tree = new_cart(features, PRUNING_DEPTH).fit(X_train, y_train)
    alpha, alpha_scores = _select_alpha(features, X_train, y_train)
    pruned = prune_cart(large_tree, X_train, alpha)

    evaluation = []
    for name, model, penalty in (("depth_cv", baseline, 0), ("unpruned", large_tree, 0), ("pruned", pruned, alpha)):
        probabilities = model.predict_proba(X_valid)[:, 1]
        evaluation.append({
            "model": name, "max_depth": model.max_depth, "alpha": penalty,
            "leaves": _leaves(model._root),
            **_classification_metrics(y_valid, probabilities > 0.5, probabilities),
        })
    pruning_metrics = pd.DataFrame(evaluation)
    costs = evaluate_thresholds(y_valid, baseline.predict_proba(X_valid)[:, 1])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_tree(baseline, features.columns, top_n, output_dir / "cart_top_splits.png")
    alpha_scores.to_csv(output_dir / "pruning_cv.csv", index=False)
    pruning_metrics.to_csv(output_dir / "pruning_metrics.csv", index=False)
    costs.to_csv(output_dir / "cost_sensitive_metrics.csv", index=False)
    path = output_dir / "cart_pruned.pkl"
    pruned.save(path)
    np.testing.assert_array_equal(CARTClassifier.load(path).predict_proba(X_valid), pruned.predict_proba(X_valid))
    return alpha_scores, pruning_metrics, costs


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Jalankan eksperimen bonus CART phishing.")
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "DTL")
    parser.add_argument("--top-n", type=int, default=5, help="Jumlah maksimum split yang digambar")
    args = parser.parse_args()
    train = pd.read_csv(args.data_dir / "train.csv", dtype={"id": str})
    _, pruning_metrics, costs = run_bonus(train, args.output_dir, args.top_n)
    print(pruning_metrics.to_string(index=False))
    print(costs.to_string(index=False))
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    main()
