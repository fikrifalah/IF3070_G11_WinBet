# Bonus: graf hubungan antar fitur dan variabel kelas.
import argparse
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from src.naive_bayes import NaiveBayes
from src.nb_phishing import DEFAULT_DATA, DEFAULT_OUTPUT, load_data

def mutual_information(model):
    # I(X; V) = Σ_v Σ_x P(v) P(x | v) log(P(x | v) / P(x))
    prior = np.exp(model.log_prior)
    scores = {}
    for j, table in zip(model.categorical, model.cat_log_prob):
        joint = prior[:, None] * np.exp(table)  # P(x, v)
        p_x = joint.sum(axis=0)
        scores[j] = float(np.sum(joint * (table - np.log(p_x))))
    return scores

def plot_graph(model, prep, X_train, path, top_n=15, min_corr=0.7):
    import matplotlib.pyplot as plt

    scores = mutual_information(model)
    top = sorted(scores, key=scores.get, reverse=True)[:top_n]
    names = [prep.columns[j] for j in top]
    corr = pd.DataFrame(X_train[:, top].astype(float), columns=names).corr().abs()

    angle = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(top), endpoint=False)
    pos = {name: (np.cos(a), np.sin(a)) for name, a in zip(names, angle)}
    largest = max(scores[j] for j in top)

    figure, ax = plt.subplots(figsize=(11, 11))
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if corr.iloc[a, b] >= min_corr:
                (x1, y1), (x2, y2) = pos[names[a]], pos[names[b]]
                ax.plot([x1, x2], [y1, y2], linestyle="--", color="#C0392B", alpha=0.5, zorder=1)

    for j, name in zip(top, names):
        x, y = pos[name]
        ax.annotate("", xy=(0.86 * x, 0.86 * y), xytext=(0.12 * x, 0.12 * y), zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": "#1F4E79",
                                "lw": 0.8 + 5 * scores[j] / largest})
        ax.text(0.55 * x, 0.55 * y, f"{scores[j]:.3f}", fontsize=8, ha="center",
                va="center", color="#1F4E79", backgroundcolor="white", zorder=3)
        ax.text(1.08 * x, 1.08 * y, name, fontsize=9, ha="center", va="center", zorder=4,
                bbox={"boxstyle": "round", "facecolor": "#EAF2F8", "edgecolor": "#1F4E79"})

    ax.text(0, 0, "target\n(phishing?)", fontsize=12, fontweight="bold", ha="center",
            va="center", zorder=4,
            bbox={"boxstyle": "circle", "facecolor": "#F9E79F", "edgecolor": "#7D6608"})
    ax.plot([], [], color="#1F4E79", lw=3, label="kelas → fitur (tebal = mutual information)")
    ax.plot([], [], color="#C0392B", linestyle="--",
            label=f"korelasi antarfitur ≥ {min_corr} (diabaikan Naive Bayes)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=1, frameon=False)
    ax.set_title(f"Graf Naive Bayes: {len(top)} fitur dengan mutual information tertinggi")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    table = pd.DataFrame([{"feature": prep.columns[j], "mutual_information": scores[j]}
                          for j in sorted(scores, key=scores.get, reverse=True)])
    return table


def run_bonus(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, top_n=15, min_corr=0.7):
    output_dir = Path(output_dir)
    model = NaiveBayes.load(output_dir / "naive_bayes.pkl")
    with open(output_dir / "preprocessor.pkl", "rb") as file:
        prep = pickle.load(file)
    train, _, _ = load_data(data_dir)
    table = plot_graph(model, prep, prep.transform(train), output_dir / "nb_graph.png",
                       top_n, min_corr)
    table.to_csv(output_dir / "mutual_information.csv", index=False)
    return table

def main():
    parser = argparse.ArgumentParser(description="Graf hubungan fitur dan kelas Naive Bayes.")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(os.environ.get("WINBET_PHISHING_DATA", DEFAULT_DATA)))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-n", type=int, default=15, help="jumlah fitur yang digambar")
    parser.add_argument("--min-corr", type=float, default=0.7)
    args = parser.parse_args()
    table = run_bonus(args.data_dir, args.output_dir, args.top_n, args.min_corr)
    print(table.head(args.top_n).to_string(index=False))
    print(f"Graf tersimpan di {args.output_dir / 'nb_graph.png'}")

if __name__ == "__main__":
    main()
