# Bonus: graf hubungan antar fitur dan variabel kelas.
from pathlib import Path
import numpy as np
import pandas as pd
from naive_bayes import NaiveBayes
from nb_phishing import DEFAULT_DATA, DEFAULT_OUTPUT, load_data

def mutual_information(model):
    # I(X; V) = Σ_v Σ_x P(v) P(x | v) log(P(x | v) / P(x))
    prior = np.exp(model.log_prior)
    scores = {}
    for j, table in zip(model.categorical, model.cat_log_prob):
        joint = prior[:, None] * np.exp(table)  # P(x, v)
        p_x = joint.sum(axis=0)
        scores[j] = float(np.sum(joint * (table - np.log(p_x))))
    return scores

def plot_graph(model, prep, X_train, path, top_n=15, min_corr=0.4):
    import matplotlib.pyplot as plt

    scores = mutual_information(model)
    top = sorted(scores, key=scores.get, reverse=True)[:top_n]
    names = [prep.columns[j] for j in top]
    corr = pd.DataFrame(X_train[:, top].astype(float), columns=names).corr(method="spearman").abs()
    largest = max(scores[j] for j in top)

    xs = 1.1 * (np.arange(len(top)) - (len(top) - 1) / 2)
    pos = {name: (x, 0.0) for name, x in zip(names, xs)}

    def label(name, mi):
        parts = name.split("_")
        if len(name) > 10 and len(parts) > 1:
            k = len(parts) // 2
            name = "_".join(parts[:k]) + "_\n" + "_".join(parts[k:])
        return f"{name}\nMI = {mi:.3f}"

    figure, ax = plt.subplots(figsize=(19, 6.5))
    node = {"boxstyle": "ellipse,pad=0.3", "facecolor": "white", "edgecolor": "black", "linewidth": 1.2}
    parent = ax.text(0, 2.2, "target", fontsize=13, fontweight="bold", ha="center", va="center",
                     bbox={**node, "linewidth": 1.8}, zorder=3)
    child = {}
    for j, name in zip(top, names):
        child[name] = ax.text(*pos[name], label(name, scores[j]), fontsize=8, ha="center",
                              va="center", bbox=node, zorder=3)
    ax.set_xlim(xs[0] - 0.8, xs[-1] + 0.8)
    ax.set_ylim(-1.7, 2.6)
    figure.canvas.draw()

    for j, name in zip(top, names):
        ax.annotate("", xy=pos[name], xytext=(0, 2.2), zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 0.6 + 2.4 * scores[j] / largest,
                                "patchA": parent.get_bbox_patch(), "patchB": child[name].get_bbox_patch(),
                                "shrinkA": 0, "shrinkB": 0})

    to_data = ax.transData.inverted()
    bottom = {name: to_data.transform((0, child[name].get_bbox_patch().get_window_extent().y0))[1] for name in names}
    floor = min(bottom.values()) - 0.3
    pairs = [(a, b) for a in range(len(names)) for b in range(a + 1, len(names)) if corr.iloc[a, b] >= min_corr]
    levels = []
    for a, b in sorted(pairs, key=lambda p: p[1] - p[0]):
        level = 0
        while any(lv == level and not (b < a2 or b2 < a) for a2, b2, lv in levels):
            level += 1
        levels.append((a, b, level))
        depth = floor - 0.35 * level
        (xa, _), (xb, _) = pos[names[a]], pos[names[b]]
        ax.plot([xa, xa, xb, xb], [bottom[names[a]], depth, depth, bottom[names[b]]],
                linestyle="--", color="dimgray", lw=1.2, zorder=1)
        ax.text((xa + xb) / 2, depth, f"ρ = {corr.iloc[a, b]:.2f}", fontsize=8, color="dimgray",
                ha="center", va="center", backgroundcolor="white", zorder=2)
    if pairs:
        ax.plot([], [], color="black", lw=1.5, label="target → fitur (tebal = mutual information)")
        ax.plot([], [], color="dimgray", linestyle="--", label=f"korelasi antarfitur |ρ| ≥ {min_corr} (diabaikan Naive Bayes)")
        ax.legend(loc="lower center", frameon=False, ncol=2)

    ax.set_title(f"Struktur Naive Bayes: target dan {len(top)} fitur dengan mutual information tertinggi")
    ax.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    table = pd.DataFrame([{"feature": prep.columns[j], "mutual_information": scores[j]}
                          for j in sorted(scores, key=scores.get, reverse=True)])
    return table


def run_bonus(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT, top_n=15, min_corr=0.4):
    output_dir = Path(output_dir)
    model = NaiveBayes.load(output_dir / "naive_bayes.pkl")
    prep = model.preprocessor
    train, _, _ = load_data(data_dir)
    table = plot_graph(model, prep, prep.transform(train), output_dir / "nb_graph.png",
                       top_n, min_corr)
    return table

if __name__ == "__main__":
    run_bonus()
