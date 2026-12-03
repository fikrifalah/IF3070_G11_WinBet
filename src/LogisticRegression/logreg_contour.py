import argparse
import math
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation
from sklearn.model_selection import train_test_split

from src.LogisticRegression.logistic_regression import LogisticRegression
from src.LogisticRegression.logreg_evaluation import AQUA, BLUE, GRID, INK, ORANGE, apply_style


FEATURE = "peringkat_halaman"
RUNS = {
    "SGA batch penuh": dict(optimizer="sga", batch_size=None, learning_rate=0.1),
    "SGA mini-batch 32": dict(optimizer="sga", batch_size=32, learning_rate=0.02),
    "Adam batch penuh": dict(optimizer="adam", batch_size=None, learning_rate=0.1),
}
COLORS = (BLUE, AQUA, ORANGE)


def read_feature(data_dir):
    """Membaca fitur peringkat_halaman dan label dari bagian train."""
    train = pd.read_csv(Path(data_dir) / "train.csv")
    x_train, _, y_train, _ = train_test_split(
        train[FEATURE], train["target"], test_size=0.2, random_state=42, stratify=train["target"]
    )
    return x_train.to_numpy(dtype=float), y_train.to_numpy(dtype=float)


def log_loss(x, y, theta0, theta1):
    """Menghitung log-loss rata-rata untuk parameter skalar atau array."""
    z = np.asarray(theta0)[..., None] + np.asarray(theta1)[..., None] * x
    return np.mean(np.logaddexp(0, z) - y * z, axis=-1)


def trajectory(x, y, n_steps, **params):
    """Melatih model dan mengembalikan (theta0, theta1) tiap langkah update."""
    model = LogisticRegression(random_state=42, record_history=True, **params)
    steps_per_epoch = math.ceil(len(x) / min(model.batch_size or len(x), len(x)))
    model.n_epochs = math.ceil(n_steps / steps_per_epoch)
    model.fit(np.reshape(x, (-1, 1)), y)
    return model.param_history_[:n_steps + 1]


def loss_surface(x, y, paths, size=200, margin=0.15):
    """Menghitung log-loss pada grid yang memuat semua lintasan."""
    points = np.vstack(paths)
    low, high = points.min(axis=0), points.max(axis=0)
    pad = margin * (high - low)
    theta0 = np.linspace(low[0] - pad[0], high[0] + pad[0], size)
    theta1 = np.linspace(low[1] - pad[1], high[1] + pad[1], size)
    surface = np.array([log_loss(x, y, theta0, value) for value in theta1])
    return theta0, theta1, surface


def make_video(x, y, output_dir, n_steps=300, fps=30):
    """Membuat video dan gambar kontur log-loss beserta lintasan training."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    apply_style()
    # lintasan
    paths = {name: trajectory(x, y, n_steps, **params) for name, params in RUNS.items()}
    losses = {name: log_loss(x, y, path[:, 0], path[:, 1]) for name, path in paths.items()}
    theta0, theta1, surface = loss_surface(x, y, list(paths.values()))
    lowest = np.unravel_index(surface.argmin(), surface.shape)

    # kontur
    figure, axis = plt.subplots(figsize=(9.6, 7.2), dpi=100)
    levels = np.geomspace(surface.min(), surface.max(), 24)
    contour = axis.contour(theta0, theta1, surface, levels=levels, cmap="viridis", linewidths=1)
    colorbar = figure.colorbar(contour, ax=axis, label="log-loss")
    colorbar.set_ticks(levels[::3], labels=[f"{level:.3f}" for level in levels[::3]])
    axis.plot(theta0[lowest[1]], theta1[lowest[0]], "*", color=INK, markersize=20,
              label="Log-loss minimum pada grid")
    axis.plot(0, 0, "o", color=INK, markersize=6, label="Titik awal (0, 0)")
    # lintasan dan titik terkini
    lines, dots = [], []
    for name, color in zip(paths, COLORS):
        lines.append(axis.plot([], [], color=color, linewidth=2, label=name)[0])
        dots.append(axis.plot([], [], "o", color=color, markersize=8,
                              markeredgecolor="white", markeredgewidth=1.5)[0])
    box = axis.text(
        0.02, 0.02, "", transform=axis.transAxes, family="monospace", fontsize=10,
        va="bottom", ha="left", bbox=dict(facecolor="white", edgecolor=GRID, alpha=0.9),
    )
    axis.grid(False)
    axis.set(xlabel="θ₀ (bias)", ylabel=f"θ₁ (bobot {FEATURE})",
             title="Kontur log-loss dan lintasan (θ₀, θ₁) selama training")
    axis.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.9)

    def draw(frame):
        """Menggambar lintasan sampai satu langkah."""
        step = min(frame, n_steps)
        rows = [f"langkah {step}"]
        for (name, path), line, dot in zip(paths.items(), lines, dots):
            line.set_data(path[:step + 1, 0], path[:step + 1, 1])
            dot.set_data(path[step:step + 1, 0], path[step:step + 1, 1])
            rows.append(
                f"{name:<18} θ₀={path[step, 0]:+.4f}  θ₁={path[step, 1]:+.4f}"
                f"  loss={losses[name][step]:.4f}"
            )
        box.set_text("\n".join(rows))

    # video
    animation = FuncAnimation(figure, draw, frames=n_steps + 1 + 2 * fps)
    animation.save(output_dir / "kontur_loss.mp4", writer=FFMpegWriter(fps=fps), dpi=100)
    # frame terakhir
    draw(n_steps)
    figure.savefig(output_dir / "kontur_loss.png", dpi=100)
    plt.close(figure)
    return pd.DataFrame([
        {"lintasan": name, "theta0": path[-1, 0], "theta1": path[-1, 1],
         "log_loss": losses[name][-1]}
        for name, path in paths.items()
    ])


def main():
    """Membuat video kontur dari command line."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Buat video kontur log-loss dan lintasan parameter Logistic Regression."
    )
    parser.add_argument("--data-dir", type=Path, default=root.parent / f"{root.name}-local" / "kaggle-classification")
    parser.add_argument("--output-dir", type=Path, default=root / "output" / "Logistic Regression" / "plots")
    args = parser.parse_args()
    x, y = read_feature(args.data_dir)
    results = make_video(x, y, args.output_dir)
    print(results.to_string(index=False))
    print(f"Hasil tersimpan di {args.output_dir}")


if __name__ == "__main__":
    main()
