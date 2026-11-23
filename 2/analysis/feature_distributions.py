"""Compare each feature's distribution between normal (0) and outlier (1) days.

Usage (from repo root): python3 2/analysis/feature_distributions.py
Outputs go next to this script: *.png figures and feature_stats.csv.
Uses training.csv only (testing.csv is reserved for the final evaluation).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "training.csv")
NORMAL, OUTLIER = "#2a78d6", "#eb6834"  # validated categorical slots 1, 2
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "font.size": 9})


def load(path):
    with open(path) as f:
        rows = list(csv.reader(f, skipinitialspace=True))
    header, body = rows[0], rows[1:]
    dates = np.array([r[0] for r in body], dtype="datetime64[D]")
    X = np.array([[float(v) for v in r[1:-1]] for r in body])
    y = np.array([int(r[-1]) for r in body])
    return header[1:-1], dates, X, y


def stats(names, X, y):
    """Per-feature class means/stds and Cohen's d (|mean gap| / pooled std)."""
    out = []
    for j, name in enumerate(names):
        a, b = X[y == 0, j], X[y == 1, j]
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        out.append((name, a.mean(), a.std(ddof=1), b.mean(), b.std(ddof=1), abs(a.mean() - b.mean()) / pooled))
    return sorted(out, key=lambda r: -r[5])


def main():
    names, dates, X, y = load(DATA)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    st = stats(names, X, y)

    with open(os.path.join(HERE, "feature_stats.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["feature", "mean_normal", "std_normal", "mean_outlier", "std_outlier", "cohens_d"])
        for r in st:
            w.writerow([r[0]] + [round(v, 3) for v in r[1:]])

    # 1) per-feature histograms (density, so 40 outliers are comparable to 325 normals)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    d = {r[0]: r[5] for r in st}
    for j, name in enumerate(names):
        ax = axes.flat[j]
        bins = np.histogram_bin_edges(X[:, j], bins=25)
        ax.hist(X[y == 0, j], bins=bins, density=True, color=NORMAL, alpha=0.55, label=f"normal (n={n0})")
        ax.hist(X[y == 1, j], bins=bins, density=True, color=OUTLIER, alpha=0.55, label=f"outlier (n={n1})")
        ax.set_title(f"{name}   d={d[name]:.2f}", fontsize=10)
        ax.set_yticks([])
    axes.flat[0].legend(frameon=False)
    ax = axes.flat[7]  # separation ranking
    ax.barh([r[0] for r in st][::-1], [r[5] for r in st][::-1], color="#8a8984", height=0.6)
    ax.set_title("Absolute mean effect size (Cohen's d)", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.suptitle("Training data: feature distributions, normal vs outlier", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "feature_histograms.png"), dpi=150)
    plt.close(fig)

    # 2) power vs avg temperature: descriptive association, not causality
    t, p = names.index("avg (temperature)"), names.index("power")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(X[y == 0, t], X[y == 0, p], s=14, color=NORMAL, alpha=0.6, label="normal")
    ax.scatter(X[y == 1, t], X[y == 1, p], s=22, color=OUTLIER, edgecolor="white", linewidth=0.6, label="outlier")
    ax.set_xlabel("avg temperature"); ax.set_ylabel("power")
    ax.set_title("Power vs avg temperature (training)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "power_vs_temperature.png"), dpi=150)
    plt.close(fig)

    # 3) power over time with outliers marked: are outliers clustered in time?
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(dates, X[:, p], color=NORMAL, linewidth=1.2, label="power")
    ax.scatter(dates[y == 1], X[y == 1, p], s=22, color=OUTLIER, zorder=3, edgecolor="white", linewidth=0.6, label="outlier day")
    ax.set_ylabel("power"); ax.set_title("Daily power in 2021 (training), outlier days marked")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "power_timeline.png"), dpi=150)
    plt.close(fig)

    print(f"{'feature':<20}{'normal mean±std':>22}{'outlier mean±std':>22}{'d':>7}")
    for r in st:
        print(f"{r[0]:<20}{r[1]:>14.2f} ±{r[2]:>6.2f}{r[3]:>14.2f} ±{r[4]:>6.2f}{r[5]:>7.2f}")


if __name__ == "__main__":
    main()
