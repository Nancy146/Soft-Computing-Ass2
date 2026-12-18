import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_processing.data_loader import load_wdbc_clean

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW_PATH = os.path.normpath(os.path.join(PROJECT_DIR, "data", "wdbc.data"))
CLEAN_PATH = os.path.normpath(os.path.join(PROJECT_DIR, "data", "wdbc_clean.csv"))
OUTPUT_DIR = os.path.normpath(os.path.join(PROJECT_DIR, "results", "eda"))

BENIGN_COLOR = "#257de0"
MALIGNANT_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"


def class_counts(y):
    return int(np.sum(y == 0)), int(np.sum(y == 1))


def count_missing(filepath):
    missing = 0
    with open(filepath, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            missing += sum(1 for value in row if value.strip() in ("", "?"))
    return missing


def feature_ranges(x, feature_names):
    return [(name, float(np.min(x[:, i])), float(np.mean(x[:, i])), float(np.max(x[:, i])))
            for i, name in enumerate(feature_names)]


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED_COLOR)
    ax.spines["bottom"].set_color(MUTED_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelsize=8)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_class_balance(y, filepath):
    benign, malignant = class_counts(y)
    total = benign + malignant
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Benign (0)", "Malignant (1)"], [benign, malignant],
                  color=[BENIGN_COLOR, MALIGNANT_COLOR], width=0.5)
    for bar, count in zip(bars, [benign, malignant]):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 5, f"{count} ({count / total:.1%})",
                ha="center", va="bottom", color=TEXT_COLOR, fontsize=10)
    ax.set_ylabel("Number of patients", color=TEXT_COLOR)
    ax.set_title(f"WDBC class balance ({total} patients)", color=TEXT_COLOR)
    ax.set_ylim(0, benign * 1.15)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def plot_feature_histograms(x, y, feature_names, filepath):
    benign_rows = y[:, 0] == 0
    malignant_rows = y[:, 0] == 1
    fig, axes = plt.subplots(6, 5, figsize=(16, 18))
    for i, ax in enumerate(axes.flat):
        bins = np.linspace(np.min(x[:, i]), np.max(x[:, i]), 25)
        ax.hist(x[benign_rows, i], bins=bins, color=BENIGN_COLOR, alpha=0.55, label="Benign")
        ax.hist(x[malignant_rows, i], bins=bins, color=MALIGNANT_COLOR, alpha=0.55, label="Malignant")
        ax.set_title(feature_names[i], color=TEXT_COLOR, fontsize=10)
        style_axis(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2, frameon=False, fontsize=11)
    fig.suptitle("WDBC feature distributions by class (number of patients per value range; overlap appears brown)",
                 color=TEXT_COLOR, fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(filepath, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    x, y, feature_names = load_wdbc_clean(CLEAN_PATH)

    benign, malignant = class_counts(y)
    print(f"Patients: {x.shape[0]} | features: {x.shape[1]}")
    print(f"Class balance: benign {benign} ({benign / len(y):.1%}), malignant {malignant} ({malignant / len(y):.1%})")
    print(f"Missing values in the raw file (empty or '?' fields): {count_missing(RAW_PATH)}")

    print(f"\n{'feature':<26}{'min':>12}{'mean':>12}{'max':>12}")
    ranges = feature_ranges(x, feature_names)
    for name, low, mean, high in ranges:
        print(f"{name:<26}{low:>12.4f}{mean:>12.4f}{high:>12.4f}")
    largest = max(ranges, key=lambda row: row[3])
    smallest = min(ranges, key=lambda row: row[3])
    print(f"\nLargest maximum: {largest[0]} = {largest[3]:.4f} | smallest maximum: {smallest[0]} = {smallest[3]:.4f}")

    balance_path = os.path.join(OUTPUT_DIR, "class_balance.png")
    histograms_path = os.path.join(OUTPUT_DIR, "feature_histograms.png")
    plot_class_balance(y, balance_path)
    plot_feature_histograms(x, y, feature_names, histograms_path)
    print(f"\nSaved {balance_path}")
    print(f"Saved {histograms_path}")


if __name__ == "__main__":
    main()
