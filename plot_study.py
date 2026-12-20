"""Render the layer and context comparisons from the saved experiment scores."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import matplotlib.pyplot as plt
import numpy as np


METRICS = {"accuracy": "Accuracy", "auroc": "AUROC", "average_precision": "AUPRC (average precision)"}
TEAL = "#08776B"
SLATE = "#475569"


def style_scores(ax, key, min_score):
    ax.set_title(METRICS[key], loc="left", fontsize=11, weight="semibold")
    ax.set_ylim(min_score, 1.02)
    ax.yaxis.set_major_locator(MultipleLocator(.10))
    ax.grid(axis="y", color="#e2e8f0", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)


def save(figure, out, name):
    for suffix in ("png", "svg"):
        figure.savefig(out / f"{name}.{suffix}", dpi=240, bbox_inches="tight", pad_inches=.18)
    plt.close(figure)


def metrics(row, key):
    return [float(row[key]), float(row[f"{key}_ci_low"]), float(row[f"{key}_ci_high"])]


def layer_figure(out, baseline, probes):
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4.1))
    figure.subplots_adjust(top=.71, bottom=.18, wspace=.15)
    layers = [int(row["layer"]) for row in probes]
    for key, ax in zip(METRICS, axes):
        values, lo, hi = np.array([metrics(row, key) for row in probes]).T
        base, base_lo, base_hi = metrics(baseline, key)
        ax.axhspan(base_lo, base_hi, color=SLATE, alpha=.10, zorder=1)
        ax.axhline(base, color=SLATE, ls="--", lw=1.3, zorder=2)
        ax.fill_between(layers, lo, hi, color=TEAL, alpha=.17, lw=0, zorder=3)
        ax.plot(layers, values, color=TEAL, lw=1.8, marker="o", markersize=3.6, zorder=4)
        ax.set_xticks(range(0, layers[-1] + 1, 2))
        ax.set_xlabel("Caduceus layer")
        style_scores(ax, key, .43)
    axes[0].set_ylabel("Held-out score")
    figure.suptitle("Splice-donor classification by layer", y=.985, size=16, weight="bold")
    figure.text(.5, .89, "202 bases per window  •  200 held-out examples  •  Shading shows 95% group-bootstrap intervals",
                ha="center", size=9, color=SLATE)
    figure.legend(handles=[Line2D([], [], color=TEAL, marker="o", lw=1.8, label="Caduceus probe"),
                           Line2D([], [], color=SLATE, ls="--", lw=1.3, label="One-hot baseline")],
                  ncol=2, loc="upper center", bbox_to_anchor=(.5, .855), frameon=False, fontsize=9)
    save(figure, out, "performance_by_layer")


def baseline_figure(out, baseline):
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3.7))
    figure.subplots_adjust(top=.74, bottom=.18, wspace=.14)
    labels = [row["radius"] for row in baseline]
    x = np.arange(len(labels))
    for key, ax in zip(METRICS, axes):
        values, lo, hi = np.array([metrics(row, key) for row in baseline]).T
        ax.axhline(.5, color=SLATE, ls=":", lw=1)
        ax.errorbar(x, values, yerr=[np.maximum(values - lo, 0), np.maximum(hi - values, 0)], fmt="o-",
                    color=TEAL, lw=1.6, ms=4.2, capsize=3, elinewidth=1.15)
        ax.set_xticks(x, labels)
        ax.set_xlabel("Tested flank radius (bases per side)")
        style_scores(ax, key, .43)
    axes[0].set_ylabel("Held-out score")
    figure.suptitle("How much context does the one-hot baseline use?", y=.984, size=15, weight="bold")
    figure.text(.5, .866, "Same 200 held-out examples at every radius  •  Bars show 95% group-bootstrap intervals",
                ha="center", size=9, color=SLATE)
    save(figure, out, "one_hot_by_context")


def heatmaps(out, baseline, probes):
    radii = sorted({int(row["radius"]) for row in probes})
    layers = sorted({int(row["layer"]) for row in probes})
    lookup = {(int(row["radius"]), int(row["layer"])): row for row in probes}
    values = np.array([[float(lookup[r, layer]["auroc"]) for layer in layers] for r in radii])
    gains = np.array([[float(lookup[r, layer]["delta_auroc"]) for layer in layers] for r in radii])
    figure, axes = plt.subplots(2, 1, figsize=(10.6, 6.8), layout="constrained")
    figure.suptitle("AUROC across Caduceus layers and sequence contexts", fontsize=15, weight="bold")
    bound = max(np.ceil(np.abs(gains).max() * 10) / 10, .1)
    heat = [
        (values, "A   Caduceus AUROC", "viridis", {"vmin": min(.5, values.min()), "vmax": 1}),
        (gains, "B   AUROC difference from the matching one-hot baseline", "RdBu",
         {"norm": TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)}),
    ]
    for index, (ax, (matrix, title, cmap, norm)) in enumerate(zip(axes, heat)):
        image = ax.imshow(matrix, cmap=cmap, **norm, aspect="auto", interpolation="nearest")
        figure.colorbar(image, ax=ax, pad=.015, shrink=.85).ax.tick_params(labelsize=8)
        ax.set_title(title, loc="left", fontsize=11, weight="semibold")
        ax.set_xticks(np.arange(len(layers)), layers)
        ax.set_yticks(np.arange(len(radii)), [f"±{r}  ({2*r + 2} bp)" for r in radii])
        ax.set_ylabel("Radius (window size)")
        ax.set_xlabel("Caduceus layer")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for row, col in np.ndindex(matrix.shape):
            value = matrix[row, col]
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = .2126 * red + .7152 * green + .0722 * blue
            ax.text(col, row, f"{value:+.3f}" if index else f"{value:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if luminance < .47 else "#102030")
    base_scores = "  •  ".join(f"±{r}: {float(baseline[r]['auroc']):.3f}" for r in radii)
    axes[1].text(.5, -.27, "Matching one-hot AUROC   " + base_scores, transform=axes[1].transAxes,
                 ha="center", color=SLATE, size=8)
    save(figure, out, "layer_context_heatmaps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.output / "metrics.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    baseline = sorted((row for row in rows if row["method"] == "one_hot"), key=lambda row: int(row["radius"]))
    probes = [row for row in rows if row["method"] == "caduceus"]
    largest = max(int(row["radius"]) for row in baseline)
    layer_figure(args.output, baseline[-1], [row for row in probes if int(row["radius"]) == largest])
    baseline_figure(args.output, baseline)
    heatmaps(args.output, {int(row["radius"]): row for row in baseline}, probes)


if __name__ == "__main__":
    main()
