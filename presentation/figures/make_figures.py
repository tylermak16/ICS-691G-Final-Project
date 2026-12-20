"""Render the presentation's figures from the saved December 9 metrics."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import NullLocator
import numpy as np


TEAL = "#00746C"
SLATE = "#46525E"
PURPLE = "#754394"
INK = "#24313A"
GRID = "#DEE4E8"


def use_fonts():
    for folder in (Path("C:/Windows/Fonts"), Path("/mnt/c/Windows/Fonts")):
        if (folder / "arial.ttf").is_file():
            for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf"):
                path = folder / name
                if path.is_file():
                    font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = "Arial"
            break
    plt.rcParams.update({
        "font.size": 12, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": .8, "svg.fonttype": "path",
    })


def chart_axes(ax, xlabel, ylim, ticks):
    ax.set(xlabel=xlabel, ylabel="Held-out AUROC", ylim=ylim, yticks=ticks)
    ax.tick_params(direction="out", length=4, width=.75, pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=.65)
    ax.set_axisbelow(True)


def by_layer(probe, baseline):
    radius = 100
    layers = sorted(layer for r, layer in probe if r == radius)
    rows = [probe[radius, layer] for layer in layers]
    scores = [float(row["auroc"]) for row in rows]
    lo = [float(row["auroc_ci_low"]) for row in rows]
    hi = [float(row["auroc_ci_high"]) for row in rows]
    one_hot = baseline[radius]
    base = float(one_hot["auroc"])

    fig, ax = plt.subplots(figsize=(11.50, 4.43))
    fig.subplots_adjust(left=.084, right=.984, bottom=.155, top=.88)
    ax.axhspan(float(one_hot["auroc_ci_low"]), float(one_hot["auroc_ci_high"]),
               color=SLATE, alpha=.10, linewidth=0)
    ax.fill_between(layers, lo, hi, color=TEAL, alpha=.19, linewidth=0)
    ax.plot(layers, scores, color=TEAL, marker="o", ms=5.2, lw=2,
            label="Caduceus probe")
    ax.axhline(base, color=SLATE, linestyle=(0, (5, 3)), lw=1.45,
               label=f"One-hot baseline ({base:.3f})")
    for layer, offset, align in [(0, (6, 11), "left"), (1, (9, 6), "left"),
                                 (8, (0, -20), "center")]:
        ax.annotate(f"{scores[layer]:.3f}", (layer, scores[layer]), textcoords="offset points",
                    xytext=offset, ha=align, color=TEAL, fontsize=12, fontweight="bold")
    ax.set(xlim=(-.40, 16.4), xticks=range(0, 17, 2))
    chart_axes(ax, "Caduceus layer", (.44, 1.018), np.arange(.5, 1.01, .1))
    ax.legend(loc="lower left", bbox_to_anchor=(-.012, 1.018), ncol=2, frameon=False,
              handlelength=2.35, columnspacing=1.5, fontsize=12)
    fig.text(.984, .938, "Shaded bands show pointwise 95% group-bootstrap intervals",
             ha="right", va="center", color=SLATE, fontsize=10.5)
    return fig


def by_radius(probe, baseline):
    radii = sorted({r for r, _ in probe})
    traces = [
        ("One-hot", baseline, SLATE, "s", (0, (4, 3)), "white"),
        ("Layer 1", {r: probe[r, 1] for r in radii}, TEAL, "o", "-", TEAL),
        ("Layer 8", {r: probe[r, 8] for r in radii}, PURPLE, "^", "-", PURPLE),
    ]
    fig, ax = plt.subplots(figsize=(8.40, 4.51))
    fig.subplots_adjust(left=.107, right=.839, bottom=.156, top=.944)
    ax.set_xscale("log", base=2)
    ax.set(xlim=(3.55, 111), xticks=radii, xticklabels=[str(r) for r in radii])
    ax.xaxis.set_minor_locator(NullLocator())
    chart_axes(ax, "Flank radius (nt per side, log scale)", (.72, 1.015),
               np.arange(.75, 1.001, .05))
    for name, rows, color, marker, line, face in traces:
        scores = [float(rows[r]["auroc"]) for r in radii]
        ax.plot(radii, scores, color=color, linestyle=line, linewidth=1.8,
                marker=marker, markersize=7 if name == "One-hot" else 5.5,
                markerfacecolor=face, markeredgewidth=1.25)
        ax.annotate(name, (radii[-1], scores[-1]), xytext=(14, 0),
                    textcoords="offset points", ha="left", va="center",
                    color=color, fontsize=12.5, fontweight="bold")
    return fig


def layer_radius(probe):
    radii = sorted({r for r, _ in probe})
    layers = sorted({layer for _, layer in probe})
    sequential = LinearSegmentedColormap.from_list("teal", ["#EDF4F2", "#087469", "#004A43"])
    diverging = LinearSegmentedColormap.from_list("paired", ["#983852", "#FAF7F7", "#1F598C"])
    panels = [
        ("auroc", "A   Caduceus AUROC", sequential, {"vmin": .50, "vmax": 1.0},
         [.50, .75, 1.00]),
        ("delta_auroc", "B   ΔAUROC vs. radius-matched one-hot", diverging,
         {"norm": TwoSlopeNorm(vmin=-.16, vcenter=0, vmax=.16)},
         [-.16, 0, .16]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11.50, 4.70))
    fig.subplots_adjust(left=.079, right=.967, top=.92, bottom=.11, hspace=.57)
    for ax, (key, title, cmap, limits, ticks) in zip(axes, panels):
        values = np.array([[float(probe[radius, layer][key]) for layer in layers]
                           for radius in radii])
        image = ax.pcolormesh(np.arange(len(layers) + 1) - .5,
                              np.arange(len(radii) + 1) - .5, values, cmap=cmap,
                              linewidth=0, **limits)
        is_delta = key == "delta_auroc"
        bar = fig.colorbar(image, ax=ax, shrink=.99, pad=.015, aspect=11, ticks=ticks,
                           extend="both" if is_delta else "neither")
        bar.solids.set_rasterized(False)
        bar.ax.tick_params(labelsize=9, width=.6, length=3)
        bar.outline.set_visible(False)
        ax.invert_yaxis()
        ax.set(title=title, xticks=layers, yticks=np.arange(len(radii)),
               yticklabels=[f"±{r} nt" for r in radii])
        ax.title.set_position((0, 1))
        ax.title.set_horizontalalignment("left")
        ax.title.set_fontweight("bold")
        ax.tick_params(length=0, labelsize=10)
        ax.spines[:].set_visible(False)
        for (r, layer), value in np.ndenumerate(values):
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = .213 * red + .715 * green + .072 * blue
            label = f"{value:+.3f}" if is_delta else f"{value:.2f}"
            ax.text(layer, r, label.replace("-", "−"), ha="center", va="center",
                    fontsize=8.3, color="white" if luminance < .48 else INK)
    axes[-1].set_xlabel("Caduceus layer", labelpad=5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[2]
    parser.add_argument("--metrics", type=Path,
                        default=project / "results/final_2026-12-09/metrics.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--png", action="store_true", help="Also save PNG copies")
    args = parser.parse_args()
    with args.metrics.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    baseline = {int(row["radius"]): row for row in rows if row["method"] == "one_hot"}
    probe = {(int(row["radius"]), int(row["layer"])): row
             for row in rows if row["method"] == "caduceus"}
    args.output.mkdir(parents=True, exist_ok=True)
    use_fonts()
    for name, fig in {
        "auroc_by_layer": by_layer(probe, baseline),
        "auroc_by_radius": by_radius(probe, baseline),
        "layer_radius_heatmap": layer_radius(probe),
    }.items():
        fig.savefig(args.output / f"{name}.svg", metadata={"Date": None})
        if args.png:
            fig.savefig(args.output / f"{name}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()


