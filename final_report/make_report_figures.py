"""Build paper figures from the historical pilot and independent reserve outputs."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "presentation/figures/make_figures.py"
spec = importlib.util.spec_from_file_location("figure_source", source)
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)
plt = figures.plt


def main():
    out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)
    history = ROOT / "results/final_2026-12-09"
    with (history / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    probes = {(int(r["radius"]), int(r["layer"])): r for r in rows if r["method"] == "caduceus"}
    baseline = {int(r["radius"]): r for r in rows if r["method"] == "one_hot"}
    figures.use_fonts()
    contrasts = json.loads((history / "cross_context_contrasts.json").read_text())
    pilot = contrasts["caduceus_r100_layer1_minus_one_hot_r4"]
    reserve = json.loads((ROOT / "results/reserve_2026-12-13/metrics.json").read_text())
    delta = reserve["paired_probe_minus_baseline"]["auroc"]
    forest, ax = plt.subplots(figsize=(8.4, 2.6))
    forest.subplots_adjust(left=.28, right=.96, top=.94, bottom=.29)
    for i, (v, bounds, color) in enumerate([
        (delta["value"], delta["ci95"], figures.PURPLE),
        (pilot["delta_auroc"], pilot["paired_pointwise_95_ci"], figures.TEAL)
    ]):
        ax.errorbar(v, i, xerr=[[v-bounds[0]], [bounds[1]-v]], fmt="o",
                    color=color, lw=2, capsize=4, markersize=6)
    ax.axvline(0, color=figures.SLATE, linestyle="--", linewidth=1)
    ax.set(yticks=[0, 1], yticklabels=["Independent reserve", "Exploratory pilot"], ylim=(-.5, 1.5),
           xlim=(-.04, .04), xlabel="Paired AUROC difference (layer 1 minus one-hot)")
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for name, fig in {
        "depth": figures.by_layer(probes, baseline),
        "context": figures.by_radius(probes, baseline),
        "heatmap": figures.layer_radius(probes),
        "paired_contrast": forest,
    }.items():
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()

