"""Plot the expanded cohort only. Radius zero is the constant GT control."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(root):
    with (root / "metrics.csv").open() as source:
        data = {r["name"]: r for r in csv.DictReader(source)}
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.right":False,
                         "axes.spines.top":False,"axes.axisbelow":True})
    fig,(a,b) = plt.subplots(1,2,figsize=(8.2,3.65),layout="constrained")
    sizes = [800,2000,4000,8000]
    for ax in [a,b]:
        ax.grid(axis="y",color=".89")
        ax.set_ylabel("Test AUROC")
    def curve(ax, x, names, color, label, marker):
        vals,low,high = [[float(data[k]["auroc"+suffix]) for k in names]
                         for suffix in ("","_low","_high")]
        ax.fill_between(x,low,high,color=color,alpha=.12,linewidth=0)
        ax.plot(x,vals,color=color,marker=marker,ms=4,lw=1.6,label=label)
    for code,label,color,mark in [("layer1","Layer 1, ±100","#006c72","o"),
                                   ("r4","One-hot, ±4","#a64b00","s"),
                                   ("r100","One-hot, ±100","#60469a","^")]:
        curve(a,sizes,[f"{code}_n{n}" for n in sizes],color,label,mark)
    a.set_xticks(sizes)
    a.set_xlabel("Training examples")
    a.set_title("A   Training set size",loc="left",weight="bold",fontsize=11)
    a.legend(frameon=False,fontsize=9,loc="lower right")
    layers = list(range(17))
    curve(b,layers,[f"layer{i}_n8000" for i in layers],"#006c72","Caduceus","o")
    for code,label,color,style in [("r4","One-hot, ±4","#a64b00",":"),("r100","One-hot, ±100","#60469a","--")]:
        b.axhline(float(data[code+"_n8000"]["auroc"]),label=label,color=color,ls=style,lw=1.5)
    b.set_xticks(range(0,17,2))
    b.set_xlabel("Readout index (0 = embedding)")
    b.set_title("B   Full-window probes",loc="left",weight="bold",fontsize=11)
    b.legend(frameon=False,fontsize=9,loc="lower right")
    for ext in ("pdf","png"):
        fig.savefig(root/("expanded."+ext),dpi=320)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
