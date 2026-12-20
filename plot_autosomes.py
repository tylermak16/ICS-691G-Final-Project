"""Regenerate vector report figures from small, public result files only."""
import csv
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

TEAL, GOLD, PURPLE = "#006c72","#ae560d","#564393"
RADII = [4,8,16,32,100]
plt.rcParams.update({"pdf.fonttype":42, "font.size":10, "axes.axisbelow":True,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.titlesize":11})


def read(root,file):
    with (root/file).open() as f:
        return list(csv.DictReader(f))


def save(fig,root,name):
    fig.savefig(root/(name+".pdf"),bbox_inches="tight",pad_inches=.05)
    fig.savefig(root/(name+".png"),dpi=240,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def name(k):
    if k.startswith("oh"):
        return "One-hot ±"+k[2:]
    r,l=k[1:].split("_l")
    return f"Layer {l} ±{r}"


def main(root):
    m={r["name"]:float(r["auroc"]) for r in read(root,"metrics.csv")}
    win,base=json.loads((root/"validation.json").read_text())["winners"]
    layers=np.arange(17)
    matrix=np.array([[m[f"r{r}_l{i}"] for i in layers] for r in RADII])
    oh=np.array([m[f"oh{r}"] for r in RADII])
    fig,ax=plt.subplots(1,2,figsize=(8.5,3.25),layout="constrained")
    a,b=ax
    if (root/"depth_bands.csv").exists():
        bands={r["name"]:r for r in read(root,"depth_bands.csv")}
        lo,hi=[[float(bands[f"r100_l{i}"][k]) for i in range(1,17)] for k in ("low","high")]
        a.fill_between(layers[1:],lo,hi,color=TEAL,alpha=.22,lw=0)
        a.axhspan(float(bands["oh100"]["low"]),float(bands["oh100"]["high"]),color=GOLD,alpha=.15,lw=0)
    a.plot(layers[1:],matrix[-1,1:],color=TEAL,marker="o",ms=4,label="Caduceus ±100")
    a.axhline(m["oh100"],ls="--",lw=1.6,color=GOLD,label="One-hot ±100")
    a.set(xticks=[1,2,4,6,8,10,12,14,16],xlabel="Layer",ylabel="Test AUROC")
    a.set_title("A    Full-window probes",loc="left")
    b.plot(range(5),oh,marker="s",color=GOLD,label="One-hot",ms=4)
    for i,col,mark in [(1,TEAL,"o"),(8,PURPLE,"^")]:
        b.plot(range(5),matrix[:,i],marker=mark,color=col,ms=4,label=f"Layer {i}")
    b.set(xticks=range(5),xticklabels=RADII,xlabel="Flanking bases per side",ylabel="Test AUROC")
    b.set_title("B    Sequence context",loc="left")
    for ax in (a,b):
        ax.grid(axis="y",color=".89")
        ax.legend(frameon=False,fontsize=8.5,loc="best")
        ax.margins(y=.2)
    save(fig,root,"depth_context")
    # Omit invariant embedding from color scales so small differences remain visible.
    fig,axes=plt.subplots(2,1,figsize=(9.1,4.6),layout="constrained")
    for ax,z,title in zip(axes,[matrix[:,1:],matrix[:,1:]-oh[:,None]],
                          ["A    Test AUROC","B    Difference from one-hot at the same radius"]):
        diff=title.startswith("B")
        norm=TwoSlopeNorm(vmin=z.min(),vcenter=0,vmax=z.max()) if diff else None
        im=ax.imshow(z,cmap="RdBu" if diff else "viridis",aspect="auto",norm=norm)
        ax.set(xticks=range(16),xticklabels=range(1,17),yticks=range(5),
               yticklabels=RADII,ylabel="Radius")
        ax.set_title(title,loc="left")
        for (i,j),v in np.ndenumerate(z):
            r,g,b,_=im.cmap(im.norm(v))
            color="white" if (.21*r+.72*g+.07*b)<.51 else "#141414"
            ax.text(j,i,(f"{v:+.3f}" if diff and abs(v)>=.0005 else f"{abs(v):.3f}").replace("0.","."),
                    fontsize=8.4,ha="center",va="center",color=color)
        fig.colorbar(im,ax=ax,pad=.015,aspect=14)
    axes[1].set_xlabel("Caduceus layer")
    save(fig,root,"grid")
    reps=read(root,"repeated.csv")
    fig,a=plt.subplots(figsize=(7.7,3.05),layout="constrained")
    sizes=sorted({int(r["n"]) for r in reps})
    for k,col,mark in [("oh4",GOLD,"s"),("oh100",PURPLE,"^"),("r100_l1",TEAL,"o")]:
        arr=np.array([[float(r["auroc"]) for r in reps if int(r["n"])==n and r["name"]==k] for n in sizes])
        mean,sd=arr.mean(1),arr.std(1,ddof=1)
        a.plot(sizes+[120000],list(mean)+[m[k]],color=col,marker=mark,label=name(k),ms=4)
        a.fill_between(sizes,mean-sd,mean+sd,color=col,alpha=.16,lw=0)
    a.set_xscale("log",base=2)
    a.set_xticks(sizes+[120000],["800","2k","4k","8k","16k","32k","64k","120k"])
    a.set(xlabel="Training examples (log scale)",ylabel="Test AUROC")
    a.grid(axis="y",color=".89")
    a.legend(frameon=False,loc="best")
    save(fig,root,"learning")
    rows=[r for r in read(root,"intervals.csv") if r["metric"]=="auroc" and r["minus"]]
    # A validation winner can reproduce a planned fixed comparison exactly.
    rows=list({(r["name"],r["minus"]):r for r in rows}.values())
    fig,a=plt.subplots(figsize=(8.2,2.1),layout="constrained")
    labels=[]
    for i,r in enumerate(rows):
        val=float(r["value"])
        labels.append(name(r["name"])+"  −  "+name(r["minus"]))
        a.hlines(i,float(r["simultaneous_low"]),float(r["simultaneous_high"]),lw=1.4,color=PURPLE)
        a.hlines(i,float(r["low"]),float(r["high"]),lw=4,color=TEAL)
        a.plot(val,i,"o",color="black",ms=4)
    a.axvline(0,color="#606060",ls="--",lw=1)
    a.set(yticks=range(len(rows)),yticklabels=labels,ylim=(len(rows)-.5,-.5),xlabel="Paired test AUROC difference")
    a.grid(axis="x",color=".9")
    save(fig,root,"contrasts")


if __name__=="__main__":
    main(Path(sys.argv[1]))
