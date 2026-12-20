"""Check saved probabilities, all test scores and paired AUROC bounds."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from autosome_probe import read, NV, BASE, PROBES, GRID, require
from autosome_audit import draws


def rank_auc(p,y,group,counts):
    # Ascending order: each positive beats all negatives in preceding score bins.
    order=np.argsort(p)
    bins=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    g=group[order]
    pos=y[order]
    auc=[]
    for block in np.array_split(counts,100):
        mass=block[:,g].astype(float)
        a=np.add.reduceat(mass*pos,bins,axis=1)
        b=np.add.reduceat(mass*(1-pos),bins,axis=1)
        wins=(a*(np.cumsum(b,axis=1)-.5*b)).sum(axis=1)
        auc.extend(wins/(a.sum(axis=1)*b.sum(axis=1)))
    return np.array(auc)


def main(root):
    rows=read(root)[NV:]
    validation=json.loads((root/"validation.json").read_text())
    v=validation["fits"]
    require(validation["winners"]==[max(grid,key=lambda k:max(v[k]["scores"])) for grid in (PROBES,BASE)],"Winner")
    with np.load(root/"test_predictions.npz") as data:
        y=data["labels"]
        np.testing.assert_array_equal(data["ids"],[r["example_id"] for r in rows])
        np.testing.assert_array_equal(y,[int(r["label"]) for r in rows])
        with (root/"metrics.csv").open() as stream:
            metrics={r["name"]:r for r in csv.DictReader(stream)}
        require(set(metrics)==set(GRID),"Incomplete grid")
        for name,row in metrics.items():
            p=data[name]
            require(float(row["C"])==validation["C"][int(np.argmax(v[name]["scores"]))],"C mismatch")
            np.testing.assert_allclose([float(row[k]) for k in ("accuracy","auroc","average_precision")],
                [accuracy_score(y,p>.5),roc_auc_score(y,p),average_precision_score(y,p)],atol=1e-12,rtol=0)
        group,counts=draws(rows)
        cache={}
        with (root/"intervals.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["metric"]!="auroc" or not row["minus"]:
                    continue
                a,b=row["name"],row["minus"]
                for name in (a,b):
                    if name not in cache:
                        cache[name]=rank_auc(data[name],y,group,counts)
                bounds=np.quantile(cache[a]-cache[b],[.025,.975,.025/3,1-.025/3])
                np.testing.assert_allclose(bounds,[float(row[k]) for k in
                    ("low","high","simultaneous_low","simultaneous_high")],atol=1e-12,rtol=0)
    with (root/"repeated.csv").open() as stream:
        keys={(r["name"],r["n"],r["seed"]) for r in csv.DictReader(stream)}
    require(len(keys)==210,"Missing repeats")
    print("Verified model selection, prediction alignment, 93 score rows, paired AUROC intervals and 210 repeat keys.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
