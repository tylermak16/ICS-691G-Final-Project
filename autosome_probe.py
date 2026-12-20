"""Fit on training chromosomes and freeze validation choices before test scoring."""
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from build_autosomes import CACHE, file_digest, require

DIGEST = "6092d5247fb94bdbd2e0ad21c236f8f86ace4e11946322ba0a9caebe6df1a3be"
NS, NV = 120000, 140000
RADII = [100,4,8,16,32]
BASE = ["oh0","oh4","oh8","oh16","oh32","oh100"]
PROBES = [f"r{r}_l{l}" for r in RADII for l in range(17)]
GRID = BASE + ["gc","outer"] + PROBES
CS = [.001,.01,.1,1.,10.,100.]


def read(root):
    require(file_digest(root/"dataset.tsv")==DIGEST,"Expected the pinned dataset")
    with (root/"dataset.tsv").open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    require([r["split"] for r in rows]==["train"]*NS+["validation"]*(NV-NS)+["test"]*60000,"Split")
    require(all(a["pair_id"]==b["pair_id"] and (a["label"],b["label"])==("1","0")
                for a,b in zip(rows[::2],rows[1::2])),"Pair order")
    return rows


def dna(rows):
    return np.frombuffer("".join(r["sequence"] for r in rows).encode(),np.uint8).reshape(-1,202)


def features(name,raw,idx):
    if name.startswith("r"):
        return np.load(CACHE/(name+".npy"),mmap_mode="r")[idx]
    x = raw[idx]
    if name=="gc":
        return np.stack([np.isin(half,list(b"GC")).mean(axis=1) for half in (x[:,:100],x[:,102:])],1)
    if name=="outer":
        crop = np.column_stack((x[:,:92],x[:,110:]))
    else:
        radius = int(name[2:])
        crop = x[:,100-radius:102+radius]
    return (crop[:,:,None]==np.frombuffer(b"ACGT",np.uint8)).reshape(len(x),-1)


def model(c):
    return LogisticRegression(C=c,solver="lbfgs",max_iter=2000,random_state=42)


def tune(name):
    t = time.perf_counter()
    with threadpool_limits(limits=1):
        warnings.simplefilter("error",ConvergenceWarning)
        x = np.array(features(name,RAW,slice(0,NV)),dtype=np.float64,order="C",copy=True)
        scale = StandardScaler(copy=False).fit(x[:NS])
        scale.transform(x)
        scores,iters,models = [],[],[]
        for c in CS:
            fit = model(c).fit(x[:NS],Y[:NS])
            scores.append(roc_auc_score(Y[NS:],fit.decision_function(x[NS:])))
            iters.append(int(fit.n_iter_[0]))
            models.append(fit)
        j = int(np.argmax(scores))
        # Save coefficients in standardized coordinates; no test features used.
        np.savez(CACHE/(name+"_fit.npz"),mean=scale.mean_,scale=scale.scale_,
                 coef=models[j].coef_[0],intercept=models[j].intercept_[0])
        rec = dict(name=name,C=CS[j],auroc=scores[j],scores=scores,iterations=iters,seconds=time.perf_counter()-t)
        (CACHE/(name+"_fit.json")).write_text(json.dumps(rec))
        print(name,CS[j],round(scores[j],6),iters,round(rec["seconds"],2),flush=True)
        return rec


def main(root):
    global RAW,Y
    rows = read(root)[:NV]
    RAW = dna(rows)
    Y = np.array([int(r["label"]) for r in rows])
    del rows
    records = {}
    with ProcessPoolExecutor(int(os.getenv("PROBE_JOBS","4"))) as pool:
        for radius in [None]+RADII:
            if radius:
                while not (root/f"features_{radius}.json").exists():
                    time.sleep(3)
            todo = [k for k in GRID if (k.startswith(f"r{radius}_") if radius else not k.startswith("r"))]
            pending = []
            for name in todo:
                saved = CACHE/(name+"_fit.json")
                if saved.exists() and (CACHE/(name+"_fit.npz")).exists():
                    records[name]=json.loads(saved.read_text())
                else:
                    pending.append(name)
            for rec in pool.map(tune,pending):
                records[rec["name"]]=rec
    winners = [max(names,key=lambda k:records[k]["auroc"]) for names in (PROBES,BASE)]
    (root/"validation.json").write_text(json.dumps(dict(winners=winners,C=CS,fits=records),indent=2))
    print("Selected by validation",winners)


if __name__=="__main__":
    main(Path(sys.argv[1]))
