"""Score locked models once and evaluate predefined test contrasts."""
import csv
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from autosome_audit import draws, recurrence
from autosome_probe import CACHE, GRID, NV, NS, dna, features, model, read, require
from run_context_study import scores, bootstrap_metrics, METRICS

CURVES = ["oh4","oh100","r100_l1"]
SIZES = [800,2000,4000,8000,16000,32000,64000]


def write(path,records):
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def measures(y,p):
    return dict(zip(METRICS,scores(y,p,p>.5)))


def pair_rank(p):
    # Each donor precedes its own decoy. Compare only these neighbors and split ties.
    d=p[::2]-p[1::2]
    return np.mean((d>0)+.5*(d==0))


def predict(name):
    with np.load(CACHE/(name+"_fit.npz")) as fit:
        x = features(name,RAW,slice(NS,None)).astype(np.float64)
        linear = ((x-fit["mean"])/fit["scale"])@fit["coef"]+fit["intercept"]
    # A cache from a different fit must not silently supply test predictions.
    v = roc_auc_score(Y[NS:NV],linear[:NV-NS])
    require(abs(v-VAL[name]["auroc"])<1e-10,"Unexpected validation prediction")
    return expit(linear[NV-NS:])


def learning(job):
    name,seed = job
    # Shuffle whole pairs once per seed. Every larger prefix includes the smaller
    # samples and preserves class balance across all three classifiers.
    pairs = np.random.default_rng(seed).permutation(NS//2)
    order = np.column_stack((2*pairs,2*pairs+1)).ravel()
    train = features(name,RAW,order[:max(SIZES)])
    test = features(name,RAW,slice(NV,None)).astype(float)
    records = []
    with threadpool_limits(limits=1):
        warnings.simplefilter("error",ConvergenceWarning)
        for n in SIZES:
            scaler = StandardScaler()
            x = scaler.fit_transform(train[:n].astype(float))
            fit = model(VAL[name]["C"]).fit(x,Y[order[:n]])
            # Fold scaling into the coefficient vector for repeated evaluation.
            w = fit.coef_[0]/scaler.scale_
            p = expit(test@w + (fit.intercept_[0]-scaler.mean_@w))
            records.append(dict(name=name,seed=seed,n=n,**measures(Y[NV:],p)))
    print(name,seed,flush=True)
    return records


def resample(name):
    p = PROB[name]
    y = Y[NV:]
    # Reuse tested tie-aware weighted code in small chunks to bound RAM.
    # Indexing by GROUP gives every row in a resampled group the same multiplicity.
    samples = np.vstack([bootstrap_metrics(y,p,p>.5,c[:,GROUP]) for c in np.split(COUNTS,100)])
    unit = bootstrap_metrics(y,p,p>.5,np.ones((1,len(y))))[0]
    np.testing.assert_allclose(unit,scores(y,p,p>.5),atol=1e-12,rtol=0)
    return samples


def intervals(root,comparisons,points):
    names = sorted({v for pair in comparisons for v in pair})
    with ProcessPoolExecutor(3) as pool:
        samples = dict(zip(names,pool.map(resample,names)))
    records = []
    for a,b in comparisons+[(n,None) for n in names]:
        # The same draw indexes both classifiers. Subtract within each draw before
        # taking percentiles so the interval preserves their shared test-set variation.
        diff = samples[a]-samples[b] if b else samples[a]
        for i,key in enumerate(METRICS):
            val = points[a][key]-(points[b][key] if b else 0)
            lo,hi = np.quantile(diff[:,i],[.025,.975])
            # Divide each tail by the three planned AUROC contrasts, even if two coincide.
            adj = np.quantile(diff[:,i],[.025/3,1-.025/3]) if b and i==1 else ("","")
            records.append(dict(name=a,minus=b or "",metric=key,value=val,low=lo,high=hi,
                                simultaneous_low=adj[0],simultaneous_high=adj[1]))
    write(root/"intervals.csv",records)


def sensitivity(root,rows,names):
    test = rows[NV:]
    matches = recurrence(rows,4)
    pair_ok = ~matches.reshape(-1,2).any(axis=1)
    core = [r["sequence"][99:103] for r in test]
    core_match = np.array([a==b for a,b in zip(core[::2],core[1::2])])
    masks = {"no_r4_recurrence":pair_ok.repeat(2),"matched_core":core_match.repeat(2)}
    chrom = np.array([r["chromosome"] for r in test])
    masks.update({c:chrom==c for c in np.unique(chrom)})
    checks = []
    for subset,mask in masks.items():
        require(np.array_equal(mask[::2],mask[1::2]),"Incomplete pairs")
        for name in sorted(names):
            p = PROB[name][mask]
            checks.append(dict(subset=subset,examples=mask.sum(),name=name,
                               pair_rank=pair_rank(p),**measures(Y[NV:][mask],p)))
    write(root/"sensitivity.csv",checks)


def main(root):
    global RAW,Y,VAL,PROB,GROUP,COUNTS
    start = time.perf_counter()
    lock = json.loads((root/"validation.json").read_text())
    VAL = lock["fits"]
    comparisons = [tuple(lock["winners"]),("r100_l1","oh100"),("r100_l1","oh4")]
    rows = read(root)
    RAW = dna(rows)
    Y = np.array([int(r["label"]) for r in rows])
    PROB,points = {},{}
    for name in GRID:
        p = predict(name)
        PROB[name]=p
        points[name]=dict(name=name,C=VAL[name]["C"],validation=VAL[name]["auroc"],
                          pair_rank=pair_rank(p),**measures(Y[NV:],p))
    write(root/"metrics.csv",list(points.values()))
    np.savez(root/"test_predictions.npz",**PROB,labels=Y[NV:],ids=[r["example_id"] for r in rows[NV:]])
    sensitivity(root,rows,set(CURVES+lock["winners"]))
    print("Grid and controls complete",flush=True)
    GROUP,COUNTS = draws(rows[NV:])
    intervals(root,comparisons,points)
    print("Intervals complete",flush=True)
    with ProcessPoolExecutor(3) as pool:
        jobs = [(name,691100+s) for s in range(10) for name in CURVES]
        reps = [r for block in pool.map(learning,jobs) for r in block]
    write(root/"repeated.csv",reps)
    print("Evaluation seconds",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
