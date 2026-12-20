"""Matched learning curves and depth sweep on the expanded chr21 split."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from caduceus import load_model, gpu_memory
from dataset import file_digest, sequence_key
from run_context_study import (METRICS, bootstrap_metrics, cluster_weights, scores,
                               verify_layer_order_on_next_pass, one_hot, fit_probe)
from run_experiment import extract_layers


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(out, pilot, reserve):
    start = perf_counter()
    old = Path("results/final_2026-12-09")
    cfg = json.loads((old / "config.json").read_text())
    if (file_digest(out / "dataset.tsv") != "2826deaf6a72391a5d7fcb6a724a09b13e7e2146cd80ae7466209a01b532199b"
            or file_digest(pilot) != cfg["dataset_sha256"]
            or file_digest(reserve) != json.loads((old/"audit.json").read_text())["reserved"]["sha256"]):
        raise ValueError("Unexpected cohort")
    rows = read(out / "dataset.tsv")
    test = [r for r in rows if r["split"] == "test"]
    # Keep matched pairs intact. Every prefix uses the same held-out rows.
    pairs = np.array([i for i,r in enumerate(rows) if r["split"] == "train"]).reshape(-1,2)
    assert all(rows[a]["pair_id"] == rows[b]["pair_id"] for a,b in pairs)
    np.random.default_rng(20261214).shuffle(pairs)
    tr = pairs.ravel()
    te = [i for i,r in enumerate(rows) if r["split"] == "test"]
    weights, groups = cluster_weights(test, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    y = np.array([int(r["label"]) for r in rows])
    yt = y[te]
    assert np.all(weights @ yt == weights @ (1-yt))
    history = read(pilot) + read(reserve)
    keys = {sequence_key(r["sequence"]) for r in history}
    genes = {r["gene_id"] for r in history}
    info = dict(test_groups=groups, test_genes=len({r["gene_id"] for r in test}),
                test_rows_in_historical_genes=sum(r["gene_id"] in genes for r in test),
                test_full_matches_history=sum(sequence_key(r["sequence"]) in keys for r in test),
                order_seed=20261214, bootstrap_seed=cfg["bootstrap_seed"], draws=len(weights))
    predictions = dict(labels=yt, example_ids=[r["example_id"] for r in test], train_indices=tr)
    results, contrasts, cache = [], [], {}

    def record(table, name, point, draws):
        row = {"name": name}
        for k,m in enumerate(METRICS):
            lo, hi = np.quantile(draws[:,k], [.025,.975])
            row.update({m:point[k], m+"_low":lo, m+"_high":hi})
        table.append(row)

    def fit(x, method, n):
        idx = np.r_[tr[:n],te]
        prob, pred = fit_probe(x[idx],y[idx],np.arange(len(idx)) < n,cfg["logistic_regression"])
        name = f"{method}_n{n}"
        point = scores(yt,prob,pred)
        draws = np.vstack([bootstrap_metrics(yt,prob,pred,w) for w in np.array_split(weights,20)])
        np.testing.assert_allclose(bootstrap_metrics(yt,prob,pred,np.ones((1,len(te))))[0],point)
        record(results,name,point,draws)
        cache[name] = (point,draws)
        predictions[name+"_probability"] = prob
        predictions[name+"_predicted"] = pred
        print(name, point, flush=True)

    sizes = [800,2000,4000,8000]
    full = [r["sequence"] for r in rows]
    tokenizer, model, _ = load_model()
    info["layer_check"] = verify_layer_order_on_next_pass(model)
    t = perf_counter()
    features = extract_layers(model,tokenizer,full,100,cfg["batch_size"])
    info.update(extraction_seconds=perf_counter()-t, gpu=gpu_memory())
    assert info["layer_check"]["hook_verified"] and not any(p.requires_grad or p.grad is not None for p in model.parameters())
    assert np.all(features[0] == features[0,0])
    for layer,x in enumerate(features):
        for n in (sizes if layer == 1 else [8000]):
            fit(x,f"layer{layer}",n)
    for radius in cfg["baseline_radii"]:
        crops = [s[100-radius:102+radius] for s in full]
        x = one_hot(np.array(list(map(list,crops))))
        for n in sizes:
            seen = {crops[i] for i in tr[:n]}
            info[f"matches_r{radius}_n{n}"] = sum(crops[i] in seen for i in te)
            fit(x,f"r{radius}",n)
    # Subtract before taking quantiles to preserve paired test resampling.
    for a,b in [("r100_n8000","r100_n800"),("r4_n8000","r4_n800"),("layer1_n8000","layer1_n800"),
                ("layer1_n8000","r4_n8000"),("layer1_n8000","r100_n8000"),("r4_n8000","r100_n8000")]:
        record(contrasts,a+" minus "+b,*(i-j for i,j in zip(cache[a],cache[b])))
    write(out/"metrics.csv",results)
    write(out/"paired.csv",contrasts)
    np.savez_compressed(out/"test_predictions.npz",**predictions)
    info["analysis_seconds"] = perf_counter()-start
    (out/"run.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(*map(Path,sys.argv[1:]))
