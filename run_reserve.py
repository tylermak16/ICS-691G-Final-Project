"""Evaluate the fixed layer-1 versus short one-hot contrast on the independent reserve."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from caduceus import load_model, gpu_memory
from dataset import file_digest
from run_context_study import (METRICS, bootstrap_metrics, cluster_weights, fit_probe,
                               one_hot, scores, verify_layer_order_on_next_pass)
from run_experiment import extract_layers


def read_rows(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"Dataset digest mismatch: {path}")
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pilot", "reserve", "config", "audit", "out"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    start = perf_counter()
    pilot = read_rows(args.pilot, config["dataset_sha256"])
    reserve = read_rows(args.reserve, audit["reserved"]["sha256"])
    training = [row for row in pilot if row["split"] == "train"]
    if not audit["reserved"]["no_shared_genes_sequences_or_overlapping_windows_with_pilot"]:
        raise ValueError("Expected prior reserve isolation audit")
    if len(training) != 800 or len(reserve) != 200:
        raise ValueError("Unexpected fixed split sizes")
    rows = training + reserve
    y = np.array([int(row["label"]) for row in rows])
    train = np.arange(len(rows)) < len(training)
    y_test = y[~train]
    weights, groups = cluster_weights(reserve, config["bootstrap_draws"], config["bootstrap_seed"])
    if not np.all(weights @ y_test == weights @ (1 - y_test)):
        raise ValueError("Bootstrap draws must preserve matched pairs")

    full = [row["sequence"] for row in rows]
    short = [seq[96:106] for seq in full]
    if any(seq[4:6] != "GT" for seq in short):
        raise ValueError("Missing centered GT")
    # Fit the scalers and classifiers on the original 800 training rows only.
    with threadpool_limits(limits=1):
        base = fit_probe(one_hot(np.array([list(seq) for seq in short])),
                         y, train, config["logistic_regression"])
        torch.cuda.reset_peak_memory_stats()
        tokenizer, model, loading = load_model()
        layer_check = verify_layer_order_on_next_pass(model)
        vectors = extract_layers(model, tokenizer, full, 100, config["batch_size"])
        if not layer_check.get("hook_verified") or any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise RuntimeError("Expected verified frozen representations")
        probe = fit_probe(vectors[1], y, train, config["logistic_regression"])

    base_point, probe_point = scores(y_test, *base), scores(y_test, *probe)
    base_draws = bootstrap_metrics(y_test, *base, weights)
    probe_draws = bootstrap_metrics(y_test, *probe, weights)

    def records(point, draws):
        ranges = np.quantile(draws, [.025, .975], axis=0).T
        return {key: {"value": float(point[i]), "ci95": ranges[i].tolist()}
                for i, key in enumerate(METRICS)}

    training_crops = set(short[:len(training)])
    report = {
        "protocol": "One fixed pilot-selected contrast before scoring the untouched reserve",
        "pilot_sha256": config["dataset_sha256"],
        "reserve_sha256": audit["reserved"]["sha256"],
        "training_examples": len(training), "reserve_examples": len(reserve),
        "reserve_genes": len({row["gene_id"] for row in reserve}), "bootstrap_groups": groups,
        "bootstrap_draws": config["bootstrap_draws"], "bootstrap_seed": config["bootstrap_seed"],
        "one_hot_radius4": records(base_point, base_draws),
        "caduceus_layer1_radius100": records(probe_point, probe_draws),
        "paired_probe_minus_baseline": records(probe_point - base_point, probe_draws - base_draws),
        "same_exact_short_crop_in_training": sum(seq in training_crops for seq in short[len(training):]),
        "layer_check": layer_check, "loading": loading, "gpu": torch.cuda.get_device_name(),
        "gpu_memory": gpu_memory(), "wall_seconds": perf_counter() - start,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "test_predictions.npz", labels=y_test,
                        example_ids=[row["example_id"] for row in reserve],
                        baseline_probability=base[0], baseline_predicted=base[1],
                        probe_probability=probe[0], probe_predicted=probe[1])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

