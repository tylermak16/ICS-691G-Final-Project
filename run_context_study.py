"""Run matched-radius one-hot and Caduceus probes on a pinned pilot split."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import sklearn
import torch
import transformers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from caduceus import CONFIG, gpu_memory, load_model
from dataset import file_digest
from run_experiment import extract_layers


METRICS = ("accuracy", "auroc", "average_precision")
CROSS_CONTEXT_PAIRS = (
    ("caduceus_r100_layer1", "caduceus_r4_layer1"),
    ("caduceus_r100_layer1", "one_hot_r4"),
    ("caduceus_r4_layer8", "caduceus_r100_layer8"),
)


def scores(y, probabilities, predicted):
    return np.array([accuracy_score(y, predicted), roc_auc_score(y, probabilities),
                     average_precision_score(y, probabilities)])


def fit_probe(x, y, train, model_config):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    parameters = {key: model_config[key] for key in ("C", "solver", "max_iter", "random_state")}
    model = make_pipeline(StandardScaler(), LogisticRegression(**parameters))
    model.fit(x[train], y[train])
    return model.predict_proba(x[~train])[:, 1], model.predict(x[~train])


def one_hot(bases):
    return (bases[:, :, None] == np.array(list("ACGT"))).reshape(len(bases), -1).astype(np.float64)


def cluster_weights(rows, draws, seed):
    parent = {row["gene_id"]: row["gene_id"] for row in rows}

    def root(gene):
        while gene != parent[gene]:
            parent[gene] = parent[parent[gene]]
            gene = parent[gene]
        return gene

    largest_end = -1
    previous = None
    for row in sorted(rows, key=lambda row: int(row["window_start_0based"])):
        start, end = (int(row[key]) for key in ("window_start_0based", "window_end_0based_exclusive"))
        gene = row["gene_id"]
        if start < largest_end:
            parent[root(gene)] = root(previous)
        if end > largest_end:
            largest_end, previous = end, gene
    clusters, inverse = np.unique([root(row["gene_id"]) for row in rows], return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(clusters), np.repeat(1 / len(clusters), len(clusters)), draws)
    return counts[:, inverse], len(clusters)


def bootstrap_metrics(y, probabilities, predicted, weights):
    """Weighted accuracy, trapezoidal ROC AUC, and non-interpolated AP with exact ties."""
    order = np.argsort(-probabilities, kind="stable")
    # A threshold includes all tied scores together. Pool them before accumulating
    # counts so the original donor-first row order cannot break ties.
    starts = np.r_[0, np.flatnonzero(np.diff(probabilities[order])) + 1]
    ordered_weights = weights[:, order]
    positive = np.add.reduceat(ordered_weights * y[order], starts, axis=1)
    negative = np.add.reduceat(ordered_weights * (1 - y[order]), starts, axis=1)
    tp = positive.cumsum(axis=1)
    fp = negative.cumsum(axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    previous_tp = tp - positive
    accuracy = (weights * (predicted == y)).sum(axis=1) / weights.sum(axis=1)
    # A negative ranks below all previous positives and ties the positives in its bin.
    # Averaging the two cumulative counts gives each tie half credit.
    auroc = (negative * (tp + previous_tp)).sum(axis=1) / (2 * tp[:, -1] * fp[:, -1])
    ap = (positive * precision).sum(axis=1) / tp[:, -1]
    return np.column_stack((accuracy, auroc, ap))


def verify_layer_order_on_next_pass(model):
    observed = {}
    hooks = []
    report = {}

    def capture(index, from_block=False):
        def record(_, _inputs, output):
            observed[index] = output[0] if from_block else output
        return record

    hooks.append(model.backbone.embeddings.register_forward_hook(capture(0)))
    for index, block in enumerate(model.backbone.layers[:-1], 1):
        hooks.append(block.register_forward_hook(capture(index, from_block=True)))

    def check(_, _inputs, output):
        states = output.hidden_states
        if not all(states[index] is tensor for index, tensor in observed.items()) or len(observed) != 16:
            raise RuntimeError("Reported hidden states do not align with embeddings and mixer outputs")
        if states[16] is not output.last_hidden_state:
            raise RuntimeError("State 16 must be the final normalized hidden state")
        report.update(hook_verified=True, embedding_and_mixer_indices=sorted(observed),
                      final_state_index=16, sample_tensor_shape=list(states[16].shape),
                      dtype=str(states[16].dtype), device=str(states[16].device))
        observed.clear()
        for hook in hooks:
            hook.remove()

    hooks.append(model.register_forward_hook(check))
    return report


def duplicate_audit(crops, rows):
    train_labels = defaultdict(set)
    for sequence, row in zip(crops, rows):
        if row["split"] == "train":
            train_labels[sequence].add(row["label"])
    test_rows = [row for row in rows if row["split"] == "test"]
    test_crops = [sequence for sequence, row in zip(crops, rows) if row["split"] == "test"]
    matched = [row for row, sequence in zip(test_rows, test_crops) if sequence in train_labels]
    matched_pairs = {row["pair_id"] for row in matched}
    retained = np.array([row["pair_id"] not in matched_pairs for row in test_rows])
    return {
        "test_rows_with_exact_crop_in_training": len(matched), "matched_test_pairs_affected": len(matched_pairs),
        "test_rows_remaining_after_excluding_entire_affected_pairs": int(retained.sum()),
        "distinct_test_crops": len(set(test_crops)),
    }, retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "dataset", "checkpoint-metrics", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if file_digest(args.dataset) != cfg["dataset_sha256"]:
        raise ValueError("Expected the original validated dataset, in its original order")
    with args.dataset.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    train = np.array([row["split"] == "train" for row in rows])
    y = np.array([int(row["label"]) for row in rows])
    y_test = y[~train]
    test_rows = [row for row in rows if row["split"] == "test"]
    weights, clusters = cluster_weights(test_rows, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    if not np.all((weights @ y_test) == (weights @ (1 - y_test))):
        raise ValueError("The resampling groups must keep balanced matched pairs together")

    baseline, probes, controls, duplicate_counts, retained = {}, {}, {}, {}, {}
    timing = {}
    center = cfg["original_radius"]
    all_crops = {
        radius: [row["sequence"][center - radius:center + radius + 2] for row in rows]
        for radius in cfg["baseline_radii"]
    }

    with threadpool_limits(limits=1):
        stage = time.perf_counter()
        for radius, crops in all_crops.items():
            if any(len(seq) != 2 * radius + 2 or seq[radius:radius + 2] != "GT" for seq in crops):
                raise ValueError(f"Invalid crop at radius {radius}")
            duplicate_counts[radius], retained[radius] = duplicate_audit(crops, rows)
            baseline[radius] = fit_probe(one_hot(np.array([list(seq) for seq in crops])), y, train, cfg["logistic_regression"])
        full = np.array([list(seq) for seq in all_crops[center]])
        left, right = full[:, :center], full[:, center + 2:]
        gc = np.column_stack([np.isin(half, ["G", "C"]).mean(axis=1) for half in (left, right)])
        flanks = np.concatenate([left[:, :-8], right[:, 8:]], axis=1)
        for name, features in (("gc_only", gc), ("outside_radius8_one_hot", one_hot(flanks))):
            controls[name] = fit_probe(features, y, train, cfg["logistic_regression"])
        timing["one_hot_and_controls_seconds"] = time.perf_counter() - stage
        print("Fitted all baseline contexts and both shortcut controls.", flush=True)

        stage = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        tokenizer, model, loading = load_model()
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Expected a frozen model in evaluation mode")
        layer_check = verify_layer_order_on_next_pass(model)
        timing["model_load_seconds"] = time.perf_counter() - stage
        for radius in (center, *(r for r in cfg["probe_radii"] if r != center)):
            stage = time.perf_counter()
            features = extract_layers(model, tokenizer, all_crops[radius], radius, cfg["batch_size"])
            inference_seconds = time.perf_counter() - stage
            if not np.array_equal(features[0], np.broadcast_to(features[0, 0], features[0].shape)):
                raise RuntimeError(f"Expected identical token embeddings for the centered G at radius {radius}")
            probes[radius] = [fit_probe(x, y, train, cfg["logistic_regression"]) for x in features]
            timing[f"radius_{radius}"] = {"extraction_seconds": inference_seconds,
                                          "probe_seconds": time.perf_counter() - stage - inference_seconds,
                                          "forward_batches": math.ceil(len(rows) / cfg["batch_size"]),
                                          "features_shape": list(features.shape)}
            print(f"Radius {radius}: {len(probes[radius])} probes in {time.perf_counter() - stage:.2f} s.", flush=True)
        if not layer_check.get("hook_verified") or any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise RuntimeError("Layer mapping or frozen-weight verification failed")

    stage = time.perf_counter()
    baseline_samples = {r: bootstrap_metrics(y_test, *prediction, weights) for r, prediction in baseline.items()}
    baseline_points = {r: scores(y_test, *prediction) for r, prediction in baseline.items()}
    work = [("one_hot", r, None, pred) for r, pred in sorted(baseline.items())]
    work += [("caduceus", r, layer, pred) for r, layers in sorted(probes.items()) for layer, pred in enumerate(layers)]
    work += [(name, center, None, pred) for name, pred in controls.items()]
    records, predictions, sensitivity = [], {}, []
    contrast_names = {name for pair in CROSS_CONTEXT_PAIRS for name in pair}
    contrast_scores = {}
    for method, radius, layer, (probabilities, predicted) in work:
        point = scores(y_test, probabilities, predicted)
        samples = bootstrap_metrics(y_test, probabilities, predicted, weights)
        if not np.allclose(bootstrap_metrics(y_test, probabilities, predicted, np.ones((1, len(y_test)))), point):
            raise RuntimeError("Weighted metrics do not match scikit-learn")
        reference = center if method == "one_hot" else radius
        delta = point - baseline_points[reference]
        paired = samples - baseline_samples[reference]
        low, high = np.quantile(samples, [0.025, 0.975], axis=0)
        delta_low, delta_high = np.quantile(paired, [0.025, 0.975], axis=0)
        record = {"method": method, "radius": radius, "input_length": 2 * radius + 2,
                  "layer": layer, "test_examples": len(y_test), "baseline_reference_radius": reference}
        for index, key in enumerate(METRICS):
            record.update({key: point[index], f"{key}_ci_low": low[index], f"{key}_ci_high": high[index],
                           f"delta_{key}": delta[index], f"delta_{key}_ci_low": delta_low[index],
                           f"delta_{key}_ci_high": delta_high[index]})
        records.append(record)
        name = f"{method}_r{radius}" + (f"_layer{layer}" if layer is not None else "")
        if name in contrast_names:
            # Keep AUROC draws in their original order for paired differences.
            contrast_scores[name] = (point[1], samples[:, 1].copy())
        predictions[f"{name}_probability"] = probabilities
        predictions[f"{name}_predicted"] = predicted
        keep = retained[radius]
        if radius > 0 and 0 < keep.sum() < len(keep):
            point_clean = scores(y_test[keep], probabilities[keep], predicted[keep])
            sensitivity.append({"method": method, "radius": radius, "layer": layer, "test_examples": int(keep.sum()),
                                **dict(zip(METRICS, point_clean))})
    contrasts = {
        "note": "Exploratory cross-context comparisons on the reused pilot test split. "
                "Paired group-bootstrap percentile 95% intervals; fixed fitted models.",
    }
    for left, right in CROSS_CONTEXT_PAIRS:
        if left in contrast_scores and right in contrast_scores:
            left_point, left_draws = contrast_scores[left]
            right_point, right_draws = contrast_scores[right]
            contrasts[f"{left}_minus_{right}"] = {
                "delta_auroc": float(left_point - right_point),
                "paired_pointwise_95_ci": np.quantile(
                    left_draws - right_draws, [0.025, 0.975]
                ).tolist(),
            }
    timing["bootstrap_seconds"] = time.perf_counter() - stage

    checkpoint = json.loads(args.checkpoint_metrics.read_text(encoding="utf-8"))
    drifts = {}
    for record in records:
        if record["radius"] != center or record["method"] not in {"one_hot", "caduceus"}:
            continue
        earlier = checkpoint["baseline"] if record["method"] == "one_hot" else checkpoint["layers"][record["layer"]]
        key = "one_hot" if record["layer"] is None else f'layer{record["layer"]}'
        drifts[key] = {metric: abs(record[metric] - earlier[metric]) for metric in METRICS}
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, values in (("metrics.csv", records), ("duplicate_sensitivity.csv", sensitivity)):
        if values:
            with (args.out / filename).open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
    np.savez_compressed(args.out / "test_predictions.npz", labels=y_test,
                        example_ids=[row["example_id"] for row in test_rows], **predictions)
    if len(contrasts) > 1:
        (args.out / "cross_context_contrasts.json").write_text(
            json.dumps(contrasts, indent=2) + "\n", encoding="utf-8"
        )
    metadata = {
        "dataset_sha256": cfg["dataset_sha256"], "checkpoint_metrics_sha256": file_digest(args.checkpoint_metrics),
        "train_examples": int(train.sum()), "test_examples": len(y_test),
        "test_genes": len({row["gene_id"] for row in test_rows}), "test_gene_overlap_clusters": clusters,
        "bootstrap": {"draws": cfg["bootstrap_draws"], "seed": cfg["bootstrap_seed"],
                      "interval": "pointwise percentile 95%; resample whole test gene/overlap groups; fixed fitted models"},
        "duplicate_crops": duplicate_counts, "model": CONFIG, "checkpoint_loading": loading,
        "frozen_parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": 0,
        "layer_index_verification": layer_check, "no_special_tokens": True, "gt_token_index_equals_radius": True,
        "representation_orientation": "transcript 5-prime to 3-prime; one pass with no reverse-complement ensembling",
        "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__, "transformers": transformers.__version__},
        "gpu": torch.cuda.get_device_name(), "gpu_memory": gpu_memory(),
        "runtime": {**timing, "wall_seconds": time.perf_counter() - start},
        "absolute_differences_vs_checkpoint": drifts,
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} configurations with paired intervals over {clusters} held-out groups.", flush=True)


if __name__ == "__main__":
    main()
