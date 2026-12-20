"""Verify the frozen pilot dataset and reserve independent probe evaluation pairs."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
import random
from pathlib import Path

from dataset import build_pairs, dataset_tsv, file_digest, read_annotation, read_chr21, sequence_key, validate


def bounds(row):
    return int(row["window_start_0based"]), int(row["window_end_0based_exclusive"])


def reserve(rows, chromosome, introns, radius, count, seed):
    genes = {row["gene_id"] for row in rows}
    sequences = {sequence_key(row["sequence"]) for row in rows}
    intervals = sorted(bounds(row) for row in rows)
    starts, ends = zip(*intervals)
    # Full-length windows have equal length, so their ends are also sorted.
    def eligible(row):
        lo, hi = bounds(row)
        index = bisect_left(starts, hi) - 1
        return (row["gene_id"] not in genes and sequence_key(row["sequence"]) not in sequences
                and (index < 0 or ends[index] <= lo))

    donors = len({(intron.donor, intron.strand) for intron in introns})
    candidates, _ = build_pairs(chromosome, introns, donors, radius, random.Random(seed))
    reserved = []
    for offset in range(0, len(candidates), 2):
        pair = candidates[offset:offset + 2]
        if all(eligible(row) for row in pair):
            for row in pair:
                reserved.append({**row, "label": str(row["label"]), "split": "test",
                                 "example_id": "reserve_" + row["example_id"], "pair_id": "reserve_" + row["pair_id"]})
        if len(reserved) == count * 2:
            break
    if len(reserved) != count * 2:
        raise ValueError(f"Only {len(reserved) // 2} independent pairs found")
    validate([{**row, "split": "train"} for row in rows] + reserved, chromosome, introns, radius)
    return reserved


def pretraining_overlap(rows, bed):
    intervals = []
    for line in bed.read_text(encoding="ascii").splitlines():
        chrom, start, end, split = line.split()
        if chrom == "chr21" and split == "train":
            intervals.append((int(start), int(end)))
    result = {}
    for split in ("train", "test"):
        result[split] = {}
        for label in ("1", "0"):
            windows = [bounds(row) for row in rows if row["split"] == split and row["label"] == label]
            result[split][label] = {
                "examples": len(windows),
                "fully_contained_in_one_bed_interval": sum(
                    any(a <= lo and hi <= b for a, b in intervals) for lo, hi in windows
                ),
                "any_overlap_with_bed_interval": sum(
                    any(a < hi and lo < b for a, b in intervals) for lo, hi in windows
                ),
            }
    return {"sha256": file_digest(bed), "chr21_train_intervals": len(intervals), "counts": result}


def run(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    expected = config["dataset_sha256"]
    if file_digest(args.dataset) != expected:
        raise ValueError("The dataset must match the pinned checkpoint")
    original_digest = file_digest(args.original) if args.original is not None else None
    if original_digest is not None and original_digest != expected:
        raise ValueError("The archived dataset must match the pinned checkpoint")
    for kind, path in (("fasta", args.fasta), ("gtf", args.gtf)):
        if file_digest(path) != checkpoint["input_files"][kind]["sha256"]:
            raise ValueError(f"Checkpoint {kind} hash mismatch")
    with args.dataset.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    chromosome, _ = read_chr21(args.fasta, check_eof=True)
    introns, _, counts = read_annotation(args.gtf, len(chromosome))
    radius = config["original_radius"]
    checks = validate(rows, chromosome, introns, radius)
    split_genes = {split: len({row["gene_id"] for row in rows if row["split"] == split}) for split in ("train", "test")}
    strand_counts = Counter(f'{row["split"]}/{row["label"]}/{row["strand"]}' for row in rows)
    decoys = [row for row in rows if row["label"] == "0"]
    offsets = [
        int(row["position_0based"]) - int(row["intron_start_0based"]) if row["strand"] == "+" else
        int(row["intron_end_0based_exclusive"]) - 1 - int(row["position_0based"])
        for row in decoys
    ]
    composition = {str(r): sum(offset >= r for offset in offsets) for r in config["baseline_radii"] if r}
    print("Verified the checkpoint data against the FASTA and GTF. Reserving untouched pairs.", flush=True)
    reserved = reserve(rows, chromosome, introns, radius, config["reserve_pairs"], config["reserve_seed"])
    args.reserve.parent.mkdir(parents=True, exist_ok=True)
    data = dataset_tsv(reserved)
    if args.reserve.exists() and args.reserve.read_text(encoding="utf-8") != data:
        raise ValueError("A different holdout already exists at the specified path")
    args.reserve.write_text(data, encoding="utf-8", newline="\n")
    result = {
        "checks_passed": True, "dataset_sha256": expected, "original_dataset_sha256": original_digest,
        "reference_sha256": {kind: record["sha256"] for kind, record in checkpoint["input_files"].items()},
        "gtf_counts": counts, **checks, "genes_by_split": split_genes, "strand_counts": dict(strand_counts),
        "decoys": len(decoys), "decoys_with_entire_upstream_flank_in_parent_intron": composition,
        "decoy_distance_from_parent_donor_bases": {"min": min(offsets), "max": max(offsets)},
        "published_pretraining_bed": pretraining_overlap(rows, args.bed),
        "reserved": {"path": args.reserve.as_posix(), "examples": len(reserved), "pairs": len(reserved) // 2,
                     "genes": len({row["gene_id"] for row in reserved}), "seed": config["reserve_seed"],
                     "sha256": file_digest(args.reserve), "evaluated": False,
                     "no_shared_genes_sequences_or_overlapping_windows_with_pilot": True},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(rows)} pilot examples and reserved {len(reserved)} untouched examples.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "dataset", "checkpoint", "fasta", "gtf", "bed", "reserve", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--original", type=Path, help="Optional archived TSV for a second digest check")
    run(parser.parse_args())
