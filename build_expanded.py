"""Build a separate chr21 cohort, retaining the historical sampling rules."""
import json
import random
import sys
from pathlib import Path
from dataset import (read_chr21, read_annotation, build_pairs, assign_splits,
                     validate, dataset_tsv, file_digest, require)


def main():
    raw, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True, parents=True)
    files = json.loads(Path("results/pilot/benchmark.json").read_text())["input_files"]
    for meta in files.values():
        require(file_digest(raw / meta["file"]) == meta["sha256"], "Reference mismatch")
    chromosome, _ = read_chr21(raw / files["fasta"]["file"], check_eof=True)
    introns, _, _ = read_annotation(raw / files["gtf"]["file"], len(chromosome))
    rng = random.Random(20261213)
    rows, info = build_pairs(chromosome, introns, 5000, 100, rng)
    groups, _ = assign_splits(rows, .2, rng)
    info.update(validate([dict(r, label=str(r["label"])) for r in rows], chromosome, introns, 100))
    path = out / "dataset.tsv"
    path.write_bytes(dataset_tsv(rows).encode())
    info.update(dataset_sha256=file_digest(path), seed=20261213, groups=groups, input_files=files)
    (out / "construction.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
