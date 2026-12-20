"""Generate validated chromosome-specific candidate pools, then sample intact pairs."""
import gzip
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataset import (build_pairs, dataset_tsv, file_digest, read_annotation,
                     require, sequence_key, validate)

CACHE = Path(os.getenv("AUTOSOME_CACHE", Path.home()/".cache/ics691g_autosomes"))
RAW = Path("data/raw")
TEST = [1,3,5,7,9]
VAL = [11,17]
PARTS = {"train":[i for i in range(1,23) if i not in TEST+VAL],"validation":VAL,"test":TEST}
QUOTA = {"train":4000,"validation":5000,"test":6000}


def candidates(job):
    split, n = job
    c = f"chr{n}"
    with gzip.open(RAW/f"{c}.fa.gz","rb") as f:
        require(f.readline().strip()==b">"+c.encode(), "Wrong FASTA header")
        seq = f.read().replace(b"\n",b"").upper().decode()
    introns, _, _ = read_annotation(CACHE/f"{c}.gtf",len(seq),c)
    rows, info = build_pairs(seq,introns,QUOTA[split]+1500,100,random.Random(691000+n))
    for r in rows:
        r.update(chromosome=c,split=split,label=str(r["label"]),
                 example_id=c+"_"+r["example_id"],pair_id=c+"_"+r["pair_id"])
    info.update(validate(rows,seq,introns,100,chrom=c,partition=split))
    print(c, info["pairs"], flush=True)
    return rows, info


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    jobs = [(s,n) for s,chroms in PARTS.items() for n in chroms]
    seen, genes, final, audit = set(),set(),[],{}
    with ProcessPoolExecutor(4) as pool:
        pools = iter(pool.map(candidates,jobs))
        for split,chroms in PARTS.items():
            extras, accepted = [],[]
            for n in chroms:
                rows, info = next(pools)
                audit[n] = info
                used = 0
                for i in range(0,len(rows),2):
                    pair = rows[i:i+2]
                    keys = {sequence_key(r["sequence"]) for r in pair}
                    if seen & keys or pair[0]["gene_id"] in genes:
                        continue
                    if used < QUOTA[split]:
                        accepted.extend(pair)
                        seen.update(keys)
                        used += 1
                    else:
                        extras.append((pair,keys))
            target = 2*len(chroms)*QUOTA[split]
            random.Random(691).shuffle(extras)
            for pair,keys in extras:
                if len(accepted)==target:
                    break
                if not seen & keys:
                    accepted.extend(pair)
                    seen.update(keys)
            require(len(accepted)==target,"Insufficient pairs")
            genes.update(r["gene_id"] for r in accepted)
            final.extend(accepted)
    require(len(final)==len(seen)==len({r["example_id"] for r in final})==200000,"Duplicate")
    path = out/"dataset.tsv"
    path.write_bytes(dataset_tsv(final).encode())
    summary = dict(sha256=file_digest(path),genes=len(genes),examples=Counter(r["chromosome"] for r in final))
    print(summary)
    (out/"construction.json").write_text(json.dumps(dict(summary,pools=audit),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
