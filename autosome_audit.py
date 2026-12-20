"""Audit the final pooled data, accounting for chromosome-local coordinates."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import sys
from pathlib import Path
import numpy as np
from autosome_probe import read, NS, NV, require, file_digest
from build_autosomes import PARTS, RAW, sequence_key, CACHE


def groups(rows):
    # Independent chromosomes can have identical numerical coordinates.
    by_chrom = defaultdict(list)
    for i,r in enumerate(rows):
        by_chrom[r["chromosome"]].append((int(r["window_start_0based"]),
                                          int(r["window_end_0based_exclusive"]),r["gene_id"],i))
    result = np.empty(len(rows),np.int32)
    offset = 0
    for chrom,intervals in by_chrom.items():
        parent = {g:g for _,_,g,_ in intervals}

        def find(g):
            while g!=parent[g]:
                parent[g]=parent[parent[g]]
                g=parent[g]
            return g

        high = -1
        for a,b,g,i in sorted(intervals):
            if a<high:
                parent[find(g)] = find(owner)
            if b>high:
                high,owner = b,g
        names = {}
        for _,_,g,i in intervals:
            result[i]=names.setdefault(find(g),offset+len(names))
        offset+=len(names)
    return result


def draws(rows,seed=6912026,n=2000):
    # Stratify resampling to keep all five test chromosomes represented.
    rng = np.random.default_rng(seed)
    group = groups(rows)
    require(np.array_equal(group[::2],group[1::2]),"Split matched pair")
    chroms = np.array([r["chromosome"] for r in rows])
    counts = np.zeros((n,int(group.max())+1),dtype=np.int16)
    for c in np.unique(chroms):
        ids = np.unique(group[chroms==c])
        counts[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=n)
    return group,counts


def recurrence(rows,r):
    seen = {a["sequence"][100-r:102+r] for a in rows[:NS]}
    return np.array([a["sequence"][100-r:102+r] in seen for a in rows[NV:]])


def main(root):
    rows = read(root)
    path = RAW/"caduceus_sequences_human.bed"
    require(file_digest(path)=="42a81b3240ad9e7868053101f166b71f1da8db6c757abb8bb407b9d7cb2024c2","BED")
    beds = defaultdict(list)
    for line in path.read_text().splitlines():
        c,a,b,k = line.split()
        if k=="train":
            beds[c].append((int(a),int(b)))
    index = {}
    for c,intervals in beds.items():
        start,end = zip(*sorted(intervals))
        index[c]=(start,np.maximum.accumulate(end))
    audit = {}
    genes,seqs = set(), set()
    for split,nums in PARTS.items():
        subset = [r for r in rows if r["split"]==split]
        require({r["chromosome"] for r in subset}=={f"chr{i}" for i in nums},"Chromosome leakage")
        keys = {sequence_key(r["sequence"]) for r in subset}
        gs = {r["gene_id"] for r in subset}
        require(not (keys & seqs or gs & genes) and len(keys)==len(subset),"Gene or full-window leakage")
        genes.update(gs)
        seqs.update(keys)
        overlap=contained=0
        for r in subset:
            a,b = int(r["window_start_0based"]),int(r["window_end_0based_exclusive"])
            start,end = index.get(r["chromosome"], ((),()))
            i = bisect_left(start,b)-1
            j = bisect_right(start,a)-1
            overlap+=int(i>=0 and end[i]>a)
            contained+=int(j>=0 and end[j]>=b)
        g = groups(subset)
        require(np.array_equal(g[::2],g[1::2]),"Broken pair")
        audit[split]=dict(rows=len(subset),genes=len(gs),groups=len(np.unique(g)),
                          bed_overlap=overlap,bed_contained=contained)
    audit["test_crop_matches_train"]={r:int(recurrence(rows,r).sum()) for r in [4,8,16,32,100]}
    audit["same_core_pairs"]=sum(a["sequence"][99:103]==b["sequence"][99:103]
                                  for a,b in zip(rows[NV::2],rows[NV+1::2]))
    print(audit)
    (root/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
