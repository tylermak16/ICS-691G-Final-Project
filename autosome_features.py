"""Cache only central-G states, one float32 file per readout."""
import csv
import json
import time
import sys
from pathlib import Path
import numpy as np
import torch
from build_autosomes import CACHE, file_digest, require
from caduceus import aligned_input_ids, hidden_states, load_model, gpu_memory
from run_context_study import verify_layer_order_on_next_pass

RADII = (100,4,8,16,32)


def sequences(root):
    path = root/"dataset.tsv"
    require(file_digest(path)==json.loads((root/"construction.json").read_text())["sha256"],"Cohort changed")
    with path.open() as f:
        return [r["sequence"] for r in csv.DictReader(f,delimiter="\t")]


@torch.inference_mode()
def extract(root):
    seqs = sequences(root)
    tokenizer,model,_ = load_model()
    lookup = np.zeros(256,dtype=np.int64)
    lookup[list(b"ACGT")] = tokenizer.convert_tokens_to_ids(list("ACGT"))
    raw = np.frombuffer("".join(seqs).encode(),np.uint8).reshape(len(seqs),202)
    require(np.isin(raw,list(b"ACGT")).all() and all(s[100:102]=="GT" for s in seqs),"Bad input")
    check = verify_layer_order_on_next_pass(model)
    for r in RADII:
        t = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        ids = torch.from_numpy(lookup[raw[:,100-r:102+r]]).cuda()
        # The tokenizer is character-wise. Verify fast indexing against it in each context.
        sample = [s[100-r:102+r] for s in seqs[:64]]
        require(torch.equal(ids[:64],aligned_input_ids(tokenizer,sample,r)),"Token shift")
        dest = [np.lib.format.open_memmap(CACHE/f"r{r}_l{i}.npy",mode="w+",dtype="float32",
                                          shape=(len(seqs),256)) for i in range(17)]
        for start in range(0,len(seqs),256):
            states = hidden_states(model,ids[start:start+256])
            selected = torch.stack([s[:,r,:] for s in states]).cpu().numpy()
            del states
            for a,b in zip(dest,selected):
                a[start:start+len(b)] = b
            if start%25600==0:
                print(r,start,round(time.perf_counter()-t,1),flush=True)
        require(np.all(dest[0]==dest[0][0]) and check["hook_verified"],"Embedding mapping")
        require(not any(p.requires_grad or p.grad is not None for p in model.parameters()),"Unfrozen")
        for a in dest:
            a.flush()
        info = dict(seconds=time.perf_counter()-t,check=check,**gpu_memory())
        (root/f"features_{r}.json").write_text(json.dumps(info,indent=2))
        print(r,info,flush=True)


if __name__=="__main__":
    extract(Path(sys.argv[1]))
