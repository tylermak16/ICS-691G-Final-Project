"""Secondary pointwise bands for all full-window layers, using the same test draws."""
import csv
import sys
from pathlib import Path
import numpy as np
from autosome_audit import draws
from autosome_probe import read, NV
from verify_autosomes import rank_auc


def main(root):
    group,counts = draws(read(root)[NV:])
    with np.load(root/"test_predictions.npz") as archive, (root/"depth_bands.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["name","low","high"])
        for name in ["oh100"]+[f"r100_l{i}" for i in range(17)]:
            values = rank_auc(archive[name],archive["labels"],group,counts)
            w.writerow([name,*np.quantile(values,[.025,.975])])


if __name__=="__main__":
    main(Path(sys.argv[1]))
