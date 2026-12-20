#!/bin/bash
# Run in the pinned Linux environment from the project directory.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=${1:?Pass a new output directory outside the repository}
mkdir "$out"
mkdir -p "$HOME/.cache"
export AUTOSOME_CACHE="$(mktemp -d "$HOME/.cache/ics691g.XXXXXXXX")"
printf 'Feature cache: %s\nOutput: %s\n' "$AUTOSOME_CACHE" "$out"
mkdir -p data/raw
gtf=gencode.v50.primary_assembly.annotation.gtf.gz
if [[ ! -f "data/raw/$gtf" ]]; then
  curl -fsSL --retry 3 "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/$gtf" -o "data/raw/$gtf"
fi
bash fetch_autosomes.sh
bash split_gtf.sh
python build_autosomes.py "$out"
python autosome_audit.py "$out"
python autosome_features.py "$out"
python autosome_probe.py "$out"
python autosome_evaluate.py "$out"
python autosome_bands.py "$out"
python plot_autosomes.py "$out"
python verify_autosomes.py "$out"
