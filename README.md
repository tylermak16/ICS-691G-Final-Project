# Linear probing of splice-donor information in Caduceus-Ph

ICS 691G · Computational Genomics · Tyler Mak

Can a linear classifier distinguish annotated GT donors from unannotated GT sites in the same introns using the frozen representation at the central G? The final study uses 200,000 sequences from 22 human autosomes. The chromosome 21 studies are historical experiments.

## Quick Start

From the root of the clone, use Python 3.10 or newer to check the archived results and run the dependency-free tests.

~~~bash
python3 -B check_results.py
python3 -B -m unittest discover -s tests -p 'test_splice_data.py' -v
~~~

Expect eight passing coordinate and sampling tests. The table check uses only the standard library. It verifies validation choices and subtracts the reported AUROCs. It reads confidence intervals from disk. The full workflow regenerates predictions and independently checks those intervals.

| Validation-selected representation | Test AUROC |
|---|---:|
| Frozen layer 1, 202 bases | 0.9742 |
| Position-specific one-hot, 202 bases | 0.9684 |

The one-hot baseline scores a sequence much like a position weight matrix. Each position contributes one score for the observed nucleotide. Logistic regression learns those scores from labeled donors and decoys, then adds an intercept to their sum to obtain the log odds. This additive model cannot directly capture interactions between positions.

Both classifiers used 120,000 training rows and 20,000 validation rows. The 60,000 test examples come from chromosomes 1, 3, 5, 7 and 9. The test chromosomes were held out from supervised fitting and selection. The model may have encountered reference sequences in pretraining. These results concern a balanced matched task.

[Metrics](results/autosomes/metrics.csv) · [Paired intervals](results/autosomes/intervals.csv) · [Training repetitions](results/autosomes/repeated.csv) · [Split audit](results/autosomes/audit.json)

![AUROC by layer and context](results/autosomes/depth_context.png)


## Full GPU reproduction

The final [autosomal study](AUTOSOME_PROTOCOL.md) uses 200,000 examples. Historical chr21 commands follow below. For the final results, start in this directory under Ubuntu 24.04 on WSL2 with NVIDIA CUDA, uv, curl, gzip, awk and Bash. Allow roughly 30 GB of free space including a 17.4 GB float32 feature cache, references, annotation shards and outputs, plus the environment and model. The analysis ran with 15 GiB WSL memory. Use a fresh output path.

~~~bash
bash setup_wsl.sh
source "${SPLICE_ENV_DIR:-$HOME/.local/share/splice-probing/venv}/bin/activate"
python -B -m unittest discover -s tests -v
bash run_autosomes.sh "$HOME/ics691g-reproduction"
~~~

The runner prints a unique cache path. Retain it through verification. Raw data stay under data/raw and model downloads use the pinned Hugging Face snapshot. The runner executes the same scientific steps serially. During the archived run, completed radii were fitted while the GPU extracted the next radius. To limit RAM on smaller systems set PROBE_JOBS=1 for the validation sweep. Exact ranks can change with floating-point or hardware differences.

### CPU-only figure reproduction

Run from this directory with Python 3.10 and the built-in venv module. For other Python versions use compatible NumPy and Matplotlib versions. This needs neither model weights nor genome files.

~~~bash
view=$(mktemp -d)
python3 -m venv "$view/plot-env"
"$view/plot-env/bin/python" -m pip install numpy==1.26.4 matplotlib==3.9.4
python3 -B check_results.py
cp results/autosomes/{validation.json,metrics.csv,repeated.csv,intervals.csv,depth_bands.csv} "$view/"
"$view/plot-env/bin/python" -B plot_autosomes.py "$view"
echo "$view"
~~~

### Expected outputs and verification

A successful full run produces 200,000 examples from 31,360 genes and 9,024 test groups. The last step checks model selection, prediction order, 93 score rows, paired AUROC intervals and 210 training repetitions. Compare metrics.csv and intervals.csv in the new directory with results/autosomes. The archived cohort SHA-256 in construction.json must match exactly. Validation selected r100_l1 and oh100, so the selected and fixed full-window comparisons are the same. The two matching contrast entries reflect a single result.

The script creates the output directory and refuses to overwrite it. Reuse the printed feature cache only for the same dataset, ordering and pinned model. A failed digest check indicates changed inputs. Check file names, checksums and the GENCODE release before continuing. On a CPU-only host use the figure and table checks above. A complete rerun requires NVIDIA CUDA and the Linux x86-64 Python 3.10 wheels specified in requirements.txt.

### Final study files

- build_autosomes.py reuses dataset.py for annotation, pairing and checks. autosome_audit.py handles chromosome-specific groups, short crops and the public BED.
- autosome_features.py extracts all layers at once per batch. autosome_probe.py fits only training rows and locks choices using validation AUROC. autosome_evaluate.py scores test chromosomes and computes secondary checks.
- [Split audit](results/autosomes/audit.json), [validation search](results/autosomes/validation.json), [test metrics](results/autosomes/metrics.csv), [paired contrasts](results/autosomes/intervals.csv), [repetitions](results/autosomes/repeated.csv), [controls](results/autosomes/sensitivity.csv). Names ohR and rR_lK mean one-hot at radius R and the probe at radius R and layer K. The row identifiers in prediction files follow dataset order. Bootstrap seed 6912026. Replicate seeds 691100 through 691109.
- [Depth and context](results/autosomes/depth_context.pdf), [heatmaps](results/autosomes/grid.pdf), [paired AUROCs](results/autosomes/contrasts.pdf), [learning curves](results/autosomes/learning.pdf). Each plot also has a PNG version.

## Historical chromosome 21 Quick Start

Run these Bash commands from the directory containing this README. The verified full workflow uses Ubuntu 24.04 on WSL2, an x86-64 NVIDIA CUDA GPU and CPython 3.10.20. Native Linux with compatible CUDA is an expected option. The coordinate tests need only standard-library Python and can run without a GPU.

~~~bash
python3 -B -m unittest discover -s tests -v
# For model inference, install uv first and verify nvidia-smi works in Ubuntu.
bash setup_wsl.sh
python_bin="${SPLICE_ENV_DIR:-$HOME/.local/share/splice-probing/venv}/bin/python"
mkdir -p data/raw
curl --fail --location --retry 3 \
  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr21.fa.gz \
  -o data/raw/chr21.fa.gz
curl --fail --location --retry 3 \
  https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.primary_assembly.annotation.gtf.gz \
  -o data/raw/gencode.v50.primary_assembly.annotation.gtf.gz
sha256sum data/raw/chr21.fa.gz data/raw/gencode.v50.primary_assembly.annotation.gtf.gz

out=$(mktemp -d "${TMPDIR:-/tmp}/splice-reproduction.XXXXXX")
gtf=data/raw/gencode.v50.primary_assembly.annotation.gtf.gz
config=results/final_2026-12-09/config.json

"$python_bin" -B run_experiment.py \
  --fasta data/raw/chr21.fa.gz --gtf "$gtf" --pairs 500 --flank 100 \
  --seed 42 --batch-size 32 --out "$out/pilot"
"$python_bin" -B run_context_study.py \
  --config "$config" --dataset "$out/pilot/dataset.tsv" \
  --checkpoint-metrics results/pilot/metrics.json --out "$out/study"
"$python_bin" -B plot_study.py "$out/study"
printf 'Reproduced files are in %s\n' "$out"
~~~

The expected SHA-256 digests are in the [pilot benchmark](results/pilot/benchmark.json). The study checks the regenerated TSV against the [pinned dataset digest](results/final_2026-12-09/config.json) before using its row order and split. The GTF is the **comprehensive primary-assembly (PRI)** file. The single-chromosome FASTA is sufficient. [GENCODE v50](https://www.gencodegenes.org/human/release_50.html) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [NVIDIA WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

### Environment and weights

[requirements.txt](requirements.txt) lists the 55 installed distributions with exact versions or wheel URLs. The verified setup used uv 0.12.10, PyTorch 2.2.0+cu118, Transformers 4.38.1, Triton 2.2.0, Mamba 1.2.0.post1, causal-conv1d 1.2.0.post2, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.5.2 and Matplotlib 3.9.4. The Mamba and causal-conv1d wheels target Linux x86-64, Python 3.10 and Torch 2.2/CUDA 11.8. Setup runs a dependency check and checks the CUDA kernel imports.

The first model load fetches the public Caduceus-Ph snapshot pinned in [model.json](model.json) into the local cache. The loader checks the SHA-256 of the weights, configuration and Python modules before loading the pinned local code. Set SPLICE_MODEL_CACHE to change the cache location. After all pinned files have been cached, HF_HUB_OFFLINE=1 can be used for model loading. [Caduceus paper](https://proceedings.mlr.press/v235/schiff24a.html)

### Reference audit and independent reserve

After Quick Start, use the same shell variables. This repeats the coordinate/label audit, reconstructs the reserve and counts coordinate overlap with the published pretraining BED.

~~~bash
curl --fail --location --retry 3 \
  https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed \
  -o data/raw/caduceus_sequences_human.bed
sha256sum data/raw/caduceus_sequences_human.bed
"$python_bin" -B audit_study.py \
  --config "$config" --dataset "$out/pilot/dataset.tsv" \
  --checkpoint results/pilot/benchmark.json \
  --fasta data/raw/chr21.fa.gz --gtf "$gtf" \
  --bed data/raw/caduceus_sequences_human.bed \
  --reserve "$out/chr21_independent.tsv" --out "$out/study/audit.json"
~~~

The expected BED digest is in the [saved audit](results/final_2026-12-09/audit.json). If you have a historical copy of the pilot TSV, pass it as --original to check its digest separately.

### Fixed independent-reserve evaluation

After the audit, run the single fixed comparison from the [reserve protocol](final_report/RESERVE_PROTOCOL.md). The script fits on the original 800 training rows and evaluates the new 200 reserve rows. The dedicated output directory must be new.

```bash
"$python_bin" -B run_reserve.py \
  --pilot "$out/pilot/dataset.tsv" --reserve "$out/chr21_independent.tsv" \
  --config "$config" --audit "$out/study/audit.json" --out "$out/reserve"
```

The [saved reserve metrics](results/reserve_2026-12-13/metrics.json) are separate from the December 9 exploratory study. Rebuild the [report figures](final_report/figures/) with `"$python_bin" -B final_report/make_report_figures.py` using the tracked historical metrics.

## Data, outputs and tests

- The pilot contains 500 annotated donors and 500 same-intron decoys from 271 genes. The seed-42 split uses genes and full-window overlaps as grouping constraints.
- Each study configuration fits its own L2 logistic regression to either one-hot features or the first-G vector from one Caduceus layer. Feature scaling and classifier fitting use training examples only. The 200-example pilot test split was reused for exploratory comparisons.
- The pilot writes dataset.tsv, metrics.json, benchmark.json and layers.png. The context study writes metrics.csv, duplicate_sensitivity.csv, cross_context_contrasts.json, test_predictions.npz and run.json. Plotting writes PNG and SVG files from metrics.csv. To redraw the saved figures without a GPU, run the plotter against a copy of the CSV in a scratch folder using an environment with Matplotlib and NumPy.
- The eight standard-library tests exercise coordinate conversion, decoy exclusions, sequence validation, gene grouping and cross-split window overlap. The GPU run also checks tokenizer alignment, layer indexing, frozen parameters and weighted metrics.
- [December 9 experiment record](EXPERIMENT_SUMMARY.md) · [December 13 reserve results](results/reserve_2026-12-13/metrics.json)

Reference downloads, local environments, model caches, generated datasets and presentation binaries belong outside the code submission. The December 9 tables, configuration and original research figures are included as small reproducible artifacts.
## Expanded chromosome 21 analysis

After the historical chromosome 21 Quick Start and the reference audit above, use the same WSL shell and variables. The new folder should be empty. The builder verifies input digests, and the runner verifies all three cohort digests. The raw directory needs the original two files with their Quick Start names.

~~~bash
large="$out/expanded_chr21"
"$python_bin" -B build_expanded.py data/raw "$large"
"$python_bin" -B run_expanded.py "$large" "$out/pilot/dataset.tsv" "$out/chr21_independent.tsv"
"$python_bin" -B plot_expanded.py "$large"
~~~

See the [fixed design](EXPANDED_PROTOCOL.md), [metrics](results/expanded_chr21/metrics.csv), [paired differences](results/expanded_chr21/paired.csv), [overlap audit](results/expanded_chr21/run.json) and [figure](results/expanded_chr21/expanded.pdf). In the CSV names, r denotes one-hot radius, layer denotes a radius-100 readout, and n counts training examples. Columns ending in low/high are pointwise 95% intervals. Predictions and TSVs are regenerated locally. The 10,000-row resample reuses historical chr21 sites. It is exploratory and must not be pooled with the reserve.
