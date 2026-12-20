# Caduceus splice-donor experiments

December 9, 2026 · Final-presentation experiment record

## Work in order

1. **November 23–25 · Checkpoint.** Built and validated the chromosome 21 pilot, ran the one-hot baseline and layer-8 probe, and saved a first sweep across model depth. The [checkpoint outputs](results/pilot/) and the sibling archive `691G-splice-probing-archive-2026-11-25` remain in place. The archived `PROGRESS.md` and logs document the original setup and GPU smoke test.
2. **December 9 · Audit.** Read the checkpoint progress, code, configs, dataset, logs, and outputs. The current and archived datasets were byte-identical. Both reference files matched their checkpoint digests. The FASTA/GTF audit rechecked strand orientation, GTF-to-0-based coordinates, donor labels, exclusion of all same-strand annotated donors from the decoy pool, pair membership, gene separation, sequence duplicates (including reverse complements), and cross-split window overlaps. Eight coordinate and leakage tests passed. Reserved [100 new matched pairs](data/held_out/chr21_independent.tsv) from 90 genes with no genes, 202-base windows, or duplicate sequences shared with the pilot. These examples remain unevaluated. [Audit](results/final_2026-12-09/audit.json)
3. **December 9 · Full-window replication.** Reran the one-hot classifier and all 17 readouts to verify layer indexing, reproduce the checkpoint, and add uncertainty. Every full-window accuracy, AUROC, and AP matched the checkpoint exactly.
4. **December 9 · Cropped context and controls.** Used the same examples and split to vary context without changing genomic positions or labels. Tested six one-hot radii, five Caduceus radii at every layer, GC fractions by flank, and a one-hot control using only positions outside radius 8.

## Configuration

- **Dataset.** UCSC GRCh38 chr21 FASTA and comprehensive GENCODE v50 primary-assembly GTF. 500 annotated GT donors and 500 same-intron presumed-negative GT sites from 271 genes, oriented in transcript direction. Seed 42. Training has 800 examples from 216 genes and test has 200 examples from 55 genes, each balanced by class. [Pilot TSV](results/pilot/dataset.tsv) · [Input and dataset digests](results/final_2026-12-09/audit.json)
- **Model.** Caduceus-Ph `kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16`, revision `b0477522ac5d044ad03578aa724ec8e4bdbd405b`. All 7,725,312 parameters were frozen in eval/inference mode. The tokenizer emitted one token per nucleotide without special tokens, so the first G was always at the zero-based index equal to the flank radius. Runtime hooks checked layer 0 against the token embedding, layers 1–15 against the corresponding blocks' mixer outputs, and layer 16 against the final normalized output. Each batch yielded all 17 readouts in one forward pass. Each radius used 32 batches, of at most 32 sequences, on the RTX 4060 with FP32 PyTorch 2.2.0+cu118 under WSL2. No reverse-complement ensembling was applied. [Model pin](model.json) · [Run metadata](results/final_2026-12-09/run.json)
- **Probes and uncertainty.** Training-only standardization and logistic regression with fixed L2 `C=1`, LBFGS, at most 2,000 iterations, and seed 42. A radius of `r` is `r` bases on each side of GT, for `2r+2` input bases. Percentile 95% intervals use 2,000 paired resamples of the 54 held-out groups defined by genes and overlapping full windows. The intervals are pointwise and conditional on the fitted models and this split. AUPRC is reported as average precision. [Experiment config](results/final_2026-12-09/config.json)

## Observed results

| Flank radius | One-hot accuracy | One-hot AUROC [95% CI] | One-hot AP | Layer 1 AUROC | Layer 8 AUROC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.500 | 0.500 [0.500, 0.500] | 0.500 | — | — |
| 4 | 0.890 | 0.961 [0.933, 0.980] | 0.961 | 0.960 | 0.938 |
| 8 | 0.910 | 0.957 [0.929, 0.977] | 0.957 | 0.959 | 0.895 |
| 16 | 0.885 | 0.956 [0.930, 0.976] | 0.958 | 0.955 | 0.910 |
| 32 | 0.830 | 0.910 [0.867, 0.944] | 0.917 | 0.956 | 0.865 |
| 100 | 0.745 | 0.857 [0.797, 0.907] | 0.850 | 0.970 | 0.758 |

- **Depth at ±100 bases.** Layer 1 recorded accuracy/AUROC/AP of **0.895/0.970/0.973**, and layer 8 recorded **0.725/0.758/0.699**. Layers 1–3 and 15–16 exceeded the corresponding one-hot AUROC of 0.857. Layer 1's paired ΔAUROC was **+0.113 [0.067, 0.167]**. Layer 0 was at chance at every radius and its G embeddings were identical.
- **Local-context comparison.** The one-hot ±4 AUROC exceeded the ±100 result by **0.104 [0.056, 0.157]**. GC fractions alone gave **0.659 [0.588, 0.735]**, and the one-hot control outside ±8 gave **0.547 [0.458, 0.631]**. At ±4, 15 test crops exactly matched a training crop. Removing both members of those 15 pairs left 170 examples. The one-hot and layer-1 AUROCs were **0.958** and **0.957** there, respectively.
- **Unexpected observations.** Layer 1 had the highest observed probe AUROC at each radius. Its ±100 result exceeded its own ±4 result by **0.010 [−0.008, 0.028]** and exceeded the ±4 one-hot model by **0.009 [−0.013, 0.031]**. At the same ±4 radius, the layer-1 minus one-hot difference was **−0.001 [−0.016, 0.015]**. Layer 8's ±4 result exceeded its ±100 result by **0.180 [0.104, 0.257]**. The 93 rows of [exact scores and paired intervals](results/final_2026-12-09/metrics.csv) include all accuracy, AUROC, and AP values. [Cross-context contrasts](results/final_2026-12-09/cross_context_contrasts.json) · [Duplicate-crop sensitivity](results/final_2026-12-09/duplicate_sensitivity.csv)

## Figures

| Figure | Files |
| --- | --- |
| Performance versus layer, with one-hot baseline and uncertainty | [PNG](results/final_2026-12-09/performance_by_layer.png) · [SVG](results/final_2026-12-09/performance_by_layer.svg) |
| One-hot performance versus flank radius | [PNG](results/final_2026-12-09/one_hot_by_context.png) · [SVG](results/final_2026-12-09/one_hot_by_context.svg) |
| Layer × context AUROC and difference from the same-radius baseline | [PNG](results/final_2026-12-09/layer_context_heatmaps.png) · [SVG](results/final_2026-12-09/layer_context_heatmaps.svg) |

## Limitations and questions to investigate

- **Test reuse.** The original test split was used to inspect and rank all configurations. The observed maxima and unadjusted intervals are exploratory. The untouched 100-pair reserve can evaluate a configuration specified in advance.
- **Decoy meaning and composition.** A decoy is unannotated in this GTF. It could be a functional donor in a transcript missing from the annotation. At radius 4, 498 of 500 decoys had their full upstream flank inside the parent intron. That makes boundary composition, immediate donor consensus, and broader context competing explanations. The wider one-hot vectors also contain more coefficients to estimate from the same training set.
- **Pretraining.** The authors used HG38. The published training BED's chromosome 21 intervals fully contained **168 of 200 pilot test windows** (84 of each label). The BED is a proxy for pretraining exposure, and gene separation applies to the supervised probes. [Paper, Appendix C](https://arxiv.org/html/2403.03234#A3) · [Published interval BED](https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed)
- **For interpretation.** How much of the strong ±4 performance comes from the local donor consensus versus exon–intron composition? Is the layer-1 full-window result reproducible against a short one-hot baseline on the reserved genes? Does the layer-8 drop at wider radii reflect the representation, the linear readout, or the matched-decoy design?

## Rerun

From the existing WSL environment and the project directory, set a fresh output directory to keep these artifacts intact.

```bash
py="$HOME/.local/share/splice-probing/venv/bin/python"
config=results/final_2026-12-09/config.json
out=results/final_reproduction
"$py" -B run_context_study.py --config "$config" --dataset results/pilot/dataset.tsv \
  --checkpoint-metrics results/pilot/metrics.json --out "$out"
"$py" -B plot_study.py "$out"
```

`audit_study.py --help` lists the inputs for repeating the raw-data audit and reserve. The audited run saved aligned test scores in `results/final_2026-12-09/test_predictions.npz` for recomputing paired comparisons.
