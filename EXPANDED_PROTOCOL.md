# Expanded chromosome 21 protocol

Use the original reference and sampler with independent seed 20261213. Target 5,000 pairs or all eligible pairs if fewer. Split by gene and overlap as before, targeting 20% test. Report historical overlap because the sampling frame is reused. This is exploratory. Keep test examples fixed across nested 400, 1000, 2000 and all available training pairs (skip sizes above capacity). Use shuffled whole pairs with seed 20261214.

Fit all six one-hot radii and full-window layer 1 at each size. At maximum training size fit every full-window readout. Compare full one-hot AUROC from smallest to largest size and full layer 1 against short and full one-hot. Use unchanged classifier, 2000 paired test cluster resamples and pointwise intervals conditional on this training order. No model selection on this split.
