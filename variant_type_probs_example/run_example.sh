#!/usr/bin/env bash

python ../scripts/annotate-variant-type-probabilities.py --sig-prior-probs-file sig_prior_probs.tsv --zeta 0.5 --loadings-ci 80 fake_data_no_alt_counts.tsv fake_data_no_alt_counts_vtp.tsv alexandrov2013_signatures.tsv variant_sig_probs.tsv
# output: loadings_fake_data_no_alt_counts_vtp.tsv
#         fake_data_no_alt_counts.tsv
