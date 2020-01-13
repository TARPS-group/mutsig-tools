import os
import sys
import argparse
import decimal

import numpy as np
import scipy as sp
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from mutsigtools import (load_signatures, snv2substcounts,
                         infer_variant_type_probabilities)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_tsv_file')
    parser.add_argument('output_tsv_file')
    parser.add_argument('signatures_file')
    parser.add_argument('type_sig_probs_file')
    parser.add_argument('--sig-prior-probs-file')
    parser.add_argument('--zeta', type=float, default=1.,
                        help='power likelihood factor')
    parser.add_argument('--loadings-ci', type=float, default=90,
                        help='loadings confidence interval to save (default 90)')
    parser.add_argument('--context-column', default='context')
    parser.add_argument('--alt-column', default='alt')
    parser.add_argument('--alt-count-column', default='alt_count')
    parser.add_argument('--thin', type=int, default=5)
    return parser.parse_args()


def load_type_sig_probs(file_path):
    data = pd.read_csv(file_path, sep='\t')
    type_sig_probs = np.array(data.values[:,1:], dtype=float)
    signature_names = data.columns[1:]
    variant_type_names = data.values[:,0]
    return type_sig_probs, signature_names, variant_type_names


def load_sig_prior_probs(file_path, ref_signature_names):
    if file_path is None:
        return None
    data = pd.read_csv(file_path, sep='\t')
    sig_prior_probs = np.array(data.values, dtype=float).squeeze()
    signature_names = data.columns
    if not np.all(signature_names == ref_signature_names):
        sys.exit('Signatures names from signatures file and prior probs'
                 ' file did not match')
    if sig_prior_probs.ndim != 1:
        sys.exit('only expected a single row of signature probabilities')
    if not np.isclose(np.sum(sig_prior_probs), 1.):
        sys.exit('total signature prior probs should sum to one')
    return sig_prior_probs


def main():
    args = parse_args()
    if args.zeta <= 0 or args.zeta > 1:
        sys.exit('zeta much be greater than zero and at most one')
    if args.loadings_ci <= 0 or args.loadings_ci >= 100:
        sys.exit('loadings CI must be greater than zero and less than 100')
    if args.thin < 0:
        sys.exit('thin must be positive')

    # load all data
    df = pd.read_csv(args.input_tsv_file, sep='\t')
    if args.alt_count_column not in df:
        df[args.alt_count_column] = 1
        temp_alt_counts = True
    else:
        temp_alt_counts = False
    signatures, signature_names = load_signatures(args.signatures_file)
    type_sig_probs, signature_names_2, variant_type_names = load_type_sig_probs(
        args.type_sig_probs_file)
    if not np.all(signature_names == signature_names_2):
        sys.exit('Signatures names from signatures file and variant types file'
                 ' did not match')
    sig_prior_probs = load_sig_prior_probs(args.sig_prior_probs_file,
                                           signature_names)

    # generate substitution counts
    counts = snv2substcounts(df, context_key=args.context_column,
                             alt_key=args.alt_column,
                             alt_count_key=args.alt_count_column,
                             id_key=None)['sample']

    # infer variant type probabilities
    variant_type_probs, loadings_samples = infer_variant_type_probabilities(
        counts, signatures, type_sig_probs, lik_power=args.zeta,
        rho=sig_prior_probs)
    for vt_name, vt_probs in zip(variant_type_names, variant_type_probs):
        df[vt_name+'_prob'] = vt_probs[df['subnum']]

    # save results after deleting unnecessary columns
    del df['has_alt']
    del df['subnum']
    if temp_alt_counts:
        del df[args.alt_count_column]
    df.to_csv(args.output_tsv_file, sep='\t', index=False)

    # save loadings information
    outdir, outfile = os.path.split(args.output_tsv_file)
    samples_tsv_file = os.path.join(outdir, 'loadings_samples_'+outfile)
    samples_df = pd.DataFrame(loadings_samples[::args.thin],
                              columns=signature_names)
    samples_df.to_csv(samples_tsv_file, sep='\t', index=False)

    loadings_tsv_file = os.path.join(outdir, 'loadings_'+outfile)
    loadings_df = pd.DataFrame()
    loadings_df['signature_name'] = signature_names
    loadings_df['mean_loading'] = np.mean(loadings_samples, axis=0)
    lower_percentile = (100 - args.loadings_ci)/2
    for percentile in (lower_percentile, 100 - lower_percentile):
        loadings_df['loading_{}'.format(percentile)] = np.percentile(
            loadings_samples, percentile, axis=0)
    loadings_df.to_csv(loadings_tsv_file, sep='\t', index=False)

    # plot loadings
    outfilebase = os.path.splitext(outfile)[0]
    loadings_fig_file = os.path.join(outdir, 'loadings_'+outfilebase+'.pdf')
    plt.figure(figsize=(15,7))
    sns.boxplot(data=samples_df)
    plt.ylim(1e-1, 1.5*plt.ylim()[1])
    plt.yscale('log')
    sns.despine()
    plt.tight_layout()
    plt.savefig(loadings_fig_file, bbox_inches='tight')


if __name__ == '__main__':
    main()
