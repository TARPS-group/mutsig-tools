# Author: Jonathan Huggins <jhuggins@mit.edu>
# Functions related to single nucleotide variants

import os
import numpy as np
import pandas
from collections import namedtuple

from .mutsig import construct_substitution_types
from .util import create_folder_if_not_exist

### Generating substitutions for SNV data ###

# Relabel to distinguish the strand containing the C or T before substitution
def translate(s,fr,to):
    return ''.join([(to[fr.index(si)] if si in fr else si) for si in s])


def swap_strand(s):
    a = list(translate(s, 'ATCG', 'TAGC'))
    a[0], a[2] = a[2], a[0]
    return ''.join(a)


def swap_maybe(s):
    if s[4] in ['A', 'G']:
        return swap_strand(s)
    else:
        return s

def standardize_ref_context(s):
    """Standardize reference context so ref is either C or T"""
    if s[len(s)//2] in ['A', 'G']:
        return swap_context_strand(s)
    else:
        return s

def swap_context_strand(s):
    return translate(s, 'ATCG', 'TAGC')[::-1]

def add_substitution_info(data, context_key, alt_key, ref_key='ref',
                          trinucleotide_key='trinucleotide', reverse_key=None):
    """data is a pandas dataframe"""
    # extract trinucleotide contexts
    context = data[context_key]
    context_lens = context.str.len()
    context_length = context_lens.iloc[0]
    assert (context_lens == context_length).all()
    if context_length % 2 == 1:
        pass
        #print('  context length is odd ({})'.format(context_length))
    else:
        print('  context length is even ({}); '.format(context_length)
              + 'removing first base in context')
        context = context.str[1:]
        context_length -= 1
        data[context_key] = context
    center_ind = context_length // 2
    data[ref_key] = context.str[center_ind]
    data[trinucleotide_key] = context.apply(
        lambda s: s[center_ind-1] + 'x' + s[center_ind+1])
    invalid_context = data[trinucleotide_key].str.contains('N')
    invalid_alt = (data[alt_key] == data[ref_key]) | (data[alt_key] == 'N')
    if invalid_context.any() or invalid_alt.any():
        print('  some invalid data')
        invalid_inds = np.where(
            (invalid_context | invalid_alt).astype(bool).values)[0]
        print('  invalid inds =', invalid_inds)
        data.drop(data.index[invalid_inds], inplace=True)
        data.reset_index(drop=True, inplace=True)


    # Form substitution class labels for the data
    substitutions = data.apply(lambda row: '{} {} > {}'.format(
        row[trinucleotide_key], row[ref_key], row[alt_key][0]),
                               axis=1)
    substitutions = substitutions.apply(swap_maybe)
    data['substitutions'] = substitutions
    substitution_types = construct_substitution_types()
    # Convert substitution labels to integer indices
    data['subnum'] = substitutions.apply(
        lambda sub: substitution_types.index(sub))
    # add standardized ref context (so ref read is either C or T)
    if reverse_key is not None:
        std_str = 'std_' if context_key.islower() else 'STD_'
        data[std_str+context_key] = data.apply(
            lambda row: swap_context_strand(row[context_key])
                        if row[reverse_key] else row[context_key],
            axis=1)


### Location-level SNV processing ###

LocationLevelData = namedtuple('LocationLevelData',
                               ['mutation_counts', 'covariates',
                                'covariate_names', 'read_counts',
                                'is_somatic'])

def add_location_level_info(data, is_somatic):
    add_substitution_info(data, 'REF_BASES', 'ALT', 'REF',
                          reverse_key='reverse')
    # compute total reads
    data['AD'] = data['ALT_AD'] + data['REF_AD']
    data['is_somatic'] = is_somatic


def construct_location_level_data(data, generate_covariates, for_training=True,
                                  **kwargs):
    if for_training:
        tau = data['is_somatic'].astype(int).values
    else:
        tau = None
    #Z = data.loc[:,covariate_names].astype(float).values
    Z, covariate_names = generate_covariates(data, **kwargs)
    X = np.zeros((data.shape[0], 96), dtype=int)
    sub_inds = data['subnum'].astype(int).values
    X[np.arange(X.shape[0]),sub_inds] = data['ALT_AD'].astype(int).values
    C = data['AD'].astype(int).values

    return LocationLevelData(X, Z, covariate_names, C, tau)


def save_location_level_snv_data(fname, lldata):
    np.savez_compressed(fname, mutation_counts=lldata.mutation_counts,
                        covariates=lldata.covariates,
                        covariate_names=lldata.covariate_names,
                        read_counts=lldata.read_counts,
                        is_somatic=lldata.is_somatic)


def load_location_level_snv_data(fname):
    with np.load(fname) as data:
        return LocationLevelData(data['mutation_counts'], data['covariates'],
                                 data['covariate_names'],  data['read_counts'],
                                 data['is_somatic'])


def generate_location_level_snv_data(path, is_somatic=None,
                                     generate_covariates=None,
                                     for_training=True,
                                     save=True, reload=True,
                                     **kwargs):
    if os.path.isdir(path):
        ll_fname = os.path.join(path, 'all-data.npz')
    else:
        fdir, fname = os.path.split(path)
        if isinstance(save, str):
            save_dir = save
            save = True
            create_folder_if_not_exist(save_dir)
        else:
            save_dir = fdir
        ll_fname = os.path.splitext(fname)[0] + '-locaton-level-data.npz'
        ll_fpath = os.path.join(save_dir, ll_fname)
    if reload and os.path.isfile(ll_fpath):
        print('loading already generated data from', ll_fpath)
        return load_location_level_snv_data(ll_fpath)
    else:
        if is_somatic is None or generate_covariates is None:
            raise ValueError('is_somatic and generate_covariates must be specified unless reloading data')
        print('loading tsv file(s) from', path)
        if os.path.isdir(path):
            dfs = [pandas.read_csv(os.path.join(path, f), sep='\t')
                   for f in os.listdir(path) if f.endswith('.tsv')]
            data = pandas.concat(dfs, ignore_index=True)
        else:
            data = pandas.read_csv(path, sep='\t')
        print('processing data')
        if data.shape[0] == 0:
            return None
        add_location_level_info(data, is_somatic)
        lldata = construct_location_level_data(data, generate_covariates,
                                               for_training, **kwargs)
        if save:
            print('saving generated data to', ll_fpath)
            save_location_level_snv_data(ll_fpath, lldata)
        return lldata


def merge_location_level_snv_data(*args):
    Xs, Zs, names, Cs, taus = zip(*args)
    X = np.concatenate(Xs)
    Z = np.concatenate(Zs)
    C = np.concatenate(Cs)
    for i in range(len(names)-1):
        np.testing.assert_array_equal(names[i+1], names[0])
    if np.any([tau is None for tau in taus]):
        tau = None
    else:
        tau = np.concatenate(taus)
    return LocationLevelData(X, Z, names[0], C, tau)


### Computing substitution counts ###

def snv2substcounts(data, context_key='ref_context', alt_key='alt_allele',
                    alt_count_key='alt_count', ref_key='ref', id_key='sample_id'):
    """data is a pandas dataframe"""
    # extract trinucleotide contexts
#     context = data['ref_context']
#     context_lens = context.str.len()
#     context_length = context_lens[0]
#     assert (context_lens == context_length).all()
#     assert context_length % 2 == 1
#     center_ind = int((context_length - 1) / 2)
#     data['center'] = context.str[center_ind]
#     data['trinucleotide'] = context.apply(lambda s: s[center_ind-1] + 'x' + s[center_ind+1])

#     # Form substitution class labels for the data
#     substitutions = data.apply(lambda row: '{} {} > {}'.format(row['trinucleotide'], row['center'], row['alt_allele']), axis=1)
#     substitutions = substitutions.apply(swap_maybe)
#     substitution_types = construct_substitution_types()
#     # Convert substitution labels to integer indices
#     data['subnum'] = substitutions.apply(lambda sub: substitution_types.index(sub))
    add_substitution_info(data, context_key, alt_key, ref_key=ref_key)
    has_alt_key = 'has_alt'
    data[has_alt_key] = data[alt_count_key] > 0

    if id_key is not None:
        # the following line would be WRONG: only count each alt once, no matter what the count
        # counts = data.groupby([id_key,'subnum']).agg({alt_count_key : np.sum})[alt_count_key]
        counts = data.groupby([id_key,'subnum']).agg({has_alt_key : np.sum})[has_alt_key]
        sample_list = data[id_key].unique()
        Xs = { sid : np.zeros(96, dtype=int) for sid in sample_list }
        for (sid, ind), cnt in counts.iteritems():
            Xs[sid][ind] = cnt
        return Xs
    else:
        counts = data.groupby('subnum').agg({has_alt_key : np.sum})[has_alt_key]
        Xs = {'sample' : np.zeros(96, dtype=int)}
        for ind, cnt in counts.iteritems():
            Xs['sample'][ind] = cnt
        return Xs


def save_substcounts_data(fname, Xs):
    with open(fname, 'w') as f:
        for sid, X in Xs.items():
            print(sid, file=f)
            X.tofile(f, sep=' ')
            print(file=f)


def load_substcounts_data(fname):
    Xs = {}
    with open(fname) as f:
        while True:
            sid_line = f.readline()
            if sid_line == '':
                break
            X = np.fromstring(f.readline(), sep=" ", dtype=int)
            Xs[sid_line[:-1]] = X
    return Xs


def convert_snv2substcounts(fname, save=True, reload=True, **kwargs):
    if isinstance(save, str):
        subst_fname = save
        save = True
    else:
        subst_fname = os.path.splitext(fname)[0] + '-substcounts.txt'
    if reload and os.path.isfile(subst_fname):
        print('loading already converted data from', subst_fname)
        return load_substcounts_data(subst_fname)
    else:
        if os.path.isdir(fname):
            dfs = [pandas.read_csv(os.path.join(fname, f), sep='\t') for f in os.listdir(fname) if f.endswith('.tsv')]
            data = pandas.concat(dfs, ignore_index=True)
        else:
            data = pandas.read_csv(fname, sep='\t')
            if data.size == 0:
                return {}
        Xs = snv2substcounts(data, **kwargs)
        if save:
            print('saving converted data to', subst_fname)
            save_substcounts_data(subst_fname, Xs)
        return Xs


### Manipulating mutation signatures ###
