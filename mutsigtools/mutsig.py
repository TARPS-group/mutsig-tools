# Author: Jonathan Huggins <jhuggins@mit.edu>
# General-purpose functions related to mutational signatures

import numpy as np
import pandas

from .util import data_file_path

### Substitution types ###

def substitutions():
    """Returns the 6 possible substitutions"""
    return ["C > A", "C > G", "C > T", "T > A", "T > C", "T > G"]


def construct_substitution_types():
    """Construct list of the 96 substitution class labels"""
    tris = ["AxA", "AxC", "AxG", "AxT",
            "CxA", "CxC", "CxG", "CxT",
            "GxA", "GxC", "GxG", "GxT",
            "TxA", "TxC", "TxG", "TxT"]
    substitution_types = [t + " " + s for s in substitutions() for t in tris]
    substitution_types.sort(key=lambda s: (s[4],s[8],s[0],s[2]))
    assert len(substitution_types) == 96
    return substitution_types


def substitution_names():
    types = construct_substitution_types()
    return [ "{}[{}>{}]{}".format(t[0], t[4], t[8], t[2]) for t in types]


### Loading signatures ###


def load_signatures(fname, n_substitutions=96):
    data = pandas.read_csv(fname, sep='\t')

    # check substitution ordering
    substitution_types = construct_substitution_types()
    assert np.all(np.asarray(substitution_types) == data.values[:,0])

    r = np.array(data.values[:,1:], dtype=float).T
    assert r.shape[1] == n_substitutions
    # normalize
    r /= np.sum(r, axis=1, keepdims=True)
    sig_names = list(data)[1:]
    assert(r.shape[0] == len(sig_names))
    return r, sig_names


def alexandrov2018_signatures(subst_type=None):
    if subst_type is None or subst_type == 'SBS':
        filename = 'sigProfiler_SBS_signatures_2018_03_28.csv'
        n_skip_cols = 2
    elif subst_type == 'DBS':
        filename = 'sigProfiler_DBS_signatures.csv'
        n_skip_cols = 1
    elif subst_type == 'INDEL':
        filename = 'sigProfiler_ID_signatures.csv'
        n_skip_cols = 1
    else:
        raise ValueError('invalid substitution type "{}"'.format(subst_type))
    sigs = pandas.read_csv(data_file_path(filename))
    r = sigs.iloc[:,n_skip_cols:].values.T
    r /= np.sum(r, axis=1, keepdims=True)
    sig_names = sigs.columns.values[n_skip_cols:]
    return r, sig_names


def cosmic_signatures(version='2015'):
    if version == '2015':
        # load new Alexandrov signatures
        sigs = pandas.read_csv(data_file_path('alexandrov2015_signatures.tsv'),
                               sep='\t')
        our_ordering = np.array(["{}[{}>{}]{}".format(s[0],s[4],s[-1],s[2])
                                 for s in construct_substitution_types()])
        inds = np.argsort(our_ordering)
        rev_inds = np.argsort(inds)
        np.testing.assert_array_equal(our_ordering[inds],
                                      sigs['Somatic Mutation Type'].values)
        np.testing.assert_array_equal(our_ordering,
                                      sigs['Somatic Mutation Type'].values[rev_inds])
        sig_cols = sigs.columns.str.startswith('Signature')
        r = sigs.iloc[rev_inds,sig_cols].values.T
        sig_names = sigs.columns.values[sig_cols]
    elif version == '2013':
        # load old Alexandrov signatures
        r, sig_names = snv.load_signatures('../alexandrov2013_signatures.tsv')
    else:
        raise ValueError('invalid COSMIC signature version')
    np.testing.assert_allclose(np.sum(r, 1), 1.)
    return r, sig_names
