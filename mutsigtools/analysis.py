# Author: Jonathan Huggins <jhuggins@mit.edu>
# Analyzing mutational signatures

from collections import namedtuple

import numpy as np
import h5py

from . import plotting, mutsig, inference

### Loading Data for Analysis ###

MutSigInference = namedtuple('MutSigInference', ['sig_names',
                                                 'expected_loadings_samples',
                                                 'mean_expected_loadings',
                                                 'loadings_samples',
                                                 'mean_loadings',
                                                 'mutsigs_samples',
                                                 'mean_mutsigs'
                                                 ])

def load_julia_samples(filename, cutoff=1e-1, name_prefix='New Signature ',
                       verbose=True):
    with h5py.File(filename, 'r') as sample_file:
        expected_loadings_samples = sample_file['mus'].value
        mean_expected_loadings = np.mean(expected_loadings_samples,
                                         axis=-1).squeeze()
        significant_components = mean_expected_loadings > cutoff
        n_significant_components = np.sum(significant_components)
        if verbose:
            print(n_significant_components, 'significant components',
                  'with expected loadings of',
                  ', '.join(['{:.2f}'.format(x) for x in
                             mean_expected_loadings[significant_components]]))
        mutsigs_samples = sample_file['signatures'].value[significant_components]
        loadings_samples = sample_file['loadings'].value[significant_components]
        # loading_samples_all = sample_file['loadings'].value
    # samples.close()
    mean_loadings = np.mean(loadings_samples, axis=2)
    mean_mutsigs = np.mean(mutsigs_samples, axis=2)
    mean_mutsigs /= np.sum(mean_mutsigs, axis=1, keepdims=True)
    sig_names = ['{}{}'.format(name_prefix, i+1)
                 for i in range(n_significant_components)]
    return MutSigInference(sig_names,
                           expected_loadings_samples, mean_expected_loadings,
                           loadings_samples, mean_loadings,
                           mutsigs_samples, mean_mutsigs)


### Visualizations ###


def basic_mugsig_inference_analysis(msi, top=2):
    plotting.plot_mutsig_grid(msi.mutsigs_samples, msi.sig_names, n_cols=2,
                              col_size=8, include_labels=False,
                              title='Inferred Mutational Signatures')
    plotting.plot_loadings_matrix(msi.loadings_samples, msi.sig_names)
    plotting.plot_loadings_grid(msi.loadings_samples, msi.sig_names)

    alexandrov_sigs, alexandrov_sigs_names = mutsig.cosmic_signatures()
    matches, errors = compare_signatures(msi.mutsigs_samples, msi.sig_names,
                                         alexandrov_sigs, alexandrov_sigs_names,
                                         top=top)
    return alexandrov_sigs, alexandrov_sigs_names, matches, errors

_R_HAT_CUTOFF = 1.1

def check_mugsig_inference_quality(msi):
    check_sample_quality(np.swapaxes(msi.expected_loadings_samples, 1, 2),
                         'the expected loadings (mu)')
    for i, loading_samples in enumerate(msi.loadings_samples):
        check_sample_quality(loading_samples.T[np.newaxis,:,:],
                             'the loadings (theta_{})'.format(i))
    for i, mutsig_samples in enumerate(msi.mutsigs_samples):
        check_sample_quality(mutsig_samples.T[np.newaxis,:,:],
                             'the mutational signatures (r_{})'.format(i))


def check_sample_quality(samples, name=None):
    name = name or 'the parameter'
    R_hats = inference.gelman_rubin_diagonostic(samples, norm_ord=None)
    n_too_big = np.sum(R_hats > _R_HAT_CUTOFF)
    if n_too_big == 0:
        print('The samples for {} looks good. All Rhat values are under {:.1f}'.format(
            name, _R_HAT_CUTOFF))
    else:
        print('{} out {} of the Rhat values for {} were greater than {:.1f} (max value {:.2f})'.format(
            n_too_big, R_hats.size, name, _R_HAT_CUTOFF, np.max(R_hats)))
    return R_hats


### Comparing Signatures ###

def KL(p, q):
    return np.sum(p * np.log(p/q))

KLrev = lambda p, q: KL(q, p)


def cosine_dissimilarity(p, q):
    return 1 - np.sum(p * q) / np.linalg.norm(p) / np.linalg.norm(q)


def match_signatures(sigs, pool, error_fun=None, top=1):
    error_fun = error_fun or cosine_dissimilarity
    #(lambda x, y: np.linalg.norm(x - y))
    errors  = np.array([[error_fun(sig, psig) for psig in pool] for sig in sigs])
    ordering = errors.argsort()
    best_inds = ordering[:,:top]
    best_errors = np.array([errors[i,inds] for i, inds in enumerate(best_inds)])
    return best_inds, best_errors


def compare_signatures(sigs, sig_names, pool, pool_names, top=1,
                       error_fun=cosine_dissimilarity, plot=True):
    """Find best signatures matches from a pool of candidates"""
    if sigs.ndim == 3:
        mean_sigs = np.mean(sigs, axis=2)
    else:
        mean_sigs = sigs
    matches, errors = match_signatures(mean_sigs, pool, error_fun, top)
    if plot:
        plotting.plot_mutsig_matches(matches, errors, sigs, sig_names,
                                     pool, pool_names)
        if sigs.ndim == 3:
            plotting.plot_mutsig_matches_scatter(matches, errors,
                                                 sigs, sig_names,
                                                 pool, pool_names)
    return matches, errors
