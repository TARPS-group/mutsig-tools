# Author: Jonathan Huggins <jhuggins@mit.edu>
# Analyzing mutational signatures

from collections import namedtuple
import datetime
import os.path

import numpy as np
import pandas
from scipy.optimize import linear_sum_assignment
import h5py

from . import plotting, mutsig, inference, util
import matplotlib.pyplot as plt

### Loading Data for Analysis ###

MutSigInference = namedtuple('MutSigInference', ['sig_names',
                                                 'expected_loadings_samples',
                                                 'mean_expected_loadings',
                                                 'loadings_samples',
                                                 'mean_loadings',
                                                 'mutsigs_samples',
                                                 'mean_mutsigs',
                                                 'filename',
                                                 'runtime',
                                                 'parameters',
                                                 ])

def load_samples_h5_file(filename, cutoff=1, name_prefix='New Signature ',
                         verbose=True, sample_start=0):
    with h5py.File(filename, 'r') as sample_file:
        is_mcmc = 'mus' in sample_file
        if is_mcmc:
            expected_loadings_samples = sample_file['mus'][()][:,:,sample_start:]
        else:
            print(sample_file['value'].shape)
            expected_loadings_samples = sample_file['value'][()][np.newaxis,:,np.newaxis]
        mean_expected_loadings = np.mean(expected_loadings_samples,
                                         axis=-1).squeeze()
        sorted_inds = np.argsort(mean_expected_loadings)[::-1]
        n_significant_components = np.sum(np.median(expected_loadings_samples, axis = (0, 2)) > cutoff)
        significant_inds = sorted_inds[:n_significant_components]
        if is_mcmc:
            mutsigs_samples = sample_file['signatures'][()][significant_inds,:,sample_start:]
            loadings_samples = sample_file['loadings'][()][significant_inds,:,sample_start:]
        else:
            mutsigs_samples = sample_file['signatures'][()][significant_inds,:,np.newaxis]
            loadings_samples = sample_file['loadings'][()][:,significant_inds,np.newaxis]
            loadings_samples = np.swapaxes(loadings_samples, 1, 0)
        # loading_samples_all = sample_file['loadings'][()]
        if 'runtime' in sample_file:
            runtime = sample_file['runtime'][()]
        else:
            runtime = np.nan
        parameters = dict(K0=sorted_inds.size)
        for param in ['a', 'a0', 'b0', 'alpha', 'eps',
                      'zeta', 'rho', 'J0', 'J0_mean']:
            if param in sample_file:
                parameters[param] = sample_file[param][()]

    if verbose:
        print(n_significant_components, 'significant components',
              'with expected loadings of',
              ', '.join(['{:.3f}'.format(x) for x in
                         mean_expected_loadings[significant_inds]]))
        if np.isnan(runtime):
            runtime_str = 'not recorded'
        elif runtime > 10:
            runtime_str = str(datetime.timedelta(seconds=int(runtime)))
        else:
            runtime_str = util.format_seconds(runtime)
        print('runtime was', runtime_str)
    mean_loadings = np.mean(loadings_samples, axis=2)
    mean_mutsigs = np.mean(mutsigs_samples, axis=2)
    mean_mutsigs /= np.sum(mean_mutsigs, axis=1, keepdims=True)
    sig_names = ['{}{}'.format(name_prefix, i+1)
                 for i in range(n_significant_components)]
    counts = sample_file['counts'] if 'counts' in sample_file else None
    future_counts = sample_file['future_counts'] if 'future_counts' in sample_file else None
    return (MutSigInference(sig_names,
                            expected_loadings_samples[:,significant_inds],
                            mean_expected_loadings[significant_inds],
                            loadings_samples, mean_loadings,
                            mutsigs_samples, mean_mutsigs,
                            filename, runtime, parameters),
            counts,
            future_counts)


### Visualizations ###


def basic_mutsig_inference_analysis(msi, subst_type=None, mutsigs_analysis=True,
                                    loadings_analysis=True, top=2,
                                    use_cosmic=True, save_path=None,
                                    pages=False, sigs=None, sig_names=None):
    if save_path is not None:
        sourcebase = os.path.splitext(os.path.split(msi.filename)[1])[0]
        save_template = os.path.join(save_path, sourcebase) + '-{}'
        mutsig_grid_file = save_template.format('mutsigs.pdf')
        loadings_matrix_file = save_template.format('loadings-matrix.pdf')
        loadings_grid_file = save_template.format('loadings-grid.pdf')
        mutsig_comparison_base = save_template.format('comparison')
    else:
        mutsig_grid_file = None
        loadings_matrix_file = None
        loadings_grid_file = None
        mutsig_comparison_base = None
    names = ['{} ($\mu =$ {:.2f}, $\\theta_{{max}} =$ {:.2f})'.format(name, mu, np.max(thetas))
             for name, mu, thetas in zip(msi.sig_names,
                                           msi.mean_expected_loadings,
                                           msi.mean_loadings)]
    if mutsigs_analysis:
        plotting.plot_mutsig_grid(msi.mutsigs_samples.squeeze(), names,
                                  subst_type=subst_type, n_cols=1, # = 2
                                  col_size=16, include_labels=False, # = 8
                                  title='Inferred Mutational Signatures',
                                  save_path=mutsig_grid_file, pages=pages)
        plt.close()
    if loadings_analysis:
        plotting.plot_loadings_matrix(msi.loadings_samples, msi.sig_names,
                                      save_path=loadings_matrix_file)
        plt.close()
        plotting.plot_loadings_grid(msi.loadings_samples, msi.sig_names,
                                    save_path=loadings_grid_file)
        plt.close()

    if mutsigs_analysis:
        if sigs is None or sig_names is None:
            if use_cosmic and (subst_type is None or subst_type == 'SBS'):
                sigs, sig_names = mutsig.cosmic_signatures()
            else:
                sigs, sig_names = mutsig.pcawg2018_signatures(subst_type)
        sig_inds, matches, errors = compare_signatures(
            msi.mutsigs_samples.squeeze(), names, sigs, sig_names,
            top=top, subst_type=subst_type, short_sig_names=msi.sig_names,
            save_path_base=mutsig_comparison_base, pages=pages)
        return sigs, sig_names, sig_inds, matches, errors


_R_HAT_CUTOFF = 1.1

def check_mutsig_inference_quality(msis, orderings=None, thin=1, verbosity=1, **kwargs):
    if orderings is None and isinstance(msis, tuple):
        orderings = [list(range(msis.loadings_samples.shape[0]))]
        msis  = [msis]
    expected_loadings_samples = np.concatenate(
        [np.swapaxes(msi.expected_loadings_samples[:,ordering], 1, 2) for msi, ordering in zip(msis, orderings)],
        axis=0)
#    print('msis[0].expected_loadings_samples.shape =', msis[0].expected_loadings_samples.shape)
#    print('expected_loadings_samples.shape =', expected_loadings_samples.shape)
    _, OK = check_sample_quality(expected_loadings_samples,
                         'the expected loadings (mu)',
                         thin, verbosity=verbosity, **kwargs)
#    check_sample_quality(np.swapaxes(msi.expected_loadings_samples, 1, 2),
#                         'the expected loadings (mu)',
#                         thin, **kwargs)
    for i in range(msis[0].loadings_samples.shape[1]):
        loadings_samples = np.concatenate(
            [msi.loadings_samples[ordering,i].T[np.newaxis,:,:] for msi, ordering in zip(msis, orderings)],
            axis=0)
#        print('msis[0].loadings_samples.shape =', msis[0].loadings_samples.shape)
#        print('loadings_samples.shape =', loadings_samples.shape)
        _, OKtmp = check_sample_quality(loadings_samples,   #loading_samples.T[np.newaxis,:,:],
                             'the loadings (theta_{})'.format(i+1),
                             thin, **kwargs)
        OK = OK and OKtmp
    if verbosity == 1 and OK:
        print('The samples look good')
#    for i, mutsig_samples in enumerate(msi.mutsigs_samples):
#        check_sample_quality(mutsig_samples.T[np.newaxis,:,:],
#                             'the mutational signatures (r_{})'.format(i+1),
#                             thin, **kwargs)


def check_sample_quality(samples, name=None, thin=1, verbosity=1, **kwargs):
    name = name or 'the parameter'
    if thin > 1:
        samples = samples[:,::thin]
    R_hats = inference.gelman_rubin_diagnostic(samples, norm_ord=None,
                                                **kwargs)
    n_too_big = np.sum(R_hats > _R_HAT_CUTOFF)
    if n_too_big == 0:
        OK = True
        if verbosity > 1:
            print('The samples for {} looks good. All Rhat values are under {:.1f}'.format(
                    name, _R_HAT_CUTOFF))
    else:
        print('{} out {} of the Rhat values for {} were greater than {:.1f} (max value {:.2f})'.format(
            n_too_big, R_hats.size, name, _R_HAT_CUTOFF, np.max(R_hats)))
        OK = False
    return R_hats, OK


### Comparing Signatures ###

def KL(p, q):
    return np.sum(p * np.log(p/q))

KLrev = lambda p, q: KL(q, p)


def cosine_dissimilarity(p, q):
    return 1 - np.sum(p * q) / np.linalg.norm(p) / np.linalg.norm(q)


def match_signatures(sigs, pool, error_fun=None, top=1, bipartite=False, oldstyle=True):
    error_fun = error_fun or cosine_dissimilarity
    #(lambda x, y: np.linalg.norm(x - y))
    errors = np.array([[error_fun(sig, psig) for psig in pool] for sig in sigs])
    if bipartite:
        if errors.shape[0] > errors.shape[1] and oldstyle:
            raise ValueError('pool must be at least as large as sigs when '
                             'using a bipartite matching')
        sig_inds, psig_inds = linear_sum_assignment(errors)
        if oldstyle:
            assert np.all(sig_inds == np.arange(sig_inds.size)), sig_inds
        best_errors = errors[sig_inds, psig_inds][:,np.newaxis]
        psig_inds = psig_inds[:,np.newaxis]
    else:
        ordering = errors.argsort()
        sig_inds = np.arange(ordering.shape[0])
        psig_inds = ordering[:,:top]
        best_errors = np.array([errors[i,inds] for i, inds in enumerate(psig_inds)])
    if oldstyle:
        return psig_inds, best_errors
    else:
        return sig_inds, psig_inds, best_errors


def compare_signatures(sigs, sig_names, pool, pool_names, top=1, bipartite=False,
                       subst_type=None, error_fun=cosine_dissimilarity,
                       plot=True, save_path_base=None, pages=False,
                       short_sig_names=None):
    """Find best signatures matches from a pool of candidates"""
    if sigs.ndim == 3:
        mean_sigs = np.mean(sigs, axis=2)
    else:
        mean_sigs = sigs
    sig_inds, pool_matches, errors = match_signatures(mean_sigs, pool, error_fun,
                                                     top, bipartite, False)
    sigs = sigs[sig_inds]
    if sig_names is not None:
        sig_names = np.asarray(sig_names)[sig_inds].tolist()
    if save_path_base is not None: 
        matches_list_file = save_path_base + '-list.csv'
        d = {"Loadings" : np.asarray(sig_names)[sig_inds].tolist(), "COSMIC" : [s for ss in np.asarray(pool_names)[pool_matches].tolist() for s in ss], "Cosine Error" : [e for ee in errors.tolist() for e in ee]}
        df = pandas.DataFrame(d)
        df.to_csv(matches_list_file, index = False)
    if plot:
        if save_path_base is not None:
            matches_file = save_path_base + '.pdf'
            matches_grid_file = save_path_base + '-grid.pdf'
            coverage_file = save_path_base + '-coverage.pdf'
        else:
            matches_file = None
            matches_grid_file = None
            coverage_file = None
            pages = False
        plotting.plot_mutsig_matches(pool_matches, errors, sigs, sig_names,
                                     pool, pool_names, subst_type, matches_file,
                                     pages)
        plt.close()
        if sigs.ndim == 3:
            plotting.plot_mutsig_matches_scatter(pool_matches, errors,
                                                 sigs, sig_names,
                                                 pool, pool_names,
                                                 subst_type, matches_grid_file,
                                                 pages=pages)
            plt.close()
            # compute coverage and plot
            short_sig_names = short_sig_names or sig_names
            percentiles = np.array([50,60,70,80,90,95,98])
            coverages = np.zeros((pool_matches.shape[0], top, percentiles.size))
            titles = np.full((pool_matches.shape[0], top), '', dtype=object)
            for i, inds in enumerate(pool_matches):
                for j, ind in enumerate(inds):
                    _, coverages[i,j] = compute_coverage(sigs[i].T, pool[ind],
                                                         percentiles)
                    titles[i,j] = '{} ({})'.format(short_sig_names[i],
                                                   pool_names[ind])
            plotting.plot_coverage_grid(percentiles, coverages, titles,
                                        coverage_file)
    return sig_inds, pool_matches, errors


def compute_coverage(samples, true_values, percentiles):
    """Compute actual coverage at different percentiles.

    Parameters
    ----------
    samples : array-like matrix, shape=(n_samples, n_components)
        Posterior samples.

    true_values : array-like, shape=(n_components)
        True parameter values.

    percentiles : array-like
        Percentiles to compute.

    Returns
    -------
    probs : ndarray of floats with shape=(n_variant_types,)
    """
    percentiles = np.asarray(percentiles)
    coverage = np.array([_compute_coverage(samples, true_values, percentile)
                            for percentile in percentiles])
    return percentiles, coverage

def _compute_coverage(samples, true_values, percentile):
    half_missing = (100 - percentile) / 2.
    # 2 x n_components
    intervals = np.percentile(samples, [half_missing, 100-half_missing], axis=0)
    included = np.logical_and(intervals[0] < true_values,
                              true_values < intervals[1])
    return 100*np.mean(included)
