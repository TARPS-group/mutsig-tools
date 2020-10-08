# Author: Jonathan Huggins <jhuggins@mit.edu>

import time

import numpy as np
import numpy.random as npr
from scipy.stats import multivariate_normal



def gelman_rubin_diagonostic(samples, multivariate=False,
                             norm_ord=np.inf, splits=2):
    """Calculate the Gelman-Rubin statistic.

    Gelman, Andrew, and Donald B. Rubin. "Inference from iterative simulation
    using multiple sequences." Statistical Science (1992): 457-472.

    Brooks, Stephen P., and Andrew Gelman. "General methods for monitoring
    convergence of iterative simulations." Journal of Computational and
    Graphical Statistics 7.4 (1998): 434-455.

    Parameters
    ----------
    samples : array-like, shape=(n_chains, n_samples, n_features)

    multivariate : boolean, optional
        Flag indicating that the multivariate version of the diagnostic as
        defined by Brooks and Gelman should be used. Default is False.

    norm_ord : float, optional
        In the non-multivariate, multidimensional case, norm to use for
        averaging the 1-dimensional statistics. Default is infinity.
        If None then return list of Rhat values.

    Returns
    -------
    R_hat : float
    """
    if samples.shape[0] == 1:
        n_samples = samples.shape[1]
        splits = max(2, int(splits))
        if n_samples % splits != 0:
            samples = samples[:,:-(n_samples % splits),:]
        return gelman_rubin_diagonostic(
            samples.reshape((splits,n_samples//splits,-1)),
            multivariate, norm_ord)

    is_1d = len(samples.shape) == 2
    if not multivariate and not is_1d:
        assert norm_ord is None or norm_ord > 0.0, 'norm order must be positive'
        Rhats = [gelman_rubin_diagonostic(samples[:,:,i])
                    for i in range(samples.shape[2])]
        if norm_ord is None:
            return np.array(Rhats)
        else:
            normalizer = samples.shape[2]**(1./norm_ord)
            return np.linalg.norm(Rhats, ord=norm_ord) / normalizer
    num_chains = samples.shape[0]
    chain_means = samples.mean(axis=1)
    B = np.cov(chain_means.T)
    W = 0
    for m in range(num_chains):
        if is_1d:
            W += np.cov(samples[m,:])
        else:
            W += np.cov(samples[m,:,:].T)
    W /= num_chains
    adj = (samples.shape[1] - 1.) / samples.shape[1]
    if is_1d:
        lambda_1 = B / W
    else:
        WinvB = np.linalg.solve(W, B)
        lambda_1 = np.linalg.norm(WinvB, ord=2)
    #lambda_1 = linalg.eigh(WinvB, eigvals_only=True, eigvals=())[0]
    R_hat = adj + (1. + 1. / num_chains) * lambda_1
    return R_hat
