# Author: Jonathan Huggins <jhuggins@mit.edu>
# General-purpose functions related to mutational signatures

from scipy import stats, special
import autograd.numpy as np
from autograd import hessian
import numpy.testing as testing
import pandas

from .util import _data_file_path
from .models import infer_loadings_single


def infer_variant_type_probabilities(counts, signatures, type_sig_probs,
                                     **kwargs):
    """Infer the probabilities of variant types based on signatures analysis.

    Parameters
    ----------
    counts : array-like of integers, shape=(n_mutation_types,)
        Observed counts of each mutation type.

    signatures : array-like matrix, shape=(n_signatures, n_mutation_types)
        Signatures to use for inference.

    type_sig_probs : array-like matrix, shape=(n_variant_types, n_signatures)
        Probability that a mutation from each signture belongs to each
        variant type. The columns must sum to one.

    **kwargs
        Keyword arguments to pass to `infer_loadings_single`

    Returns
    -------
    probs : ndarray of floats with shape=(n_variant_types, n_mutation_types)

    loadings_samples : ndarray of floats with shape=(n_samples, n_signatures)
    """
    if counts.ndim != 1:
        raise ValueError('counts must have dimension 1')
    if counts.size != signatures.shape[1]:
        raise ValueError('counts / signatures dimension mismatch')
    if signatures.shape[0] != type_sig_probs.shape[1]:
        raise ValueError('signatures / variant_type_probs dimension mismatch')
    testing.assert_allclose(np.sum(type_sig_probs, axis=0), 1.)
    loadings_samples = infer_loadings_single(counts, signatures,
                                             **kwargs)['theta']
    prob_samples = np.einsum('nk,tk,ki->nti', loadings_samples, type_sig_probs,
                             signatures)
    prob_samples = prob_samples / np.sum(prob_samples, axis=1, keepdims=True)
    return np.mean(prob_samples, axis=0), loadings_samples


### Models ###

class MutSigModel(object):
    def __init__(self, counts, a, a0=0, b0=0, alpha=0, rho=None, K0=None):
        self.counts = counts
        self.a = a
        self.a0 = a0
        self.b0 = b0
        self.alpha = alpha * np.ones(counts.shape[0])
        self.rho = rho.T if rho is not None else None
        if self.rho is not None:
            self.rho = np.atleast_2d(rho)
        self.K0 = K0

    def log_marginal_likelihood_approx(self, theta, r, mu):
        # equations A3-A5 from 
        # Pritchard, J. K., Stephens, M. & Donnelly, P. Inference of Population Structure Using Multilocus Genotype Data. 
        # Genetics 155, 945–959 (2000).
        ll = self.log_likelihood(theta, r, mu)
        mu_hat = np.mean(ll)
        sigma_squared_hat = np.var(ll)
        return mu_hat - sigma_squared_hat/2

    def log_likelihood(self, theta, r, mu, over = "t"):
        #K, I = r.shape
        # p(mu)
        #ll = np.sum(stats.invgamma.logpdf(mu, self.a0, scale=self.b0))
        # p(r)
        #ll += np.sum(stats.dirichlet.logpdf(r.T, self.alpha))
        # p(theta | mu)
        #ll += np.sum(stats.gamma.logpdf(theta, self.a, scale=mu.T))
        # p(X | theta, r)
        # rates = self.rho * r.T.dot(theta)
        if over == "t":
            axis = (0, 1)
        elif over == "n":
            axis = (0, 2)
        rates = self.rho[:,:,np.newaxis] * np.einsum('ijk,ilk->jlk', r, theta)
        # print(rates.shape)  # order is d x n x t
        ll = np.nansum(stats.poisson.logpmf(self.counts[:,:,np.newaxis], rates), axis=axis) 
        return ll

    def joint_log_likelihood(self, theta, r, mu):
         K, I, n_samples = r.shape
         # p(mu)
         ll = np.sum(stats.invgamma.logpdf(mu, self.a0, scale=self.b0), axis=(0,1))
         # p(r)
         rT = np.moveaxis(r, 1, 0)
         r_flat = np.reshape(rT, (I, -1))
         r_lls = stats.dirichlet.logpdf(r_flat, self.alpha)
         ll += np.sum(np.reshape(r_lls, (K, n_samples)), axis=0)
         # p(theta | mu)
         ll += np.sum(stats.gamma.logpdf(theta, self.a,
                                         scale=np.moveaxis(mu, 1, 0)),
                      axis=(0,1))
         # p(X | theta, r)
         #rates = self.rho * r.T.dot(theta)
         rates = self.rho[:,:,np.newaxis] * np.einsum('ijk,ilk->jlk', r, theta)
         ll += np.nansum(-rates + self.counts[:,:,np.newaxis]*np.log(rates), axis=(0,1))
         return ll

    def ARD_NMF_objective(self, theta, r):
        """
        theta: K x J matrix-like
        r: K x I matrix-like
        """
        return _ARD_NMF_objective(r.reshape(-1), theta,
                                  self.counts, self.a, self.K0)

    def ARD_NMF_objective_hessian(self, theta, r):
        return _ARD_NMF_objective_hessian(r.reshape(-1) + 1e-20, theta,
                                          self.counts, self.a, self.K0)


def _ARD_NMF_objective(r, theta, counts, a, K0):
    I, J = counts.shape
    K, _ = theta.shape
    r = r.reshape((K,I))
    rates = np.dot(r.T, theta)
    D1 = np.sum(-counts * np.log(rates) + rates)
    theta_norms = np.sum(np.abs(theta),1)
    r_norms = np.sum(np.abs(r),1)
    b = np.sqrt((a-1)*(a-2)*np.mean(counts)/K0)
    c = I + J + a + 1
    reg = c * np.sum(np.log(b + r_norms + theta_norms))
    return D1 + reg

#     def ARD_NMF_objective(self, theta, r):
#         """
#         theta: K x J matrix-like
#         r: K x I matrix-like
#         """
#         r_theta = np.concatenate((r.reshape(-1), theta.reshape(-1)))
#         return _ARD_NMF_objective(r_theta, self.counts, self.a)
#
#     def ARD_NMF_objective_hessian(self, theta, r):
#         r_theta = np.concatenate((r.reshape(-1), theta.reshape(-1)))
#         return _ARD_NMF_objective_hessian(r_theta + 1e-10, self.counts, self.a)
#
#
#
# def _ARD_NMF_objective(r_theta, counts, a):
#     I, J = counts.shape
#     K = int(r_theta.size / (I + J))
#     r = r_theta[:(I*K)].reshape((K,I))
#     theta = r_theta[(I*K):].reshape((K,J))
#     rates = np.dot(r.T, theta)
#     D1 = np.sum(-counts * np.log(rates) + rates)
#     theta_norms = np.sum(np.abs(theta),1)
#     r_norms = np.sum(np.abs(r),1)
#     b = np.sqrt((a-1)*(a-2)*np.mean(counts)/K)
#     c = I + J + a + 1
#     reg = c * np.sum(np.log(b + r_norms + theta_norms))
#     return D1 + reg

_ARD_NMF_objective_hessian = hessian(_ARD_NMF_objective)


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
    if not np.all(np.asarray(substitution_types) == data.values[:,0]):
        raise RuntimeError('unexpectd substitution types')

    r = np.array(data.values[:,1:], dtype=float).T
    if r.shape[1] != n_substitutions:
        raise RuntimeError('unexpected number of substitution types')
    # normalize
    r /= np.sum(r, axis=1, keepdims=True)
    sig_names = list(data)[1:]
    assert(r.shape[0] == len(sig_names))
    return r, sig_names


# def pcawg2018_signatures(subst_type=None):
#     if subst_type in [None, 'SBS', 'SBS-validated']:
#         filename = 'sigProfiler_SBS_signatures_2018_03_28.csv'
#         n_skip_cols = 2
#     elif subst_type == 'DBS':
#         filename = 'sigProfiler_DBS_signatures.csv'
#         n_skip_cols = 1
#     elif subst_type == 'INDEL':
#         filename = 'sigProfiler_ID_signatures.csv'
#         n_skip_cols = 1
#     else:
#         raise ValueError('invalid substitution type "{}"'.format(subst_type))
#     sigs = pandas.read_csv(_data_file_path(filename))
#     r = sigs.iloc[:,n_skip_cols:].values.T
#     r[r < 0] = 0
#     r /= np.sum(r, axis=1, keepdims=True)
#     sig_names = sigs.columns.values[n_skip_cols:]
#     if subst_type == 'SBS-validated':
#         return r[:49], sig_names[:49]
#     else:
#         return r, sig_names


def pcawg2018_SBS_names(validated = False):
    SBSes = ['SBS1', 'SBS2', 'SBS3', 'SBS4', 'SBS5', 'SBS6', 'SBS7a', 'SBS7b', 'SBS7c', 'SBS7d', 'SBS8', 'SBS9', 'SBS10a', 'SBS10b', 'SBS11', 'SBS12', 'SBS13', 'SBS14', 'SBS15', 'SBS16', 'SBS17a', 'SBS17b', 'SBS18', 'SBS19', 'SBS20', 'SBS21', 'SBS22', 'SBS23', 'SBS24', 'SBS25', 'SBS26', 'SBS27', 'SBS28', 'SBS29', 'SBS30', 'SBS31', 'SBS32', 'SBS33', 'SBS34', 'SBS35', 'SBS36', 'SBS37', 'SBS38', 'SBS39', 'SBS40', 'SBS41', 'SBS42', 'SBS43', 'SBS44', 'SBS45', 'SBS46', 'SBS47', 'SBS48', 'SBS49', 'SBS50', 'SBS51', 'SBS52', 'SBS53', 'SBS54', 'SBS55', 'SBS56', 'SBS57', 'SBS58', 'SBS59', 'SBS60', 'SBS84', 'SBS85', 'SBS86', 'SBS87', 'SBS88', 'SBS89', 'SBS90']
    if validated: 
        SBSes = SBSes[:49]
    return SBSes


def pcawg2018_SBS_to_index(sbs = []):
    if sbs == []:
        return [i + 1 for i in range(len(pcawg2018_SBS_names()))]
    return [pcawg2018_SBS_names().index("SBS" + str(s)) + 1 for s in sbs]


def pcawg2018_index_to_SBS(index = [], no_prefix = False):    
    if index == []:
        lst = pcawg2018_SBS_names()
    else:
        lst = [pcawg2018_SBS_names()[i - 1] for i in index] 
    if no_prefix:
        lst = [s[3:] for s in lst]
    return lst


def cosmic_signatures(version='2018', subst_type = None):
    if version == '2018':
        # load PCAWG/COSMIC v3 signatures
        if subst_type in [None, 'SBS', 'SBS-validated']:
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
        sigs = pandas.read_csv(_data_file_path(filename))
        r = sigs.iloc[:,n_skip_cols:].values.T
        r[r < 0] = 0
        r /= np.sum(r, axis=1, keepdims=True)
        sig_names = sigs.columns.values[n_skip_cols:]
        if subst_type == 'SBS-validated':
            return r[:49], sig_names[:49]
        else:
            return r, sig_names
    elif version == '2015':
        # load COSMIC v2 signatures
        sigs = pandas.read_csv(_data_file_path('alexandrov2015_signatures.tsv'),
                               sep='\t')
        our_ordering = np.array(["{}[{}>{}]{}".format(s[0],s[4],s[-1],s[2])
                                 for s in construct_substitution_types()])
        inds = np.argsort(our_ordering)
        rev_inds = np.argsort(inds)
        testing.assert_array_equal(our_ordering[inds],
                                      sigs['Somatic Mutation Type'].values)
        testing.assert_array_equal(our_ordering,
                                      sigs['Somatic Mutation Type'].values[rev_inds])
        sig_cols = sigs.columns.str.startswith('Signature')
        r = sigs.iloc[rev_inds,sig_cols].values.T
        sig_names = sigs.columns.values[sig_cols]
    elif version == '2013':
        # load COSMIC v1 signatures
        r, sig_names = load_signatures(
            _data_file_path('alexandrov2013_signatures.tsv'))
    else:
        raise ValueError('invalid COSMIC signature version')
    r[r < 0] = 0
    testing.assert_allclose(np.sum(r, 1), 1.)
    return r, sig_names
