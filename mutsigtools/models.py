import shutil
import os
import pickle
from hashlib import md5

from sklearn.decomposition import NMF

try:
    import stan                     
except ImportError:
    import pystan
    pystan3 = False
else:
    pystan3 = True

import h5py
import numpy as np
import pandas

from .util import Timer, _data_file_path


from scipy.optimize import minimize
from scipy.stats import invgamma
import math


def _stan_model_cache_dir():
    return _data_file_path('cached-stan-models')


def clear_stan_model_cache():
    stan_model_dir =_stan_model_cache_dir()
    if os.path.exists(stan_model_dir):
        shutil.rmtree(stan_model_dir)


# Adapted from https://pystan.readthedocs.io/en/latest/avoiding_recompilation.html
def StanModel_cache(model_code=None, model_name=None, **kwargs):
    """Use just as you would `StanModel`"""
    if model_code is None:
        if model_name is None:
            raise ValueError('Either model_code or model_name must be provided')
        model_file = _data_file_path(model_name + '.stan')
        if not os.path.isfile(model_file):
            raise ValueError('invalid model "{}"'.format(model_name))
        with open(model_file) as f:
            model_code = f.read()
    stan_model_dir =_stan_model_cache_dir()
    os.makedirs(stan_model_dir, exist_ok=True)
    code_hash = md5(model_code.encode('ascii')).hexdigest()
    if model_name is None:
        cache_fn = 'cached-model-{}.pck'.format(code_hash)
    else:
        cache_fn = 'cached-{}-{}.pck'.format(model_name, code_hash)
    cache_file = os.path.join(stan_model_dir, cache_fn)
    if os.path.exists(cache_file):
        print('Using cached StanModel{}'.format('' if model_name is None
                                                else ' for ' + model_name))
        with open(cache_file, 'rb') as f:
            sm = pickle.load(f)
    else:
        sm = pystan.StanModel(model_code=model_code, model_name=model_name)
        with open(cache_file, 'wb') as f:
            pickle.dump(sm, f)

    return sm


# a0, b0 hyperparameters for loadings prior
def set_prior_hyperparameters(param1, param2, sparse = True):
    if sparse:
        p = param1
        l99 = param2
        def fun_sparse (params, p, l99):
            a, b = math.exp(params[0]), math.exp(params[1])
            return (invgamma.ppf(p, a, scale = b) - 1.)**2 + (invgamma.ppf(0.99, a, scale = b) - l99)**2
        params = minimize(fun_sparse, x0 = np.array([-1, -1]), args = (p, l99), method = "Nelder-Mead", options = {"maxiter": 5000})
    else:
        l1 = param1
        l99 = param2
        def fun (params, l1, l99):
            a, b = math.exp(params[0]), math.exp(params[1])
            return (invgamma.ppf(0.01, a, scale = b) - l1)**2 + (invgamma.ppf(0.99, a, scale = b) - l99)**2
        params = minimize(fun, x0 = np.array([-1, -1]), args = (l1, l99), method = "Nelder-Mead", options = {"maxiter": 5000})
    return math.exp(params.x[0]), math.exp(params.x[1])


def infer_joint_loadings(sigs, sig_names, counts, a0=.35, b0=.001, a=.1,
                         rho=None, lik_power=1., iters=10000, chains=4,
                         seed=1, stan_seed=9000):
    K, I = sigs.shape
    _, J = counts.shape
    rho = rho or np.ones(J)
    data = dict(I=I, J=J, K=K, X=counts, r=sigs, rho=rho,
                a0=a0, b0=b0, a=a, lik_power=lik_power)
    print("a0: {} b0: {}".format(a0, b0))
    np.random.seed(seed)
    def init_fun(chain_id=1):
        dict(theta=np.sum(mu) * np.random.dirichlet(np.ones(K)))
    if pystan3:
        model_file = _data_file_path('normalized_joint_loadings_only.stan')
        with open(model_file) as f:
            model_code = f.read()
        model = stan.build(model_code, data = data, random_seed = stan_seed)
        return model.sample(init=init_fun, num_samples = iters / 2, num_warmup = iters / 2)
    else:
        model = StanModel_cache(model_name='normalized_joint_loadings_only')
        ctrl_dict = dict(max_treedepth=12, adapt_delta=.98)
        return model.sampling(data=data, seed=stan_seed, chains=chains,
                              init=init_fun, iter=iters, control=ctrl_dict)


def infer_loadings_single(counts, sigs, a=.1, rho=None, lik_power=1.,
                          iters=3000, chains=4, seed=1, stan_seed=9000,
                          use_map = False):
    K, I = sigs.shape
    rho = rho or np.ones(K)
    rho /= np.sum(rho)
    mu = np.sum(counts) * rho
    data = dict(I=I, K=K, X=counts, r=sigs, a=a, mu=mu, lik_power=lik_power)
    np.random.seed(seed)
    # init_fun = lambda chain_id: dict(
    #     theta=np.sum(mu) * np.random.dirichlet(np.ones(K)))
    def init_fun(chain_id=1):
        dict(theta=np.sum(mu) * np.random.dirichlet(np.ones(K)))
    ctrl_dict = dict(max_treedepth=15, adapt_delta=.98)
    if pystan3:
        model_file = _data_file_path('loadings_only.stan')
        with open(model_file) as f:
            model_code = f.read()
        model = stan.build(model_code, data = data, random_seed = stan_seed)
        return model.sample(init=init_fun, num_samples = iters / 2, num_warmup = iters / 2)
    else:
        model = StanModel_cache(model_name='loadings_only')
        ctrl_dict = dict(max_treedepth=12, adapt_delta=.98)
        if (use_map == True):
            return model.optimizing(data=data, seed=stan_seed,
                iter=iters, init=init_fun, algorithm="Newton")
        return model.sampling(data=data, seed=stan_seed, chains=chains,
                              iter=iters, init=init_fun, control=ctrl_dict,
                              check_hmc_diagnostics=True)


def infer_loadings(sigs, sig_names, Xs, a0=.35, b0=.001, a=.1, rho=None, 
                   lik_power=1, iters=3000, chains=4, fits=None, 
                   normalize=True, seed=1, use_map=False):
    fits = fits or dict()
    print('inferring loadings for {} samples'.format(len(Xs)))
    print("zeta = " + str(lik_power))

    # for s_ind, (sid, X) in enumerate(Xs.items()):
    #     if sid not in fits:
    #         print(s_ind+1, 'Sample', sid)
    #         stan_seed = ((hash(sid) + seed) % np.iinfo(np.int32).max)
    #         fits[sid] = infer_loadings_single(X, sigs, a, rho, lik_power,
    #                                          iters, chains, stan_seed // 2,
    #                                          stan_seed, use_map)

    stan_seed = ((hash(list(Xs.keys())[0]) + seed) % np.iinfo(np.int32).max)
    counts = pandas.DataFrame.from_dict(Xs).values.astype("int")
    fits = infer_joint_loadings(sigs, sig_names, counts, a0, b0, a, rho,
                        lik_power, iters, chains, seed, stan_seed)

    # for sid, fit in fits.items():
    #     thetas = fit['theta_norm' if normalize else 'theta']
    #     loadings['{}_mean'.format(sid)] = np.mean(thetas, 0)
    #     print(fit)
        # percentiles = (5, 95)
        # for q in percentiles:
        #     loadings['{}_Q{}'.formast(sid, q)] = np.percentile(thetas, q, 0)
        #loadings[sid + '-std'] = np.std(fit['theta_norm'], 0)

    return fits


def fit_model(model_name, counts, K, J0=None, a=1., alpha=1., eps=0.001,
              a0=0.35, b0=0.001, lik_power=1., no_rho=False, seed=1, chains=1,
              iters=1000, warmup = 500, alg='MCMC', init=None, **kwargs):
    if alg not in ['MCMC', 'VB', 'MAP']:
        raise ValueError('invalid algorithm "{}"'.format(alg))
    I, J = counts.shape
    print('fitting {} signatures from {} samples and {} mutation types'.format(K, J, I))
    J0 = J0 or J
    rho = np.ones(J) if no_rho else .01 * np.sum(counts, axis=0)
    print('seed =', seed)
    if model_name.startswith('gamma_NMF'):
        data = dict(I=I, J=J, K=K, X=counts, sample_activity_shape=alpha,
                    theta_shape=alpha, subst_pop_shape=alpha, r_shape=alpha,
                    sample_activity_mean=a, subst_pop_mean=a)
    elif model_name.startswith('normalized_hypers'):
        data = dict(I=I, J=J, K=K, X=counts, rho=rho, J0=J0, eps=eps,
                    a_shape=a, a_rate=a, alpha_shape=2, alpha_rate=2/alpha)
    elif model_name.startswith('normalized_gamma_ard'):
        data = dict(I=I, J=J, K=K, X=counts, rho=rho, J0=J0, a=a, alpha=alpha)
    elif model_name.startswith('normalized_v2'):
        data = dict(I=I, J=J, K=K, X=counts, alpha0=alpha, 
                    a0=a0, b0=b0)
    else:
        data = dict(I=I, J=J, K=K, X=counts, J0=J0, a=a, alpha0=alpha,
                    a0=a0, b0=b0)
    if (model_name.startswith('power')
        or model_name.startswith('normalized')):
        data['lik_power'] = lik_power
    if model.model_name.startswith('unnormalized_approx_NMF'):
        del data['a']
        data['xi1'] = 2.9809779984016664
        data['xi2'] = -0.9856102482002419
    def init_fun(chain_id=1):
        model = NMF(n_components=K, init='random', solver='mu',
                    beta_loss='kullback-leibler', max_iter=1000,
                    random_state=seed*12423+chain_id)
        init_loadings = model.fit_transform(counts.T)
        init_sigs = model.components_
        normalization = np.sum(init_sigs, axis=1, keepdims=True)
        init_sigs /= normalization
        init_sigs += 1e-3 / I
        init_sigs /= np.sum(init_sigs, axis=1, keepdims=True)
        init_loadings *= normalization.T
        init_mu = np.mean(init_loadings, axis=0)
        return dict(theta=init_loadings.T, r=init_sigs, mu=init_mu)
    init = init or init_fun
    if pystan3:
        if model_name is None:
            raise ValueError('model_name must be provided')
        elif alg != 'MCMC':
            raise ValueError('alg must be MCMC for PyStan 3')
        model_file = _data_file_path(model_name + '.stan')
        if not os.path.isfile(model_file):
            raise ValueError('invalid model "{}"'.format(model_name))
        with open(model_file) as f:
            model_code = f.read()
        model = stan.build(model_code, data = data, random_seed = seed)
        with Timer('inference') as timer:
            fit = model.sample(num_chains = 1, init = init, num_samples = iters - warmup, num_warmup = warmup)
    else:
        model = StanModel_cache(model_name=model_name)
        with Timer('inference') as timer:
            if alg == 'MCMC':
                fit = model.sampling(data=data, seed=seed, chains=chains,
                                     iter=iters, check_hmc_diagnostics=False,
                                     init=init, **kwargs)
                pystan.check_hmc_diagnostics(fit)
            elif alg == 'VB':
                fit = model.vb(data=data, seed=seed, iter=iters*100, **kwargs)
            else:
                fit = model.optimizing(data=data, seed=seed, iter=iters*100,
                                       init=init, **kwargs)
    return fit, data, timer.interval


def save_fit_results(fit, data, runtime, save_path, has_mu=True):
    with h5py.File(save_path, 'w') as f:
        r = fit['r']
        normalizations = np.sum(r, axis=2)
        f['signatures'] = np.moveaxis(
            r/normalizations[:,:,np.newaxis], 0, 2)
        f['loadings'] = np.moveaxis(
            fit['theta']*normalizations[:,:,np.newaxis], 0, 2)
        if has_mu:
            f['mus'] = np.moveaxis(
                fit['mu'][:,np.newaxis,:]*normalizations[:,np.newaxis,:], 0, 2)
        f['runtime'] = runtime
        f['eps'] = data['eps'] if 'eps' in data else 1.
        for k, v in data.items():
            if k not in ['r', 'theta', 'mu', 'eps']:
                f[k] = v


def fit_model_and_save_results(model_name, counts, K, save_path, **kwargs):
    fit, data, runtime = fit_model(model_name, counts, K, **kwargs)
    save_fit_results(fit, data, runtime, save_path)
