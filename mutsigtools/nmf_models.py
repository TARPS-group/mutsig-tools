from collections import OrderedDict
from sklearn.decomposition import NMF
import pystan
import h5py
import numpy as np
import pandas

from . import util


loadings_only_model_code = """
data {
    int<lower=1> I;  // number of substitution types
    int<lower=1> K;  // number of signatures
    int<lower=0> X[I];  // substitution counts for the sample
    matrix<lower=0>[K, I] r;  // mutational signatures
    real<lower=0> a;  // theta prior hyperparameter
    real<lower=0> mu[K];  // prior expected loadings for each process
}

transformed data {
    vector<lower=0>[K] b;
    for (k in 1:K)
        b[k] = a / mu[k];
}

parameters {
    row_vector<lower=0>[K] theta;
}

model {
    theta ~ gamma(a, b);
    X ~ poisson(theta * r);
}

generated quantities {
    row_vector<lower=0>[K] theta_norm = 100 * theta / sum(theta);
}
"""

def compile_loadings_model():
    return pystan.StanModel(model_code=loadings_only_model_code,
                            model_name='infer_loadings')


def infer_loadings(model, sigs, sig_names, Xs, a=.1, rho=None, iters=3000,
                   chains=4, fits=OrderedDict(), normalize=True, seed=1):
    print('inferring loadings for {} samples'.format(len(Xs)))
    K, I = sigs.shape
    if rho is None:
        rho = np.ones(K)
    rho /= np.sum(rho)

    for s_ind, (sid, X) in enumerate(Xs.items()):
        if sid not in fits:
            mu = np.sum(X) * rho
            print(s_ind+1, 'Sample', sid)
            data = dict(I=I, K=K, X=X, r=sigs, a=a, mu=mu)
            stan_seed = (hash(sid) + seed) % np.iinfo(np.int32).max
            np.random.seed(stan_seed//2)
            init_fun = lambda chain_id: dict(
                theta=np.sum(mu) * np.random.dirichlet(np.ones(K)))
            ctrl_dict = dict(max_treedepth=15, adapt_delta=.95)
            fits[sid] = model.sampling(data=data, seed=stan_seed, chains=chains,
                                       iter=iters, init=init_fun,
                                       control=ctrl_dict)

    # construct dataframe with results
    loadings = pandas.DataFrame({ 'Signature' : sig_names })
    for sid, fit in fits.items():
        if normalize:
            loadings[sid] = np.mean(fit['theta_norm'], 0)
        else:
            loadings[sid] = np.mean(fit['theta'], 0)
        #loadings[sid + '-std'] = np.std(fit['theta_norm'], 0)

    return fits, loadings


gamma_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    real<lower=0> sample_activity_shape;
    real<lower=0> sample_activity_mean;
    real<lower=0> theta_shape;
    real<lower=0> subst_pop_shape;
    real<lower=0> subst_pop_mean;
    real<lower=0> r_shape;
}

parameters {
    matrix<lower=0>[K, J] theta;
    matrix<lower=0>[K, I] r;
    vector<lower=0>[J] sample_activities;
    vector<lower=0>[I] subst_popularities;
}

model {
    matrix[I, J] mutation_rates;

    sample_activities ~ gamma(sample_activity_shape,
                              sample_activity_shape / sample_activity_mean);
    subst_popularities ~ gamma(subst_pop_shape,
                               subst_pop_shape / subst_pop_mean);
    for (k in 1:K) {
        theta[k] ~ gamma(theta_shape, sample_activities / mu);
        r[k] ~ gamma(r_shape, subst_popularities);
    }
    mutation_rates = r' * theta;

    for (i in 1:I)
        X[i] ~ poisson(mutation_rates[i]);
}
"""

gamma_mu_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    real<lower=0> sample_activity_shape;
    real<lower=0> sample_activity_mean;
    real<lower=0> theta_shape;
    real<lower=0> subst_pop_shape;
    real<lower=0> subst_pop_mean;
    real<lower=0> r_shape;
}

parameters {
    matrix<lower=0>[K, J] theta;
    matrix<lower=0>[K, I] r;
    vector<lower=0>[J] sample_activities;
    vector<lower=0>[I] subst_popularities;
    vector<lower=0>[K] mu;
}

model {
    matrix[I, J] mutation_rates;

    sample_activities ~ gamma(sample_activity_shape,
                              sample_activity_shape / sample_activity_mean);
    subst_popularities ~ gamma(subst_pop_shape,
                               subst_pop_shape / subst_pop_mean);
    mu ~ gamma(subst_pop_shape, subst_pop_shape / subst_pop_mean);
    for (k in 1:K) {
        theta[k] ~ gamma(theta_shape, sample_activities / mu);
        r[k] ~ gamma(r_shape, subst_popularities);
    }
    mutation_rates = r' * theta;

    for (i in 1:I)
        X[i] ~ poisson(mutation_rates[i]);
}
"""

normalized_hypers_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    real<lower=0> rho[J];
    real<lower=0> J0;
    real<lower=0> alpha_shape;
    real<lower=0> alpha_rate;
    real<lower=0> a_shape;
    real<lower=0> a_rate;
    real<lower=0> eps;
    real<lower=0, upper=1> lik_power;
}

parameters {
    real<lower=0> alpha;
    real<lower=0> a;
    matrix<lower=0>[K, J] theta;
    simplex[I] r[K];
    vector<lower=0>[K] mu;
}

transformed parameters {
    vector<lower=0>[I] alpha_array = rep_vector(alpha, I);
    real<lower=0> a0 = J0 * a + 1;
    real<lower=0> b0 = eps * (a0 - 1);
}

model {
    real mutation_rate;

    alpha ~ gamma(alpha_shape, alpha_rate);
    a ~ gamma(a_shape, a_rate);
    for (k in 1:K) {
        mu[k] ~ inv_gamma(a0, b0);
        r[k] ~ dirichlet(alpha_array);
    }
    for (j in 1:J)
        for (k in 1:K)
            theta[k, j] ~ gamma(a, a / mu[k]);

    for (i in 1:I)
        for (j in 1:J) {
            mutation_rate = 0;
            for (k in 1:K)
                mutation_rate += r[k,i]*theta[k,j];
            if (lik_power == 1)
                X[i, j] ~ poisson(rho[j] * mutation_rate);
            else {
                if (X[i, j] > 0)
                    target += lik_power * X[i, j] * log(mutation_rate);
                target += -lik_power * rho[j] * mutation_rate;
            }
        }
}
"""

normalized_no_ard_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    real<lower=0> rho[J];
    real<lower=0> J0;
    real<lower=0> a;
    real<lower=0> eps;
    real<lower=0> alpha;
    real<lower=0, upper=1> lik_power;
}

transformed data {
    vector<lower=0>[I] alpha_array = rep_vector(alpha, I);
}

parameters {
    matrix<lower=0>[K, J] theta;
    simplex[I] r[K];
    vector<lower=0>[K] mu;
}

model {
    real mutation_rate;

    for (k in 1:K) {
        mu[k] ~ inv_gamma(eps, eps);
        r[k] ~ dirichlet(alpha_array);
    }
    for (j in 1:J)
        for (k in 1:K)
            theta[k, j] ~ gamma(a, a / mu[k]);

    for (i in 1:I)
        for (j in 1:J) {
            mutation_rate = 0;
            for (k in 1:K)
                mutation_rate += r[k,i]*theta[k,j];
            if (lik_power == 1)
                X[i, j] ~ poisson(rho[j] * mutation_rate);
            else {
                if (X[i, j] > 0)
                    target += lik_power * X[i, j] * log(mutation_rate);
                target += -lik_power * rho[j] * mutation_rate;
            }
        }
}
"""

normalized_gamma_ard_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    real<lower=0> rho[J];
    real<lower=0> J0;
    real<lower=0> a;
    real<lower=0> alpha;
    real<lower=0, upper=1> lik_power;
}

transformed data {
    real<lower=0> total_count = 0;
    real<lower=0> scale;
    real<lower=0> a0;
    real<lower=0> b0;
    vector<lower=0>[I] alpha_array = rep_vector(alpha, I);
    for (i in 1:I)
        for (j in 1:J)
            total_count += X[i, j];
    scale = total_count / mean(rho) / J;
    a0 = 1./K;
    b0 = 1./scale;
}

parameters {
    matrix<lower=0>[K, J] theta;
    simplex[I] r[K];
    vector<lower=0>[K] mu;
}

model {
    real mutation_rate;

    for (k in 1:K) {
        mu[k] ~ gamma(a0, b0);
        r[k] ~ dirichlet(alpha_array);
    }
    for (j in 1:J)
        for (k in 1:K)
            theta[k, j] ~ gamma(a, a / mu[k]);

    for (i in 1:I)
        for (j in 1:J) {
            mutation_rate = 0;
            for (k in 1:K)
                mutation_rate += r[k,i]*theta[k,j];
            if (lik_power == 1)
                X[i, j] ~ poisson(rho[j] * mutation_rate);
            else {
                if (X[i, j] > 0)
                    target += lik_power * X[i, j] * log(mutation_rate);
                target += -lik_power * rho[j] * mutation_rate;
            }
        }
}
"""

normalized_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    real<lower=0> rho[J];
    real<lower=0> J0;
    real<lower=0> a;
    real<lower=0> alpha;
    real<lower=0> eps;
    real<lower=0, upper=1> lik_power;
}

transformed data {
    real<lower=0> a0 = J0 * a + 1;
    real<lower=0> b0 = eps * (a0 - 1);
    vector<lower=0>[I] alpha_array = rep_vector(alpha, I);
}

parameters {
    matrix<lower=0>[K, J] theta;
    simplex[I] r[K];
    vector<lower=0>[K] mu;
}

model {
    real mutation_rate;

    for (k in 1:K) {
        mu[k] ~ inv_gamma(a0, b0);
        r[k] ~ dirichlet(alpha_array);
    }
    for (j in 1:J)
        for (k in 1:K)
            theta[k, j] ~ gamma(a, a / mu[k]);

    for (i in 1:I)
        for (j in 1:J) {
            mutation_rate = 0;
            for (k in 1:K)
                mutation_rate += r[k,i]*theta[k,j];
            if (lik_power == 1)
                X[i, j] ~ poisson(rho[j] * mutation_rate);
            else {
                if (X[i, j] > 0)
                    target += lik_power * X[i, j] * log(mutation_rate);
                target += -lik_power * rho[j] * mutation_rate;
            }
        }
}
"""

unnormalized_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    row_vector<lower=0>[J] rho;
    real<lower=0> J0;
    real<lower=0> a;
    real<lower=0> alpha;
    real<lower=0> eps;
}

transformed data {
    real<lower=0> a0 = J0 * a + 1;
    real<lower=0> b0 = eps * (a0 - 1);
}

parameters {
    matrix<lower=0>[K, J] theta;
    matrix<lower=0>[K, I] r;
    vector<lower=0>[K] mu;
}

model {
    matrix[I, J] mutation_rates;

    mu ~ inv_gamma(a0, b0);
    for (k in 1:K) {
        theta[k] ~ gamma(a, a / mu[k]);
        r[k] ~ gamma(alpha, alpha / mu[k]);
    }
    mutation_rates = r' * theta;

    for (i in 1:I)
        X[i] ~ poisson(rho .* mutation_rates[i]);
}
"""

power_unnormalized_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    //matrix<lower=0>[I, J] X;
    int<lower=0> X[I, J];
    vector<lower=0>[J] rho;
    real<lower=0> J0;
    real<lower=0> a;
    real<lower=0> alpha;
    real<lower=0> eps;
    real<lower=0, upper=1> lik_power;
}

transformed data {
    real<lower=0> a0 = J0 * a + 1;
    real<lower=0> b0 = eps * (a0 - 1);
}

parameters {
    matrix<lower=0>[K, J] theta;
    matrix<lower=0>[K, I] r;
    row_vector<lower=0>[K] inv_mu;
}

model {
    matrix[I, J] mutation_rates;

    inv_mu ~ gamma(a0, b0);
    for (k in 1:K) {
        theta[k] ~ gamma(a, a * inv_mu[k]);
        r[k] ~ gamma(alpha, alpha * inv_mu[k]);
    }
    // theta prior
    # if (a != 1)
    #     target += (a-1) * sum(log(theta));
    # target += -a * sum(inv_mu*theta);
    #
    # // r prior
    # if (alpha != 1)
    #     target += (alpha-1) * sum(log(r));
    # target += -alpha * sum(inv_mu*theta);

    // likelihood
    mutation_rates = r' * theta;
    # for (j in 1:J)
    #     for (i in 1:I)
    #         target += lik_power * lmultiply(X[i,j], mutation_rates[i,j]);
    # target += -lik_power * sum(mutation_rates * rho);
    for (i in 1:I)
        X[i] ~ poisson(rho' .* mutation_rates[i]);
}
"""

unnormalized_model_infer_a_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    row_vector<lower=0>[J] rho;
    real<lower=0> J0;
    real<lower=0> alpha;
    real<lower=0> eps;
}

transformed data {
    real<lower=0> a0_a = 4;
    real<lower=0> b0_a = 3;
}

parameters {
    matrix<lower=0>[K, J] theta;
    matrix<lower=0>[K, I] r;
    vector<lower=0>[K] mu;
    real<lower=0> a;
}

transformed parameters {
    real<lower=0> a0 = J0 * a + 1;
    real<lower=0> b0 = eps * (a0 - 1);
}

model {
    matrix[I, J] mutation_rates;

    a ~ inv_gamma(a0_a, b0_a);
    mu ~ inv_gamma(a0, b0);
    for (k in 1:K) {
        theta[k] ~ gamma(a, a / mu[k]);
        r[k] ~ gamma(alpha, alpha / mu[k]);
    }
    mutation_rates = r' * theta;

    for (i in 1:I)
        X[i] ~ poisson(rho .* mutation_rates[i]);
}
"""


unnormalized_horseshoe_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    int<lower=0> rho[J];
    real<lower=0> tau0;
    real<lower=0> a;
    real<lower=0> alpha;
}


parameters {
    matrix<lower=0>[J, K] theta;
    matrix<lower=0>[K, I] r;
    vector<lower=0>[K] mu;
}

model {
    real b;
    real beta;
    matrix[J, I] mutation_rates;

    for (k in 1:K) {
        mu[k] ~ inv_gamma(a0, b0);
        b = a / mu[k];
        beta = alpha / mu[k];
        for (i in 1:I)
            r[k, i] ~ gamma(alpha, beta);
        for (j in 1:J)
            theta[j, k] ~ gamma(a, b);
    }

    mutation_rates = theta * r;
    for (i in 1:I)
        for (j in 1:J)
            X[i, j] ~ poisson(rho[j] * mutation_rates[j, i]);
}
"""


unnormalized_approx_model_code = """
data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    matrix<lower=0>[I, J] X;
    row_vector<lower=0>[J] rho;
    real<lower=0> J0;
    real<lower=0> alpha;
    real<lower=0> eps;
    real xi1;
    real xi2;
}

transformed data {
    matrix<lower=0, upper=1>[I, J] Xnonzero = rep_matrix(0, I, J);
    real<lower=0> a = 1;
    real<lower=0> a0 = J0 * a + 1;
    real<lower=0> b0 = eps * (a0 - 1);
    for (j in 1:J)
        for (i in 1:I)
            if (X[i,j] > 0)
                Xnonzero[i,j] = 1;
}

parameters {
    matrix<lower=0>[K, I] r;
    vector<lower=0>[K] mu;
}

model {
    matrix[K, K] xi2mumu;
    matrix[K, J] rXnonzero;
    vector[K] bj;
    matrix[K, K] Aj;

    mu ~ inv_gamma(a0, b0);
    for (k in 1:K)
        r[k] ~ gamma(alpha, alpha / mu[k]);

    xi2mumu = 2 * xi2 * mu * mu';
    rXnonzero = r * Xnonzero;
    for (j in 1:J) {
        bj = (xi1 * col(rXnonzero,j) - 1) .* mu - 1;
        Aj = rep_matrix(0, K, K);
        for (i in 1:I) {
            if (X[i,j] > 0)
                Aj += col(r,i) * col(r,i)' / X[i,j];
        }
        Aj .*= -xi2mumu;
        target += -.5 * log_determinant(Aj);
        target += -.5 * bj' * (Aj \ bj);
    }
}

// generated quantities {
//      matrix<lower=0>[K, J] theta;
// }
"""



def compile_model(model_name):
    if model_name == 'unnormalized':
        return pystan.StanModel(model_code=unnormalized_model_code,
                                model_name='unnormalized_NMF')
    elif model_name == 'power_unnormalized':
        return pystan.StanModel(model_code=power_unnormalized_model_code,
                                model_name='power_unnormalized_NMF')
    elif model_name == 'unnormalized_infer_a':
        return pystan.StanModel(model_code=unnormalized_model_infer_a_code,
                                model_name='unnormalized_infer_a_NMF')
    elif model_name == 'normalized':
        return pystan.StanModel(model_code=normalized_model_code,
                                model_name='normalized_NMF')
    elif model_name == 'normalized_hypers':
        return pystan.StanModel(model_code=normalized_hypers_model_code,
                                model_name='normalized_hypers_NMF')
    elif model_name == 'normalized_no_ard':
        return pystan.StanModel(model_code=normalized_no_ard_model_code,
                                model_name='normalized_no_ard_NMF')
    elif model_name == 'normalized_gamma_ard':
        return pystan.StanModel(model_code=normalized_gamma_ard_model_code,
                                model_name='normalized_gamma_ard_NMF')
    elif model_name == 'unnormalized_approx':
        return pystan.StanModel(model_code=unnormalized_approx_model_code,
                                model_name='unnormalized_approx_NMF')
    elif model_name == 'gamma':
        return pystan.StanModel(model_code=gamma_model_code,
                                model_name='gamma_NMF')
    else:
        raise ValueError('invalid model_or_type "{}"'.format(model_name))


def fit_model(model_or_type, counts, K, J0=None, a=1., alpha=0.5, eps=0.001,
              lik_power=1., no_rho=False, seed=1, chains=1, iters=1000,
              alg='MCMC', **kwargs):
    if alg not in ['MCMC', 'VB', 'MAP']:
        raise ValueError('invalid algorithm "{}"'.format(alg))
    I, J = counts.shape
    print('fitting {} signatures from {} samples and {} mutation types'.format(K, J, I))
    J0 = J0 or J
    rho = np.ones(J) if no_rho else .01 * np.sum(counts, axis=0)
    print('seed =', seed)
    if isinstance(model_or_type, str):
        model = compile_model(model_or_type)
    else:
        model = model_or_type
    if model.model_name.startswith('gamma_NMF'):
        data = dict(I=I, J=J, K=K, X=counts, sample_activity_shape=alpha,
                    theta_shape=alpha, subst_pop_shape=alpha, r_shape=alpha,
                    sample_activity_mean=a, subst_pop_mean=a)
    elif model.model_name.startswith('normalized_hypers'):
        data = dict(I=I, J=J, K=K, X=counts, rho=rho, J0=J0, eps=eps,
                    a_shape=a, a_rate=a, alpha_shape=2, alpha_rate=2/alpha)
    elif model.model_name.startswith('normalized_gamma_ard'):
        data = dict(I=I, J=J, K=K, X=counts, rho=rho, J0=J0, a=a, alpha=alpha)
    else:
        data = dict(I=I, J=J, K=K, X=counts, rho=rho, J0=J0, a=a, alpha=alpha,
                    eps=eps)
    if (model.model_name.startswith('power')
        or model.model_name.startswith('normalized')):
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
    print(init_fun())
    with util.Timer('inference') as timer:
        if alg == 'MCMC':
            fit = model.sampling(data=data, seed=seed, chains=chains,
                                 iter=iters, check_hmc_diagnostics=False,
                                 init=init_fun, **kwargs)
            pystan.check_hmc_diagnostics(fit)
        elif alg == 'VB':
            fit = model.vb(data=data, seed=seed, iter=iters*100, **kwargs)
        else:
            fit = model.optimizing(data=data, seed=seed, iter=iters*100,
                                   **kwargs)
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
        f['a'] = data['a']
        f['alpha'] = data['alpha']
        f['eps'] = data['eps'] if 'eps' in data else 1.
        f['rho'] = data['rho']
        f['J0'] = data['J0']


def fit_model_and_save_results(model_or_type, counts, K, save_path, **kwargs):
    fit, data, runtime = fit_model(model_or_type, counts, K, **kwargs)
    save_fit_results(fit, data, runtime, save_path)
