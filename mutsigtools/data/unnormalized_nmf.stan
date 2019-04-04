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
