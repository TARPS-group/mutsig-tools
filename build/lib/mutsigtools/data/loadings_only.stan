data {
    int<lower=1> I;  // number of substitution types
    int<lower=1> K;  // number of signatures
    int<lower=0> X[I];  // substitution counts for the sample
    matrix<lower=0>[K, I] r;  // mutational signatures
    real<lower=0> a;  // theta prior hyperparameter
    real<lower=0> mu[K];  // prior expected loadings for each process
    real<lower=0> lik_power;
}

transformed data {
    vector<lower=0>[K] b;
    for (k in 1:K)
        b[k] = a / mu[k];
}

parameters {
    row_vector<lower=0>[K] theta;
}

transformed parameters {
    row_vector<lower=0>[I] rates = theta * r;
}

model {
    theta ~ gamma(a, b);
    if (lik_power == 1)
        X ~ poisson(rates);
    else {
        for (i in 1:I) {
            if (X[i] > 0)
                target += lik_power * X[i] * log(rates[i]);
            target += -lik_power * rates[i];
        }
    }
}

generated quantities {
    row_vector<lower=0>[K] theta_norm = 100 * theta / sum(theta);
}
