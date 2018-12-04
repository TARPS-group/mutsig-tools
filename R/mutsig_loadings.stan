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
