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
