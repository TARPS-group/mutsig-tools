data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;
    int<lower=0> X[I, J];
    simplex[I] r[K];
    real<lower=0> rho[J];
    real<lower=0> a0;
    real<lower=0> b0;
    real<lower=0, upper=1> lik_power;
}

parameters {
    matrix<lower=0>[K, J] theta;
    vector<lower=0>[K] mu;
    vector<lower=0>[K] a;
}

model {
    real mutation_rate;

    for (k in 1:K) {
        mu[k] ~ inv_gamma(a0, b0);
        a[k] ~ inv_gamma(4, 2);
    }
    for (j in 1:J)
        for (k in 1:K) 
            theta[k, j] ~ gamma(a[k], a[k] / mu[k]);

    for (i in 1:I)
        for (j in 1:J) {
            mutation_rate = 0;
            for (k in 1:K)
                mutation_rate += r[k,i]*theta[k,j];
            if (lik_power == 1)
                X[i, j] ~ poisson(mutation_rate);
            else {
                if (X[i, j] > 0)
                    target += lik_power * X[i, j] * log(mutation_rate);
                target += -lik_power * mutation_rate;
            }
        }
}
