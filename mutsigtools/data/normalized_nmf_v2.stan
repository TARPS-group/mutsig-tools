data {
    int<lower=1> I;
    int<lower=1> J;
    int<lower=1> K;   // maximum number of components
    int<lower=0> X[I, J];
    row_vector<lower=0>[J] rho;
    real<lower=0> alpha;
    real<lower=0> alpha0;
    real<lower=0> eps;
    real<lower=0> a0;
    real<lower=0> b0;
    real<lower=0, upper=1> lik_power;

}

transformed data {
    vector<lower=0>[I] alpha_array = rep_vector(alpha, I);
}

parameters {
    matrix<lower=0>[K, J] theta;
    simplex[I] r[K];
    vector<lower=0>[K] mu;
    vector<lower=0>[K] a;
}

model {
    real mutation_rate;

    for (k in 1:K) {
        mu[k] ~ inv_gamma(alpha0, eps);
        a[k] ~ inv_gamma(a0, b0);
        theta[k] ~ gamma(a[k], a[k] / mu[k]);
        r[k] ~ dirichlet(alpha_array);
    }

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
