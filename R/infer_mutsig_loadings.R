library("rstan")
options(mc.cores = parallel::detectCores())
rstan_options(auto_write = TRUE)

.model = stan_model('mutsig_loadings.stan', model_name='mutsig_loadings')

# counts should be a length I vector
# signatures should be a K x I matrix
infer_loadings = function(counts, signatures, map.solution=FALSE, a=.1, iter=3000, chains=4) {
  I = length(counts)
  if (I != ncol(signatures)) {
    stop("length of counts and number of signature columns must be equal")
  }
  K = nrow(signatures)
  mu = rep(mean(counts), K)
  data = list(I = I, K = K, X = counts, r = signatures, a = a, mu = mu)
  #model = stan_model('mutsig_loadings.stan', model_name='mutsig_loadings')
  if (map.solution) {
    return (optimizing(.model, data=data)[[1]])
  } else {
    fit = sampling(.model, data=data, iter=iter, chains=chains,
                   control=list(adapt_delta=0.95, max_treedepth=15))
    return (as.matrix(fit)[,1:K])
  }
}
