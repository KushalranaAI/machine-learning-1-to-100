---
title: Gaussian Mixtures & the EM Algorithm
order: 4
summary: Soft clustering with a mixture of Gaussians, the Expectation-Maximisation algorithm derived, why the likelihood never decreases, choosing k with BIC, and k-means as a special case.
level: advanced
minutes: 55
why: Gaussian mixtures give probabilistic, overlapping, elliptical clusters and a density model you can sample from or use for anomaly detection. EM is a general recipe for fitting any model with hidden variables (HMMs, topic models, missing data).
background: Pearson fitted a two-component mixture to crab measurements in 1894. Dempster, Laird and Rubin formalised the EM algorithm in 1977 - one of the most cited papers in statistics.
use_cases:
  - Soft customer segmentation with membership probabilities
  - Density estimation and anomaly scoring
  - Speaker identification (GMM-UBM), image segmentation
  - Any latent-variable model (EM generalises)
where_used:
  - 03-customer-segmentation
prerequisites:
  - 00-math-foundations/03-probability-statistics
  - 10-unsupervised/01-k-means
code:
  - mlscratch/cluster.py:GaussianMixture
demo: demo.py
pros:
  - Elliptical, overlapping clusters with probabilities
  - Principled model selection (likelihood, BIC)
cons:
  - Local optima - initialise from k-means, restart
  - Full covariances need many parameters (d² per component)
workflow: |
  flowchart LR
    A[init from k-means] --> B[E-step: responsibilities r_ik]
    B --> C[M-step: weights, means, covariances]
    C --> D[log-likelihood]
    D --> E{improved > tol?}
    E -->|yes| B
    E -->|no| F[soft clusters + density p x]
---

k-means gives every point to exactly one cluster and treats every cluster as a ball of the same size. Real groups overlap, stretch in one direction, and differ in spread, and a point halfway between two groups belongs to neither with certainty. A Gaussian mixture model describes the data as a blend of several bell-shaped distributions, each with its own centre, shape and share of the data, and assigns each point a probability of belonging to each. Fitting it requires the expectation-maximisation algorithm, which is the general method for models with unobserved variables.

## The model

A **Gaussian mixture** with $K$ components defines a probability density over the data:

$$
p(x) = \sum_{k=1}^K \pi_k\,\mathcal N(x\mid\mu_k, \Sigma_k), \qquad \pi_k \ge 0,\ \sum_k\pi_k = 1
$$

Each component is a normal distribution with mean $\mu_k$ and covariance matrix $\Sigma_k$, and the **mixing weight** $\pi_k$ is the fraction of the data that component accounts for. The model is easiest to read as a recipe for generating a point: choose a component $z$ at random with probabilities $\pi$, then draw $x$ from that component's normal distribution. The component $z$ is a **latent variable**. It is part of the model and is never observed; you see the points and not which component produced them.

That missing information is what makes fitting hard. The log-likelihood of the data is $\sum_i\log\sum_k\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)$, and the sum inside the logarithm couples the parameters of all components, so setting the derivatives to zero gives no closed-form solution. If the labels $z_i$ were known the problem would fall apart into $K$ separate ones, each with a closed-form answer: fit one normal distribution to each group. **Expectation-maximisation** (EM; Dempster, Laird and Rubin, 1977) alternates between estimating the labels softly from the current parameters and refitting the parameters from those soft labels.

## E-step: responsibilities

The E-step asks, for each point and each component, how probable it is that this component produced this point under the current parameters. Bayes' rule gives the answer, called the **responsibility**:

$$
r_{ik} = \frac{\pi_k\,\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\,\mathcal N(x_i\mid\mu_j,\Sigma_j)}
$$

The numerator is the prior probability of component $k$ times the density it assigns to $x_i$, and the denominator rescales so that each point's responsibilities sum to 1. A point at the centre of one component and far from the others has a responsibility near 1 for it. A point midway between two equal components has 0.5 for each. These are the soft assignments that k-means lacks.

Densities far from a component's mean are extremely small and underflow to zero, so the implementation works with log-densities and normalises with log-sum-exp, the same device as in softmax. The log-density of a multivariate normal needs $\Sigma_k^{-1}$ and $\log\det\Sigma_k$, and both come from one Cholesky factorisation of $\Sigma_k$, which is cheaper and more stable than forming the inverse.

## M-step: weighted maximum likelihood

The M-step refits each component as if the responsibilities were fractional memberships. Let $N_k = \sum_i r_{ik}$ be the effective number of points owned by component $k$. Then

$$
\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k}\sum_i r_{ik}x_i, \qquad \Sigma_k = \frac{1}{N_k}\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top + \epsilon I
$$

These are the ordinary formulas for a proportion, a mean and a covariance, with each point counted by its weight $r_{ik}$ instead of once. A point with responsibility 0.5 contributes half an observation to each of two components.

The term $\epsilon I$ (`reg_covar`, $10^{-6}$ by default) is not cosmetic. A component whose mean sits exactly on one data point can shrink its variance toward zero, which sends its density at that point, and with it the likelihood, to infinity. The maximum-likelihood problem for a mixture is unbounded in this way, and the small diagonal term keeps every covariance invertible and blocks the collapse.

## Worked example

Four points on a line, $0, 1, 2, 5$, and two components starting at $\mu_1 = 0$ and $\mu_2 = 4$ with variance 1 and weights 0.5 each. In the E-step the weights and normalising constants cancel, so $r_{i1} = e^{-x_i^2/2} / (e^{-x_i^2/2} + e^{-(x_i-4)^2/2})$. For $x = 0$ that is $1/(1 + e^{-8}) = 0.9997$. For $x = 1$ it is $e^{-0.5}/(e^{-0.5} + e^{-4.5}) = 0.982$. For $x = 2$, equally far from both means, it is 0.5. For $x = 5$ it is about $6 \times 10^{-6}$.

In the M-step, $N_1 = 0.9997 + 0.982 + 0.5 + 0 = 2.482$ and $N_2 = 1.518$, so the weights become 0.620 and 0.380. The first mean is $(0 + 0.982 + 2 \times 0.5)/2.482 = 0.799$ and the second is $(0.018 + 1 + 5)/1.518 = 3.964$. The first component moved right because it now half-owns the point at 2. Updating the variances as well gives 0.564 and 2.085, and the log-likelihood of the four points rises from $-8.74$ to $-7.30$.

On the demo's 2-D data, three elongated and overlapping components, EM converges in 15 iterations with the mean log-likelihood rising from $-4.1002$ to $-4.0049$. Its labels agree with the true components for 96.7% of points, against 86.1% for k-means, and 65 points have no responsibility above 0.8: the model reports them as ambiguous instead of guessing.

## Why the likelihood never decreases

EM is guaranteed never to lower the log-likelihood, and the reason is a bound. For any distribution $q(z)$ over the latent variables, Jensen's inequality gives the **evidence lower bound**:

$$
\log p(X\mid\theta) \ge \sum_z q(z)\log\frac{p(X, z\mid\theta)}{q(z)} = \text{ELBO}(q, \theta)
$$

where $\theta$ stands for all the parameters. The gap between the two sides is the Kullback-Leibler divergence from $q$ to the true posterior of $z$, which is zero only when they are equal.

The E-step sets $q$ to the exact posterior, the responsibilities, so the bound touches the log-likelihood at the current $\theta$. The M-step then raises the bound by maximising it over $\theta$ with $q$ fixed, and that maximisation is the weighted fit above. The log-likelihood is at least the bound, the bound went up, and it started equal to the old log-likelihood, so the new log-likelihood is at least the old one. The tests check this on every run. The guarantee is monotonic improvement to a local maximum, not the global one, so the result depends on the starting point, as with k-means.

## Choosing K, and the link to k-means

The likelihood cannot choose $K$, because more components always fit better. The **Bayesian information criterion** charges for parameters: $\text{BIC} = -2\log\hat L + p\log n$, where $\hat L$ is the maximised likelihood, $p$ is the number of free parameters and $n$ the number of points; lower is better. With full covariances in $d$ dimensions, $p = (K - 1) + Kd + Kd(d+1)/2$, which is 17 for $K = 3$ in 2 dimensions. In the demo BIC is 6999.2 at $K = 2$, 6119.8 at $K = 3$ and 6152.5 at $K = 4$, selecting the true value of 3.

k-means is a special case of this model. Force every covariance to be $\sigma^2 I$ with one shared $\sigma$, and let $\sigma$ shrink toward zero. The responsibilities sharpen until each point gives weight 1 to its nearest mean and 0 to the rest, the M-step for the means becomes a plain average of the assigned points, and EM becomes Lloyd's algorithm. Seen this way, k-means assumes spherical clusters of equal size, and the mixture model is what you get by dropping those assumptions.

## What it costs and where it breaks

The flexibility is paid for in parameters. A full covariance matrix has $d(d+1)/2$ entries, so 10 components in 50 dimensions need 13,259 parameters, and with few points per component the covariances are poorly estimated or singular. Each iteration costs $O(nKd^2)$ for the densities plus a $d \times d$ factorisation per component. Restricting the covariances to diagonal, or sharing one covariance across components, cuts the parameter count sharply at the price of less expressive shapes.

The model also assumes each cluster is a single ellipsoid. A curved cluster is approximated by several components, at which point the components no longer correspond to clusters, though the fitted density can still be good. The first-time mistakes are running one initialisation and trusting it, reading the hard labels and discarding the responsibilities that were the reason for using the model, and fitting full covariances in high dimensions without checking for components that have collapsed onto a few points.

## In production

scikit-learn's `GaussianMixture` exposes the trade-offs above as arguments. `covariance_type` selects `"full"`, `"tied"`, `"diag"` or `"spherical"`; the parameters are initialised from a k-means run by default; `reg_covar` is $10^{-6}$; and `n_init` defaults to 1, a single run. Its `bic` method computes the criterion for a fitted model, and `score_samples` returns the log-density of each point, which makes the same model a density-based anomaly detector. Start with `"diag"` or `"tied"` when the dimension is more than a few tens, set `n_init` to 5 or more, compare covariance types and $K$ by BIC, and inspect the fitted weights: a component with a weight near zero or a variance at the regularisation floor is a sign that $K$ is too large.

## Exercises

1. Run the demo: compare GMM and k-means on elongated, overlapping clusters.
2. Plot the log-likelihood per EM iteration - is it ever decreasing?
3. Use the fitted density $p(x)$ to flag the 1% least likely points as anomalies.
