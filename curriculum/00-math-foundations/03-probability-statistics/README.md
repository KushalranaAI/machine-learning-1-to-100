---
title: Probability & Statistics
order: 3
summary: Random variables, distributions, expectation and variance, Bayes' rule, maximum likelihood, the central limit theorem and hypothesis tests.
level: beginner
minutes: 55
why: Data is noisy and models are uncertain. Probability explains where loss functions come from (MSE = Gaussian likelihood, log-loss = Bernoulli likelihood), powers naive Bayes and Gaussian mixtures, and statistics tells you whether a model improvement is real or luck.
background: Bayes' theorem (1763), Gauss's normal distribution (1809) and Fisher's maximum likelihood (1912-1922) are the foundations. Statistical learning theory connects them to modern ML.
use_cases:
  - Choosing a loss function by maximum likelihood
  - Naive Bayes spam filters and Gaussian mixture clustering
  - A/B tests and comparing two models
  - Confidence intervals for metrics
  - Detecting anomalies as low-probability points
where_used:
  - 04-spam-detector
  - 03-customer-segmentation
code:
  - mlscratch/naive_bayes.py:GaussianNB
  - mlscratch/cluster.py:GaussianMixture
demo: demo.py
widgets:
  - distributions
workflow: |
  flowchart LR
    A[Assume a data distribution p x θ] --> B[Write the likelihood]
    B --> C[Take -log → a loss]
    C --> D[Minimise → MLE parameters]
    D --> E[Quantify uncertainty: CIs, tests]
---

A model trained on one sample of data gives a different answer on the next sample, and a test score of 85% on 200 rows is compatible with a true accuracy anywhere from 80% to 90%. Without probability you cannot say where a loss function comes from, and without statistics you cannot tell a real improvement from a lucky draw. This lesson covers the six ideas the rest of the course leans on, each with a number you can reproduce.

## Random variables and distributions

A **random variable** $X$ assigns a number to each outcome of an uncertain process: 1 if a user clicks, the count of words in an email, the error of a sensor. Its **distribution** says how likely each value is. A discrete variable has a **probability mass function** (PMF) $P(X = k)$, whose values sum to 1. A continuous variable has a **probability density function** (PDF) $p(x)$, whose integral is 1, and probabilities are areas under it.

That difference causes real bugs. For a continuous variable, $P(X = x)$ is zero for every single value, and the density is not a probability: a Gaussian with $\sigma = 0.1$ has density $3.99$ at its mean. Code that expects "probabilities" below 1 breaks on densities, and code that multiplies many of them overflows or underflows. The Gaussian density, which the rest of the course uses most, is $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$. Choosing a distribution is a modelling decision about what the data is: a count, a yes/no, a waiting time.

| Distribution | Models | Parameters | Mean | Variance |
|--------------|--------|------------|------|----------|
| Bernoulli | yes/no (click, spam) | $p$ | $p$ | $p(1-p)$ |
| Binomial | # successes in $n$ trials | $n, p$ | $np$ | $np(1-p)$ |
| Poisson | counts per interval | $\lambda$ | $\lambda$ | $\lambda$ |
| Gaussian | measurement noise, heights | $\mu, \sigma^2$ | $\mu$ | $\sigma^2$ |
| Exponential | waiting times | $\lambda$ | $1/\lambda$ | $1/\lambda^2$ |
| Multinomial | word counts | $n, \theta_1..\theta_K$ | $n\theta_k$ | $n\theta_k(1-\theta_k)$ |

## Expectation, variance, covariance

Three numbers summarise a distribution and a pair of them. The **expectation** is the probability-weighted average, the **variance** is the expected squared distance from it, and the **covariance** measures whether two variables move together:

$$
\mathbb{E}[X] = \sum_x x\,p(x), \quad \mathrm{Var}(X) = \mathbb{E}[(X-\mu)^2], \quad \mathrm{Cov}(X,Y) = \mathbb{E}[(X-\mu_X)(Y-\mu_Y)]
$$

For a Bernoulli variable with $p = 0.85$ (a classifier that is right 85% of the time), the mean is $0.85$ and the variance is $0.85 \times 0.15 = 0.1275$, so the standard deviation is $0.357$. The fact that makes statistics work is that variances of independent variables add. The mean of $n$ independent draws therefore has variance $\sigma^2/n$, which is the source of every $\sqrt{n}$ later in this lesson.

Covariance depends on units, so it is divided by both standard deviations to give the **correlation** $\rho = \mathrm{Cov}(X,Y)/(\sigma_X\sigma_Y) \in [-1, 1]$. Correlation measures linear association only. Take $X$ uniform on $[-1, 1]$ and $Y = X^2$: $Y$ is fully determined by $X$, yet $\mathrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ and the correlation is exactly zero. A feature with zero correlation to the target can still be the most useful one for a tree or a neural network.

## Conditional probability and Bayes' rule

$P(A \mid B)$ is the probability of $A$ among the cases where $B$ happened. Data usually gives you the conditional in the direction you do not need: you can count how often spam contains a word, but a filter must decide how likely an email is spam given the word. **Bayes' rule** reverses the direction:

$$
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)} \qquad \text{posterior} = \frac{\text{likelihood}\times\text{prior}}{\text{evidence}}
$$

### Worked example: one word in a spam filter

20% of email is spam (the prior). The word "lottery" appears in 40% of spam and in 0.5% of legitimate mail (the likelihoods). The evidence is the overall rate of the word, $0.4 \times 0.2 + 0.005 \times 0.8 = 0.084$. So $P(\text{spam}\mid\text{lottery}) = 0.08 / 0.084 = 0.952$, the number the demo prints. Naive Bayes is this calculation repeated for every word, with the likelihoods multiplied as if words were independent.

The prior matters as much as the likelihood. Keep the same word statistics but let only 1% of mail be spam: the posterior becomes $0.004 / (0.004 + 0.00495) = 0.447$. The same evidence that made spam near certain now leaves it less likely than not. Ignoring the prior, known as the base-rate fallacy, is how a test that is "99% accurate" produces mostly false alarms on a rare condition.

## Maximum likelihood: where loss functions come from

Given data $x_1, \dots, x_n$ and a model $p(x \mid \theta)$, **maximum likelihood estimation** (MLE) picks the parameters under which the observed data is most probable. For independent samples the joint probability is a product, and taking the negative logarithm turns it into a sum to minimise:

$$
\hat\theta = \arg\max_\theta \prod_i p(x_i \mid \theta) = \arg\min_\theta \; -\sum_i \log p(x_i\mid\theta)
$$

The logarithm does not move the optimum, because it is increasing, and it is a numerical necessity: the product of 1,000 probabilities of $0.1$ is $10^{-1000}$, which is zero in 64-bit floats, while the sum of their logs is $-2302.6$. Each loss in this course is a negative log-likelihood under a noise assumption. If $y = w^\top x + \varepsilon$ with Gaussian noise $\varepsilon\sim\mathcal N(0,\sigma^2)$, then $-\log p = \frac{(y - w^\top x)^2}{2\sigma^2} + \text{const}$, which is **mean squared error**. If labels are Bernoulli with $p = \sigma(w^\top x)$, then $-\log p = -[y\log p + (1-y)\log(1-p)]$, which is **log-loss**. Laplace noise, with heavier tails, gives **mean absolute error**.

So choosing a loss is choosing a noise model, and squared error is fragile to outliers because a Gaussian says large errors almost never happen. Adding a prior on the weights and maximising the posterior (MAP estimation) gives regularisation: a Gaussian prior is **Ridge**, a Laplace prior is **Lasso**. The demo confirms the simplest case: a grid search over $\mu$ for 500 Gaussian draws finds $4.950$ against a sample mean of $4.946$, equal to within the grid spacing of $0.01$. MLE has a known cost on small samples: its variance estimate divides by $n$, not $n-1$, and is biased low.

## Law of large numbers and central limit theorem

The **law of large numbers** says the sample mean $\bar X_n$ converges to the true mean $\mu$ as $n$ grows. It justifies estimating an expected loss by averaging over a dataset. The **central limit theorem** (CLT) says how fast and in what shape: for independent draws from any distribution with finite variance $\sigma^2$, $\bar X_n \approx \mathcal{N}(\mu, \sigma^2/n)$ for large $n$. The standard deviation of the mean, $\sigma/\sqrt{n}$, is called the **standard error**.

The $\sqrt{n}$ sets the economics of data: to halve the uncertainty you need 4 times the samples, and to gain one more decimal digit you need 100 times. The demo averages $n$ draws from an exponential distribution, which is strongly skewed, 20,000 times. At $n = 1$ the histogram is the skewed original; at $n = 50$ it is close to a bell with standard deviation near the predicted $1/\sqrt{50} = 0.141$. The theorem breaks when its conditions do: correlated samples (rows from the same user, adjacent time steps) shrink the uncertainty more slowly than $\sqrt{n}$, and heavy-tailed distributions without a finite variance, such as the Cauchy, have sample means that never settle.

## Confidence intervals and hypothesis tests

The CLT turns a point estimate into a range. A 95% **confidence interval** for a mean is $\bar x \pm 1.96\,\frac{s}{\sqrt n}$, and for an accuracy $\hat p$ measured on $n$ test samples it is $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$. For 85% accuracy the demo prints $[0.780, 0.920]$ on 100 samples, $[0.828, 0.872]$ on 1,000 and $[0.843, 0.857]$ on 10,000. A test set of 200 rows gives $\pm 5$ points, so it cannot separate an 85% model from an 88% one. The formula fails near 0% or 100% and for small $n$ (it gives zero width at 100% accuracy); the Wilson score interval is the standard replacement.

A **hypothesis test** asks whether an observed difference could be chance. State a null hypothesis $H_0$ (no difference), compute a statistic, and find the **p-value**: the probability of a statistic at least this extreme if $H_0$ were true. The demo's permutation test shuffles the labels "model A" and "model B" 5,000 times to build that distribution directly. Its two simulated models have true accuracies of 80% and 84%, yet on 400 samples each the observed gap is $+0.010$ and the p-value is $0.392$: a real 4-point difference went undetected in that draw. The **bootstrap** applies the same resampling idea to intervals, recomputing a statistic on samples drawn with replacement; for the median of 300 skewed incomes the demo gets $21{,}030$ with a 95% interval of $[18{,}217, 23{,}703]$. It is also the basis of bagging in Part 9.

## What engineers get wrong first

A p-value of $0.03$ does not mean a 3% chance that the null hypothesis is true. It is the probability of the data given the null, and turning it around requires a prior, exactly as in the spam example. The practical damage comes from repetition: compare 20 model variants against a baseline at the 5% level when none is better, and the chance that at least one looks significant is $1 - 0.95^{20} = 0.64$. Tuning on the test set is the same error with more steps.

The second mistake is reporting a metric without its interval, which invites decisions on noise: a gain of one point on 1,000 test rows is inside the $\pm 2.2$-point interval above. The third is treating rows as independent when they are not. Ten thousand rows from 50 users carry closer to 50 users' worth of information about a new user, and an interval computed with $n = 10{,}000$ is far too narrow.

## In production

Every naive Bayes implementation you will use works in log space, for the underflow reason given above. scikit-learn's `GaussianNB` computes a joint log-likelihood, the log prior plus a sum of log densities per feature, and picks the largest; `mlscratch/naive_bayes.py` does the same in `_joint_log_likelihood`. Both also guard against a second failure: a feature that is constant within a class has variance zero, and its density is infinite. The `var_smoothing` parameter (default $10^{-9}$) adds that fraction of the largest feature variance to every variance before the density is evaluated. When you write probabilistic code, sum log-probabilities instead of multiplying probabilities, use a log-sum-exp routine when you must add probabilities, and put a floor under every estimated variance or count.

## Exercises

1. In the interactive visual, set an exponential distribution with $\lambda = 1$ and $n = 30$. Is the histogram of the mean symmetric? Compare its standard deviation with $1/\sqrt{30}$.
2. Show that maximising the Gaussian likelihood for $\mu$ gives the sample mean.
3. Use the demo's bootstrap to compute a 95% interval for the median of a skewed sample. Then rerun the permutation test with 4,000 samples per model instead of 400 and predict the p-value first.
