---
title: Naive Bayes
order: 4
summary: Bayes' rule plus conditional independence - Gaussian, multinomial and Bernoulli variants, Laplace smoothing, log-space computation and why "naive" still works.
level: beginner
minutes: 45
why: Naive Bayes trains in one pass over the data, needs very little of it, scales to huge vocabularies and is a remarkably strong text classifier - the original spam filters were naive Bayes.
background: Bayes' theorem (1763). Naive Bayes appeared in early information retrieval (Maron, 1961) and became famous for spam filtering (Sahami et al., 1998; Paul Graham's "A Plan for Spam", 2002).
use_cases:
  - Spam and phishing filters
  - Document categorisation and sentiment
  - Medical diagnosis from symptoms
  - Fast baselines on large, high-dimensional data
where_used:
  - 04-spam-detector
prerequisites:
  - 00-math-foundations/03-probability-statistics
code:
  - mlscratch/naive_bayes.py:GaussianNB
  - mlscratch/naive_bayes.py:MultinomialNB
  - mlscratch/naive_bayes.py:BernoulliNB
  - cpp/include/mlcpp/naive_bayes.hpp
demo: demo.py
widgets:
  - naive-bayes
pros:
  - Extremely fast training and prediction, tiny memory
  - Works with very little data and thousands of features
cons:
  - The independence assumption is usually false → probabilities are over-confident
  - Gaussian NB can't model correlated features or complex boundaries
workflow: |
  flowchart LR
    A[training data] --> B[class priors P y]
    A --> C[per-class feature likelihoods P xⱼ given y]
    D[new x] --> E[log P y + Σⱼ log P xⱼ given y]
    B & C --> E
    E --> F[argmax / softmax → class probabilities]
---

To classify a message of 50 words you would like to know how probable that exact combination of words is in spam and in legitimate mail. No dataset is large enough to estimate that: with a vocabulary of 10,000 words the number of possible combinations is astronomically larger than any corpus. Naive Bayes makes one drastic simplification, treating every feature as independent of the others once the class is known, and the problem collapses into counting. The assumption is false for almost all real data, and the classifier it produces is fast, needs little data and is hard to beat as a first baseline on text.

## Bayes' rule for classification

Bayes' rule turns the question "how probable is this class, given these features?" into quantities you can estimate from labelled data:

$$
P(y\mid x) = \frac{P(x\mid y)\,P(y)}{P(x)} \;\propto\; P(y)\,P(x\mid y)
$$

$P(y)$ is the **prior**, the fraction of training rows in each class. $P(x\mid y)$ is the **likelihood**, how probable these features are within class $y$. The denominator $P(x)$ is the same for every class, so it does not affect which class wins and can be dropped. The difficulty is the likelihood, which is a joint distribution over all $d$ features. The **naive** assumption replaces it with a product of one-dimensional distributions, treating the features as conditionally independent given the class:

$$
P(x\mid y) = \prod_{j=1}^d P(x_j\mid y)
$$

Now each class needs $d$ separate one-dimensional estimates, each of which can be made from a few examples. The prediction is the class with the largest product, and in practice the largest sum of logarithms:

$$
\hat y = \arg\max_c\; \Big[\log P(y=c) + \sum_j \log P(x_j\mid y=c)\Big]
$$

The logarithm is a necessity. A 1,000-word document with per-word probabilities around 0.01 has a likelihood near $10^{-2000}$, and the smallest positive 64-bit float is about $5 \times 10^{-324}$, so the product is computed as exactly 0 for every class. The sum of logs is about $-4{,}605$, an ordinary number. To recover probabilities from log-scores, subtract the largest score before exponentiating, the same log-sum-exp step used for softmax.

## Three variants

The variants differ only in the one-dimensional distribution assumed for each feature, and you choose by the type of the features. **Gaussian naive Bayes** is for continuous features. It models each feature within each class as a normal distribution, $P(x_j\mid c) = \mathcal{N}(x_j;\,\mu_{cj}, \sigma^2_{cj})$, and training computes a mean and a variance per feature per class. A small constant, `var_smoothing`, is added to every variance so that a feature that is constant within a class does not produce a division by zero. Because each class has its own variances, the decision boundary is quadratic. On Iris the demo reaches a cross-validated accuracy of 0.960, and the fitted petal-length means of 1.46, 4.26 and 5.55 show why: the classes sit at different places along that feature.

**Multinomial naive Bayes** is for counts, such as the number of times each word appears in a document. It models a document as draws of words from a class-specific distribution $\theta_c$ over the vocabulary:

$$
P(x\mid c) \propto \prod_j \theta_{cj}^{x_j}, \qquad \hat\theta_{cj} = \frac{N_{cj} + \alpha}{N_c + \alpha d}
$$

where $N_{cj}$ is the total count of word $j$ in the training documents of class $c$, $N_c$ is the total word count of that class, $d$ is the vocabulary size and $\alpha$ is a smoothing constant explained below. The log-likelihood $\sum_j x_j\log\theta_{cj}$ is linear in the counts, so multinomial naive Bayes is a linear classifier whose weights are set by counting instead of by optimisation. **Bernoulli naive Bayes** uses only whether each word is present, $P(x\mid c) = \prod_j \theta_{cj}^{x_j}(1-\theta_{cj})^{1-x_j}$, so the absence of a word is evidence too. It suits short texts, where counts above 1 are rare.

## Worked example

The demo trains on 11 short messages, 5 spam and 6 legitimate ("ham"), with a vocabulary of 31 distinct words. The spam messages contain 22 words in total and the ham messages 29. The priors are $5/11 = 0.455$ for spam and $6/11 = 0.545$ for ham. With $\alpha = 1$, the word "free" appears 3 times in spam and once in ham, so $\hat\theta_{spam,free} = (3+1)/(22+31) = 4/53$ and $\hat\theta_{ham,free} = (1+1)/(29+31) = 2/60$. "prize" appears twice in spam and never in ham: $3/53$ and $1/60$.

Classify the message "free prize". The spam score is $\ln\frac{5}{11} + \ln\frac{4}{53} + \ln\frac{3}{53} = -0.788 - 2.584 - 2.872 = -6.244$. The ham score is $\ln\frac{6}{11} + \ln\frac{2}{60} + \ln\frac{1}{60} = -0.606 - 3.401 - 4.094 = -8.102$. The difference is 1.858, so $P(\text{spam}) = 1/(1 + e^{-1.858}) = 0.865$. The demo prints the same two log-scores and the same probability. Each word contributed a likelihood ratio, 2.26 for "free" and 3.40 for "prize", and the prior contributed 0.83; their product, 6.4, is the odds in favour of spam.

## Laplace (additive) smoothing

Without smoothing, the estimate for a word never seen in a class is $0/N_c = 0$. Its logarithm is minus infinity, and one such word forces the class score to minus infinity regardless of every other word in the message. "meeting" never occurs in the demo's spam, so with $\alpha$ near zero the message "free free free free call meeting" gets $P(\text{spam}) = 0.000$: one unseen word vetoes four strong pieces of evidence. With a real vocabulary most words are absent from most classes in any finite training set, so this failure is the normal case.

**Laplace smoothing** adds $\alpha$ to every count before normalising, as in the formula above, which is equivalent to having seen every word $\alpha$ extra times in every class. With $\alpha = 1$ the estimate for "meeting" in spam becomes $1/53$ instead of 0, and the same message scores 0.903. The value of $\alpha$ is a hyper-parameter: larger values pull all word probabilities toward uniform, which helps with tiny training sets and blurs real differences with large ones. Values between 0.01 and 1 are typical, chosen by cross-validation.

## Why it works despite being "naive"

Words are not independent given the class; "claim" and "prize" occur together far more often than chance. The classifier still works because classification needs only the ranking of the class scores to be right. Dependent features cause the same evidence to be counted more than once, which pushes the scores further apart in the direction they already pointed. The winner usually stays the winner.

The probabilities are another matter. A feature that is duplicated has its likelihood ratio squared: counting "free" twice turns 2.26 into 5.1. With many correlated features the posterior is driven toward 0 or 1, so naive Bayes is systematically over-confident. Use its output for ranking and for the argmax, and calibrate it on held-out data before treating it as a probability. The other weakness is its ceiling. With enough data, a discriminative model such as logistic regression learns how features interact in predicting the label, and naive Bayes cannot.

## In production

Ng and Jordan (2001, "On Discriminative vs. Generative Classifiers") compared naive Bayes with logistic regression across training-set sizes and showed, in theory and on benchmark datasets, that naive Bayes approaches its own best error with far fewer examples, while logistic regression reaches a lower error once enough data is available. That result is the reason naive Bayes remains the standard first baseline for text. scikit-learn's implementations add what large corpora need: `MultinomialNB` accepts sparse count matrices and has `partial_fit`, which updates the counts batch by batch for data that does not fit in memory, and `ComplementNB` implements the correction of Rennie et al. (2003) for imbalanced classes. Start a text classification project with naive Bayes on word counts to get a number in seconds, then train logistic regression on the same features and keep whichever wins on validation data.

## Exercises

1. In the widget, add points to make the classes correlated (diagonal). How does Gaussian NB's boundary cope?
2. Run the demo; set α = 0 for multinomial NB and find the message that breaks it.
3. Compute by hand the posterior for "free prize" using the demo's word counts.
