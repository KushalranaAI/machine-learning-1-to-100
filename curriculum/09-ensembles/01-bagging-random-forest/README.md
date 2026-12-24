---
title: Bagging & Random Forests
order: 1
summary: Bootstrap aggregation, out-of-bag error, random feature subsets at each split, why decorrelated trees generalise, and feature importances.
level: intermediate
minutes: 45
why: A single deep tree overfits; hundreds of decorrelated deep trees averaged together are among the most accurate, robust and low-maintenance models available - a strong default for almost any tabular problem.
background: Breiman introduced bagging in 1996 and random forests in 2001, building on Ho's random subspace method (1995).
use_cases:
  - Credit scoring, churn, fraud - strong tabular baselines
  - Feature importance and selection
  - Bioinformatics with many features
  - Out-of-the-box models when tuning time is limited
where_used:
  - 02-titanic-survival
  - 01-house-prices
prerequisites:
  - 08-classification/06-decision-trees
  - 06-model-evaluation/04-bias-variance-tradeoff
code:
  - mlscratch/ensemble.py:BaggingClassifier
  - mlscratch/ensemble.py:RandomForestClassifier
  - mlscratch/ensemble.py:RandomForestRegressor
demo: demo.py
pros:
  - Accurate with little tuning; hard to overfit by adding trees
  - Free validation estimate (out-of-bag)
  - Parallelisable
cons:
  - Large models, slower prediction than one tree
  - Less interpretable than a single tree
  - Can't extrapolate beyond the training target range
workflow: |
  flowchart LR
    A[training data n rows] --> B[B bootstrap samples, n rows with replacement]
    B --> C[grow a deep tree on each; at every split try only √d random features]
    C --> D[average probabilities / vote]
    B --> E[out-of-bag rows ≈ 36.8% per tree → free validation score]
---

A fully grown decision tree has low bias and high variance: it can fit almost any pattern, and it fits a different one every time the training rows change slightly. In the demo a single deep tree scores 1.000 on its training data and 0.811 on test data. Averaging many such trees keeps the low bias and removes much of the variance, provided the trees do not all make the same mistakes. Bagging produces the many trees; the random forest adds one rule to make them disagree more.

## Bagging

**Bagging**, short for bootstrap aggregating (Breiman, 1996), manufactures many training sets from one. A **bootstrap sample** is $n$ rows drawn from the $n$ training rows with replacement, so some rows appear several times and others not at all. Each sample is a plausible alternative version of the dataset, and a model trained on it is a plausible alternative version of the model.

The procedure is short. Draw $B$ bootstrap samples of $n$ rows each. Train one model on each sample, normally a deep, unpruned tree. Predict by averaging the $B$ outputs for regression, or by voting or averaging class probabilities for classification. No fit depends on the result of another, so the trees can be trained in parallel.

Why averaging helps, and how much, follows from one formula. Suppose each of the $B$ trees' predictions at a point has variance $\sigma^2$, and any two trees' predictions have correlation $\rho$. The variance of their average is

$$
\mathrm{Var}\Big(\frac1B\sum_{b=1}^B T_b(x)\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2
$$

The second term shrinks as you add trees. The first does not: it is a floor set by how alike the trees are. Independent trees ($\rho = 0$) would give a variance of $\sigma^2/B$, falling without limit. Trees trained on overlapping samples of the same data are far from independent, so the floor is what matters. Averaging leaves the bias unchanged, which is why the base model must have low bias to begin with: bagging shallow stumps produces an average of stumps, still too simple.

## Out-of-bag (OOB) error

Bootstrap sampling leaves rows out, and those rows are a free validation set. The probability that a particular row is not chosen in one draw is $1 - 1/n$, so the probability that it is absent from a whole sample of $n$ draws is

$$
\left(1 - \frac1n\right)^n \xrightarrow{n\to\infty} e^{-1} \approx 0.368
$$

The limit is reached quickly: 0.349 for $n = 10$ and 0.366 for $n = 100$. Each tree therefore never sees about 37% of the rows, and the demo measures 36.7% on its data.

To compute the **out-of-bag** score, predict each training row using only the trees whose bootstrap sample did not contain it, about a third of the forest, and score those predictions against the labels. No tree is evaluated on a row it trained on, so the estimate is honest, and it costs no extra fitting and no held-out data. In the demo, the 200-tree forest has an OOB score of 0.873 and a test accuracy of 0.872. The estimate is slightly pessimistic for small forests, because each row is judged by a third of the trees. It is not a replacement for a proper split when the rows are grouped or ordered in time: a tree that saw Tuesday's rows is not independent of Monday's.

## Random forests: decorrelate the trees

Bagged trees are correlated for a specific reason. If one feature is much stronger than the rest, nearly every tree splits on it at the root, the trees share their top structure, and $\rho$ is high. The **random forest** (Breiman, 2001) attacks $\rho$ directly: at each split, the tree may choose only among a random subset of the features, redrawn at every node. The subset size is `max_features`, commonly $\sqrt d$ for classification. A strong feature is now unavailable at most nodes, other features get to act, and the trees differ.

The restriction has a price. A tree forced to split on a weaker feature is a worse tree, so $\sigma^2$ and the bias of each tree rise while $\rho$ falls. `max_features` sets the balance: 1.0 (all features) is plain bagging, and smaller values give more decorrelation and weaker individual trees.

## Worked example

Put numbers into the variance formula with $\sigma^2 = 1$. The demo measures an average correlation between trees' predictions of 0.551 for bagging and 0.389 for the random forest. With 100 trees, bagging gives $0.551 + 0.449/100 = 0.555$ and the forest gives $0.389 + 0.611/100 = 0.395$. If the trees were independent the answer would be 0.010. Now vary the number of trees at $\rho = 0.389$: 10 trees give 0.450, 200 give 0.392, and infinitely many give 0.389. Most of the gain is collected in the first few dozen trees.

The demo's accuracies on 1,200 rows with 20 features follow that shape. Bagging's test accuracy is 0.800 with 1 tree, 0.864 with 10 and 0.872 with 200. The forest's is 0.750 with 1 tree, 0.861 with 10 and 0.872 with 200. The forest's single tree is 5 points worse than bagging's, the price of restricted splits, and the ensemble recovers the difference through lower correlation. On this dataset the two finish level. The forest's advantage grows when a few features dominate and many are redundant.

## Hyper-parameters and importance

Random forests need little tuning, which is much of their appeal. Adding trees never increases variance, so `n_estimators` is limited only by time and memory; raise it until the OOB score stops improving. `max_features` is the one parameter worth a search. Depth limits and `min_samples_leaf` matter mainly with noisy labels, where fully grown trees memorise individual errors and a leaf size of 3 to 5 smooths them out.

A forest reports feature importance as the mean impurity decrease per feature across all trees. It is fast and inherits the single tree's bias toward features with many distinct values. Permutation importance on out-of-bag or validation rows is the fairer measure. Both spread credit across correlated features, so each member of a correlated group looks less important than the group is.

| Parameter | Effect | Typical |
|-----------|--------|---------|
| `n_estimators` | more trees → lower variance, never overfits, slower | 200-1000 |
| `max_features` | lower → more decorrelation, more bias | √d (clf), 0.33-1.0 (reg) |
| `max_depth`, `min_samples_leaf` | limit individual tree complexity | often unlimited / 1-5 |

## What it costs and where it breaks

A forest is $B$ deep trees. Training cost and model size scale with $B$, and an unpruned tree has on the order of $n$ leaves, so a 500-tree forest on a million rows is a large object to hold in memory and a slow one to query. The interpretability of a single tree is gone: nobody reads 500 trees.

Three limits are structural. A forest averages training targets, so a regression forest can never predict outside the range of targets it saw, and it fails on trends that continue beyond the data. It does not reduce bias, so if the pattern needs something trees represent poorly, such as a smooth linear trend across many features, more trees do not help. And on problems where boosting is tuned well, a forest usually finishes a little behind it. The usual first mistakes are tuning `n_estimators` as if it could overfit, reading impurity importance as ground truth, and trusting the OOB score on time-ordered data.

## In production

scikit-learn's forests differ from the textbook description in two documented ways. `RandomForestClassifier` combines trees by averaging their predicted probabilities instead of taking a majority vote, which the documentation notes explicitly and which gives smoother probability estimates. And the defaults are not symmetric: the classifier uses `max_features="sqrt"`, while `RandomForestRegressor` uses `max_features=1.0`, every feature at every split, so a default regression forest is bagged trees with no feature subsampling. `oob_score` is off by default and `n_estimators` defaults to 100. For regression, set `max_features` yourself (around a third of the features is the classical recommendation) and compare. Turn on `oob_score=True` to get a validation estimate during development at no cost, and set `n_jobs=-1`, since independent trees parallelise across every core.

## Exercises

1. Run the demo: plot test accuracy vs number of trees for bagging and for a random forest.
2. Verify the 36.8% out-of-bag fraction empirically.
3. Set `max_features=1.0` (pure bagging) vs `"sqrt"`; compare tree correlation and accuracy.
