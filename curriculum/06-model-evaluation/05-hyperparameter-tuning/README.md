---
title: Hyper-parameter Tuning
order: 5
summary: Parameters vs hyper-parameters, grid search, random search, successive halving and Bayesian optimisation ideas, nested cross-validation and pipelines.
level: intermediate
minutes: 40
why: Defaults are rarely optimal. Systematic, cross-validated tuning of k, depth, learning rate or regularisation strength often gives large gains - if done without leaking the test set.
background: Grid search is the classic approach; Bergstra & Bengio (2012) showed random search is far more efficient when only a few hyper-parameters matter. Bayesian optimisation (e.g. Optuna, Hyperopt) and Hyperband (2017) are modern refinements.
use_cases:
  - Choosing k for kNN, C and γ for SVMs, depth and learning rate for boosting
  - Picking regularisation strength
  - Comparing preprocessing choices inside a pipeline
where_used:
  - 02-titanic-survival
  - 04-spam-detector
code:
  - mlscratch/model_selection.py:GridSearchCV
  - mlscratch/model_selection.py:RandomizedSearchCV
  - mlscratch/preprocessing.py:Pipeline
demo: demo.py
workflow: |
  flowchart LR
    A[Define search space] --> B{Strategy}
    B --> C[Grid: every combination]
    B --> D[Random: n samples]
    B --> E[Bayesian / halving: adaptive]
    C & D & E --> F[Each candidate: k-fold CV score]
    F --> G[Best params → refit on all training data]
    G --> H[Test set once]
---

Every model has settings that `fit` does not learn, and the defaults were chosen for no dataset in particular. A k-nearest-neighbour classifier on the demo's data scores 0.940 with $k = 41$ and 0.977 with $k = 9$. Finding the good value is a search problem with an expensive objective, since each evaluation is a full cross-validation, and a statistical trap: the more settings you try, the more the best score you saw overstates what you will get.

## Parameters vs hyper-parameters

**Parameters** are the numbers `fit` computes from data: the weights of a linear model, the split thresholds of a tree, the centroids of k-means. **Hyper-parameters** are fixed before `fit` runs and control how learning happens: the number of neighbours $k$, the maximum tree depth, the regularisation strength $\lambda$, the learning rate. The training loss cannot choose them. A tree's training error always falls as depth grows, and a ridge model's training error is always lowest at $\lambda = 0$, so minimising training loss over a hyper-parameter always selects the most flexible model.

Hyper-parameters are therefore chosen by an outer loop: propose a setting, fit the model with it, measure the score on data the fit did not see, repeat, and keep the best. The score is normally a k-fold cross-validation mean. The cost is the number of settings tried times the number of folds times the cost of one fit, and every strategy below is a way to spend that budget.

## Search strategies

**Grid search** lists a few values per hyper-parameter and tries every combination. Its cost multiplies: 5 values for each of 4 hyper-parameters is $5^4 = 625$ settings, or 3,125 fits with 5 folds. **Random search** draws each setting independently from a distribution per hyper-parameter and stops when the budget runs out. It wins when only some hyper-parameters matter, which is the usual case. With 9 trials and 2 hyper-parameters of which one matters, a $3 \times 3$ grid tests 3 distinct values of the important one, three times each; random search tests 9. The budget is also decoupled from the dimension. If the good region covers 5% of the search space, the chance that at least one of 60 random trials lands in it is $1 - 0.95^{60} = 0.954$, whatever the number of hyper-parameters.

Draw scale-like hyper-parameters ($\lambda$, learning rate, the SVM's $C$ and $\gamma$) **log-uniformly**, meaning uniformly in the exponent. Their effect depends on the ratio between values: moving from 0.001 to 0.01 changes the model as much as moving from 10 to 100. A uniform draw from $[0.001, 100]$ puts 90% of trials above 10 and 1% below 1.

**Successive halving** spends less on bad settings. Start many settings on a small budget (few epochs, few trees, a subsample of rows), keep the best fraction, multiply the budget and repeat. With 81 settings, a keep rate of one third and a budget that triples each round, the rounds cost $81 \times 1$, $27 \times 3$, $9 \times 9$, $3 \times 27$ and $1 \times 81$: 405 units, against $81 \times 81 = 6{,}561$ to train all of them fully. It fails when early performance does not predict final performance, for example a low learning rate that starts slowly and ends best. **Bayesian optimisation** fits a cheap model of score as a function of hyper-parameters to the trials so far and picks the next trial where that model predicts a likely improvement. It needs the fewest fits and is harder to parallelise, because each trial depends on the previous ones.

| Strategy | Idea | Cost | Good when |
|----------|------|------|-----------|
| Grid search | all combinations of listed values | $\prod_i |values_i|$ fits × k folds | 1-2 hyper-parameters |
| **Random search** | sample combinations from distributions | budget you choose | several hyper-parameters, few matter |
| Successive halving / Hyperband | many configs on small budgets, keep the best half, repeat | much cheaper | expensive models |
| Bayesian optimisation | model score = f(params), sample where improvement is likely | fewest fits | expensive fits, continuous spaces |

## Worked example

The demo tunes an RBF support vector machine on 300 points of the two-moons dataset. The grid is $C \in \{0.1, 1, 10\}$ and $\gamma \in \{0.1, 1, 10\}$: 9 settings, 5 folds, 45 fits, plus one refit of the winner on all the data. It selects $C = 10$, $\gamma = 1$ with a cross-validated accuracy of 0.973. Random search with the same budget of 9 settings draws $C$ from $10^{U(-2, 2)}$ and $\gamma$ from $10^{U(-2, 1.5)}$ and selects $C = 28.4$, $\gamma = 0.785$, also at 0.973. Neither value is on the grid. With equal budgets the two tie here because the grid happened to contain a good point; the grid could not have found $\gamma = 0.785$ if that had been the only good value.

The second experiment tunes $k$ for a scaled k-nearest-neighbour pipeline. The cross-validated accuracies for $k = 1, 3, 5, 9, 15, 25, 41$ are 0.953, 0.960, 0.963, 0.977, 0.973, 0.967 and 0.940. Small $k$ overfits, large $k$ underfits, and the search picks $k = 9$.

## Nested cross-validation

The score that won the search is not an estimate of future performance. Each cross-validation mean is the true score plus noise, and choosing the maximum selects for positive noise. Suppose 20 settings all have a true accuracy of 0.90 and each estimate has a standard error of 0.02. The expected maximum of 20 standard normal draws is about 1.87, so the best observed score is around $0.90 + 1.87 \times 0.02 = 0.937$, which is 3.7 points of pure selection effect. The bias grows with the number of settings tried and with the noise of each estimate.

**Nested cross-validation** measures the whole procedure, search included. An outer loop splits the data into folds. For each outer fold, the complete search runs on the outer training part using its own inner cross-validation, and the selected model is scored once on the outer validation part, which the search never saw. The mean of the outer scores estimates how well "tune, then fit" performs. In the demo the best inner score is 0.977 and the nested estimate is $0.970 \pm 0.027$. The cost is the outer folds times the cost of one search: 5 outer folds, 7 values of $k$ and 5 inner folds is 175 fits. A held-out test set, used once after the search, answers the same question for one fit.

## Tune pipelines, not models

Preprocessing choices are hyper-parameters too: whether to scale, how many features to select, which imputation strategy to use. If the scaler is fitted once on all rows and only the model is tuned, every fold's validation rows have already influenced the preprocessing, and the search optimises a leaked score. Put the steps in a `Pipeline` and hand the pipeline to the search. The search then clones and refits the whole pipeline inside every fold.

Step parameters are addressed as `step__parameter`. With `Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])`, the grid key is `"knn__n_neighbors"`. `GridSearchCV` in this repository calls `set_params` with those keys on a clone, cross-validates it, stores the mean and standard deviation of each setting in `results_`, and refits the best setting on all the data as `best_estimator_`.

## What engineers get wrong

The first mistake is a search range that ends at the best value. If the winner is the largest $C$ on the grid, the optimum is probably outside the grid; widen the range and search again. The second is treating differences smaller than the fold standard deviation as real: 0.977 against 0.973 with a spread of 0.027 is a tie, and the simpler or cheaper setting should win it.

The other two mistakes concern what gets reported. `best_score_` is the maximum of many noisy estimates, so quoting it as the model's expected accuracy repeats the selection bias described above; quote the nested estimate or the test score. And a test set consulted after each round of tuning has become a validation set: the search has adapted to it, one "final check" at a time, and no untouched data remains to measure the result.

## In production

Bergstra and Bengio (2012, "Random Search for Hyper-Parameter Optimization", JMLR) compared grid and random search on neural networks across several datasets and found that random search matched or beat grid search using a small fraction of the trials, because for each dataset only a few of the hyper-parameters affected the result and a grid wastes its budget repeating values of the ones that do not. Libraries followed. scikit-learn provides `RandomizedSearchCV`, which accepts `scipy.stats.loguniform` distributions, and the successive-halving searches `HalvingGridSearchCV` and `HalvingRandomSearchCV` behind an experimental import. Optuna uses a tree-structured Parzen estimator, a form of Bayesian optimisation, as its default sampler. Start with random search over log-uniform ranges and a fixed budget, look at which hyper-parameters the score responds to, and narrow the ranges before spending on anything adaptive.

## Exercises

1. Run the demo; compare the number of fits and the best scores of grid vs random search.
2. Implement successive halving on top of `cross_val_score`.
3. Show the optimism of the best inner-CV score compared with the nested-CV estimate.
