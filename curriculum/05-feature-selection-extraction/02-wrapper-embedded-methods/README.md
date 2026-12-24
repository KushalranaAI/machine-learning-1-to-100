---
title: Wrapper & Embedded Methods
order: 2
summary: Select features with a model in the loop - forward selection, recursive feature elimination, L1 (Lasso) sparsity, tree importances and permutation importance.
level: intermediate
minutes: 40
why: Filters judge features one at a time; wrappers and embedded methods judge them by how much they help an actual model, so they capture interactions and redundancy - at a higher computational cost.
background: Stepwise regression dates to the 1960s; RFE was introduced with SVMs for gene selection (Guyon et al., 2002); Lasso (Tibshirani, 1996) made selection part of training; permutation importance comes from Breiman's random forests (2001).
use_cases:
  - Finding a small, interpretable set of predictors
  - Reducing cost when features are expensive to collect
  - Explaining which inputs drive a model
where_used:
  - 01-house-prices
  - 02-titanic-survival
code:
  - mlscratch/feature_selection.py:SequentialFeatureSelector
  - mlscratch/feature_selection.py:RFE
  - mlscratch/feature_selection.py:permutation_importance
  - mlscratch/linear_model.py:ElasticNet
demo: demo.py
pros:
  - Account for interactions and redundancy
  - Optimise what you actually care about (validation score)
cons:
  - Expensive - many model fits
  - Can overfit the selection to the validation data (use nested CV)
workflow: |
  flowchart LR
    A[Features] --> W{Method}
    W -->|wrapper| B[Forward selection / RFE: fit model repeatedly]
    W -->|embedded| C[Lasso: weights driven to 0 / tree importances]
    W -->|model-agnostic| D[Permutation importance on validation data]
    B & C & D --> E[Subset → validate with CV]
---

A filter scores each feature alone, so it misses features that only work together and keeps features that repeat each other. The remedy is to put a model in the loop and ask the question that matters: does the model predict better with this feature than without it? **Wrapper methods** answer it by training the model many times on different subsets. **Embedded methods** get the answer as a by-product of training once. Both cost more than a filter, and both can report a confident, wrong answer when features are correlated.

## Wrapper methods

A wrapper treats the model as a black box and searches over subsets of features, scoring each subset by cross-validation. Trying every subset is impossible beyond a handful of features, since $d$ features have $2^d$ subsets and $d = 30$ already gives about a billion, so wrappers search greedily. **Forward selection** starts with no features. At each step it tries adding each remaining feature, keeps the one that raises the cross-validated score most, and stops at $k$ features or when nothing helps. In the demo, with 10 features of which 4 matter, it picks `x0`, `x1`, `x2`, `x3` in order of true effect size, and the cross-validated $R^2$ climbs 0.580, 0.816, 0.892, 0.914.

**Recursive feature elimination** (RFE) runs the other way. It fits the model on all features, drops the least important one (the smallest $|w_j|$ for a linear model, the smallest importance for a tree), refits on the rest, and repeats until $k$ remain. The costs differ by an order of magnitude. Forward selection to $k = 4$ of $d = 10$ evaluates $10 + 9 + 8 + 7 = 34$ candidate subsets, and with 5-fold cross-validation that is 170 model fits. RFE needs $d - k = 6$ fits, one per dropped feature, because it reuses the model's own weights as the ranking instead of cross-validating each candidate. RFE's ranking is only as good as those weights: on unscaled features $|w_j|$ reflects units, not importance, so standardise first, as the demo does.

## Embedded methods

An embedded method builds selection into the training objective. The **Lasso** adds an L1 penalty to least squares:

$$
\min_w \frac{1}{2n}\|y - Xw\|^2 + \alpha\|w\|_1
$$

where $\|w\|_1 = \sum_j |w_j|$ and $\alpha \ge 0$ sets the strength. Unlike the squared penalty of Ridge, which shrinks every weight a little and none to zero, the absolute value has a corner at 0, and the optimum often sits exactly in that corner. Coordinate descent shows the mechanism. It updates one weight at a time with $w_j = S(\rho_j, \alpha)/z_j$, where $\rho_j = \frac{1}{n}x_j^\top r_j$ is the correlation of feature $j$ with the residual $r_j$ of a model that leaves feature $j$ out, $z_j = \frac{1}{n}\|x_j\|^2$ (equal to 1 for standardised features), and $S$ is the **soft-threshold** function $S(\rho, \alpha) = \text{sign}(\rho)\max(|\rho| - \alpha, 0)$. A feature whose correlation with the residual is below $\alpha$ gets a weight of exactly zero. The rest have $\alpha$ subtracted from their magnitude.

Tree ensembles offer a second embedded score. **Impurity importance** adds up, over every split in every tree, the reduction in impurity that the split achieved, and credits it to the feature that was split on (Part 9). It comes free with training. It is also computed on the training data, so a feature the trees used to memorise noise earns credit, and features with many distinct values offer more candidate split points and are favoured for that reason alone.

## Worked example: the soft threshold by hand

Suppose five standardised, uncorrelated features have least-squares weights $(8, -5, 3, 1.5, 0.1)$. With no correlation between features, each $\rho_j$ equals that feature's least-squares weight, so the Lasso solution is the soft threshold applied to each weight separately. At $\alpha = 1$ the weights become $(7, -4, 2, 0.5, 0)$: the smallest is removed and each survivor loses 1. At $\alpha = 3$ they are $(5, -2, 0, 0, 0)$, at $\alpha = 6$ they are $(2, 0, 0, 0, 0)$, and at any $\alpha \ge 8$ every weight is zero. Raising $\alpha$ removes features in order of effect size, and the sequence of solutions is called the **Lasso path**.

The demo's data has true weights $(8, -5, 3, 1.5)$ on four features and zero on six more, and its path follows the arithmetic. At $\alpha = 0.1$ seven features survive, including three noise features whose weights of about $0.1$ arose by chance. At $\alpha = 1$ the four true features remain, with weights 7.02, $-4.18$, 1.80 and 0.50. At $\alpha = 3$ two remain (4.97 and $-2.09$) and at $\alpha = 6$ one (2.02). The small departures from the hand calculation come from sample correlations of a few percent between the features. The example also shows the price of the penalty: the largest true weight is 8 and the Lasso reports 7.02. Every surviving weight is biased toward zero by about $\alpha$, so use the Lasso to choose features and refit without the penalty if you need the coefficients themselves.

## Permutation importance

**Permutation importance** measures reliance directly and works for any fitted model. Take a held-out validation set, record the model's score, shuffle the values of one column so that it keeps its distribution and loses its relationship to the target, and score again. The drop is the feature's importance. Repeat the shuffle several times and average, because one shuffle is noisy. A feature the model depends on produces a large drop, and a feature it ignores produces a drop of zero within noise.

The demo compares the two importance scores on a random forest. Impurity importance gives the six pure-noise features between 0.017 and 0.032 each, 0.137 in total, and gives `x3`, a real feature with true weight 1.5, a score of 0.035, barely distinguishable from noise. Permutation importance on validation data gives the noise features between $-0.003$ and $0.003$ and `x3` 0.021. Shuffling `x0` lowers $R^2$ by 1.005, which takes the score below zero: the forest with a scrambled `x0` predicts worse than the mean of the target.

## What it costs and where it breaks

Compute is the first cost. Forward selection needs on the order of $d \cdot k$ subset evaluations times the number of folds, which at $d = 1{,}000$ and $k = 20$ is about 20,000 evaluations, or 100,000 fits with 5 folds. RFE is cheaper and still needs $d - k$ fits unless it drops several features per step. Permutation importance needs no refitting, only $d$ times the number of repeats prediction passes. The Lasso computes a full path in roughly the time of a few fits.

Correlated features break all of them, in different ways. The Lasso keeps one feature from a correlated group and zeroes the others, and which one it keeps can change with a small change in the data, so the selected set is unstable even when predictions are stable. Permutation importance splits or hides credit: if two features carry the same information, shuffling one leaves the model free to use the other, and both look unimportant. Greedy search has its own limit, since forward selection never removes a feature it added, and so cannot recover when the best pair does not contain the best single feature.

## What engineers get wrong first

The first mistake is the one from the filter lesson, and wrappers make it worse: selecting features on the full dataset and then cross-validating a model on the chosen subset. A wrapper searches many subsets against the same data, so it finds subsets that fit that data's noise, and the reported score is optimistic. Do the selection inside each training fold by placing the selector in the `Pipeline`, or keep a final test set that no selection step ever touches.

The second is reading importance as causation or as a property of the feature. Importance describes one fitted model: a feature with zero permutation importance may be highly predictive and merely duplicated by another column. The third is computing permutation importance on training data, where an overfitted model appears to rely on features it only memorised. The fourth is running RFE or comparing Lasso weights on unscaled features.

## In production

scikit-learn ships both importance scores, and its documentation shows them disagreeing. The example "Permutation Importance vs Random Forest Feature Importance (MDI)" adds a column of random numbers to the Titanic data and trains a random forest that fits the training set almost perfectly. The impurity-based `feature_importances_` ranks the random numeric column among the most important features, because it has many distinct values to split on and the scores come from training data. `sklearn.inspection.permutation_importance` on the held-out set ranks the same column near zero. Strobl et al. (2007) documented this bias of impurity importance toward features with many possible splits. Use `feature_importances_` as a quick first look only. Base decisions on permutation importance computed on held-out data, add a random column as a reference line, and check correlated groups together before dropping any member.

## Exercises

1. Run the demo and plot the Lasso path. At which $\alpha$ does each feature enter, and how does that compare with the size of its true weight?
2. Compare RFE with a linear model and with a decision tree as the inner model. Do they eliminate the noise features in the same order?
3. Duplicate a feature and recompute permutation importance. Predict what happens to the two copies before you run it, then explain the result.
