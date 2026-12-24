---
title: Gradient Boosting
order: 3
summary: Boosting as gradient descent in function space - fit trees to pseudo-residuals, shrinkage, subsampling, losses for regression and classification, and Newton leaf values.
level: advanced
minutes: 60
why: Gradient-boosted trees are the single most effective algorithm family for tabular data (XGBoost, LightGBM, CatBoost). Understanding the core algorithm - which is surprisingly short - demystifies all of them.
background: Friedman's "Greedy Function Approximation - A Gradient Boosting Machine" (1999/2001) unified boosting under gradient descent; stochastic gradient boosting (2002) added subsampling.
use_cases:
  - Tabular regression and classification (credit, insurance, sales)
  - Ranking (search engines use boosted trees)
  - Kaggle-style competitions on structured data
where_used:
  - 01-house-prices
  - 02-titanic-survival
prerequisites:
  - 09-ensembles/02-adaboost
  - 00-math-foundations/04-optimization-gradient-descent
code:
  - mlscratch/ensemble.py:GradientBoostingRegressor
  - mlscratch/ensemble.py:GradientBoostingClassifier
demo: demo.py
widgets:
  - boosting
pros:
  - State-of-the-art accuracy on tabular data
  - Any differentiable loss; handles mixed feature types
cons:
  - Sequential training; several interacting hyper-parameters
  - Overfits if trees are too deep or too many rounds without shrinkage
workflow: |
  flowchart LR
    A[F₀ = best constant] --> B[pseudo-residuals rᵢ = −∂L/∂F xᵢ]
    B --> C[fit small regression tree hₘ to r]
    C --> D[optimal leaf values: line search / Newton step]
    D --> E[Fₘ = Fₘ₋₁ + η·hₘ]
    E --> B
    E --> F[stop by validation loss]
---

AdaBoost is tied to one loss function, the exponential loss, which is what makes it fragile on noisy labels and unusable for regression. Gradient boosting keeps the idea of adding small trees one at a time and frees it from the loss: any differentiable loss will do. Each new tree is fitted to the direction in which the current predictions should move to reduce that loss. The resulting models, in their modern implementations, are the default choice for tabular data.

## Boosting = gradient descent over functions

The goal is a function $F(x)$ that minimises the total loss $\sum_i L(y_i, F(x_i))$ over the training rows. Forget for a moment that $F$ is a function and treat its $n$ predictions on the training rows as $n$ free numbers. Ordinary gradient descent on those numbers would update them all at once:

$$
F \leftarrow F - \eta\,\nabla_F L, \qquad (\nabla_F L)_i = \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}
$$

Each prediction moves against the derivative of its own row's loss, by a step size $\eta$. This would drive the training loss down, and it would be useless, because it only assigns numbers to rows the model has already seen and says nothing about a new $x$.

Gradient boosting (Friedman, 2001) repairs this with one substitution. The negative gradient, one number per training row, is called the **pseudo-residual** $r_i$. Fit a regression tree $h_m$ to predict $r_i$ from $x_i$. The tree is a function, defined everywhere, that approximates the descent direction, so stepping along it improves the training predictions and also changes the prediction for unseen inputs in a consistent way. The model is the sum of all the trees.

## The algorithm

The procedure has an initial constant and then a loop. The constant is the single value that minimises the loss with no features: the mean of the targets for squared loss, and the log-odds of the positive rate for log-loss. Each round then computes pseudo-residuals at the current predictions, fits a small tree to them, and adds the tree's output scaled by the learning rate.

One refinement matters for losses other than squared error. The tree's structure, meaning which rows fall in which leaf, comes from fitting the pseudo-residuals, but the value each leaf adds is recomputed to minimise the actual loss for the rows in that leaf. For squared loss this is the mean of the residuals, which is what the tree already predicts. For absolute loss it is their median.

1. $F_0(x) = \arg\min_c \sum_i L(y_i, c)$.
2. For $m = 1, \dots, M$: compute $r_i = -\left[\frac{\partial L(y_i, F)}{\partial F}\right]_{F = F_{m-1}(x_i)}$; fit a regression tree $h_m$ to $\{(x_i, r_i)\}$; for each leaf $R_j$ choose $\gamma_j = \arg\min_\gamma\sum_{x_i\in R_j} L(y_i, F_{m-1}(x_i) + \gamma)$; update $F_m(x) = F_{m-1}(x) + \eta\,\gamma_{j(x)}$.

## Worked example

Four rows with $x = 1, 2, 3, 4$ and $y = 1, 2, 6, 7$, squared loss $\tfrac12(y - F)^2$, depth-1 trees and $\eta = 0.5$. For this loss the pseudo-residual is $y - F$, the ordinary residual. Start with $F_0 = 4$, the mean. The mean squared error is $(9 + 4 + 4 + 9)/4 = 6.5$.

Round 1. The residuals are $-3, -2, 2, 3$. The best stump splits between $x = 2$ and $x = 3$ and predicts the leaf means, $-2.5$ and $2.5$. Adding half of that gives $F_1 = (2.75, 2.75, 5.25, 5.25)$ and an error of $1.81$.

Round 2. The residuals are now $-1.75, -0.75, 0.75, 1.75$. The same split is still best, with leaf means $-1.25$ and $1.25$. Then $F_2 = (2.125, 2.125, 5.875, 5.875)$ and the error is $0.64$. Each round removes half of the remaining gap between the two groups, because $\eta = 0.5$. With $\eta = 1$ the first round would have jumped straight to the leaf means $(1.5, 1.5, 6.5, 6.5)$. A stump cannot separate $x = 1$ from $x = 2$ while the larger gap dominates; once that gap is closed, later rounds split elsewhere.

## Losses and their pseudo-residuals

Changing the loss changes two things in the algorithm, the pseudo-residual and the leaf value, and nothing else. That is the method's main practical advantage: robustness to outliers, probabilistic classification and quantile prediction all come from the same code with a different $L$.

With absolute loss the pseudo-residual is the sign of the error, $+1$ or $-1$, so a target that is wrong by 1,000 pulls no harder than one that is wrong by 1. The demo corrupts 5% of the targets and compares: the model trained with squared loss has a validation MAE of 2.347, and the one trained with absolute loss 1.367. With log-loss the model's output $F$ is a log-odds, the probability is $p = \sigma(F)$, and the pseudo-residual is $y - p$. The best leaf value has no closed form, so one Newton step is used: the sum of the gradients over the leaf divided by the sum of the second derivatives. For a leaf holding labels $1, 1, 0$ at $p = 0.5$, that is $(0.5 + 0.5 - 0.5)/(3 \times 0.25) = 0.667$. `GradientBoostingClassifier` in this repository does this and matches scikit-learn's probabilities to $10^{-10}$ over the first rounds.

| Loss | $L(y, F)$ | pseudo-residual $r$ | leaf value |
|------|-----------|---------------------|------------|
| squared | $\tfrac12(y - F)^2$ | $y - F$ (the ordinary residual) | mean of $r$ |
| absolute | $\lvert y - F\rvert$ | $\text{sign}(y - F)$ | median of $y - F$ |
| log-loss (binary) | $-[y\log p + (1-y)\log(1-p)]$, $p = \sigma(F)$ | $y - p$ | Newton step $\frac{\sum r_i}{\sum p_i(1-p_i)}$ |
| multinomial (K classes) | cross-entropy with softmax | $y_k - p_k$ | $\frac{K-1}{K}\frac{\sum r_i}{\sum\lvert r_i\rvert(1-\lvert r_i\rvert)}$ |

## Regularisation knobs

Boosting drives training loss toward zero if allowed to run, so every setting is a way of slowing it down. The learning rate and the number of trees act together. A smaller $\eta$ takes smaller steps, needs more trees, and usually generalises better, because no single tree fitted to one round's noise has much effect. The demo trains 1,200 rounds at four rates. At $\eta = 1.0$ the validation MSE is best at round 9 (3.770) and has risen to 4.393 by the end. At $\eta = 0.3$ the best is 1.945 at round 184; at $\eta = 0.1$, 1.951 at round 1,007; at $\eta = 0.05$, 1.940 at round 1,199. Lowering the rate from 0.3 to 0.05 multiplied the cost by more than 6 and improved the error by 0.3%.

The practical rule is to fix a moderate rate, around 0.05 to 0.1, and choose the number of trees by **early stopping**: evaluate on a validation set after each round and stop when the loss has not improved for some number of rounds. Tree depth sets how many features can interact in one tree; a depth-1 tree gives a purely additive model. Subsampling rows for each tree (Friedman, 2002) adds randomness that can lower variance and speeds up each round, though in the demo's classifier it costs about a point of accuracy.

| Knob | Effect |
|------|--------|
| learning rate η (shrinkage) | smaller steps → need more trees, generalise better (η ≈ 0.01-0.1) |
| `n_estimators` | number of rounds - choose by validation / early stopping |
| `max_depth` (3-8) | interaction order each tree can capture |
| `subsample` < 1 | stochastic gradient boosting: each tree sees a random fraction of rows (less variance, faster) |
| `min_samples_leaf` | smoother leaves |

## Bagging vs boosting

The two ensemble families fix opposite problems with opposite ingredients. A random forest averages deep trees trained independently, and the averaging removes variance. Boosting adds shallow trees trained in sequence, each correcting what the sum so far gets wrong, and the sequence removes bias. In the demo the tuned boosted model reaches a validation MSE of 1.94 where a 200-tree forest reaches 4.05.

The accuracy comes with obligations a forest does not impose. More trees can overfit, so the count must be chosen on validation data. The rounds are sequential and cannot be parallelised across trees. Several settings interact, and a careless combination, such as a high learning rate with many deep trees, is worse than a default forest. The common first mistakes are tuning the tree count with the learning rate held at an arbitrary value, running early stopping against the test set, and forgetting that, like all tree models, boosting cannot extrapolate beyond the target range it trained on.

## In production

scikit-learn ships two implementations, and its documentation tells you which to use. `GradientBoostingClassifier` follows the algorithm above with exact split search, sorting every feature at every node. `HistGradientBoostingClassifier`, modelled on LightGBM, first buckets each feature into at most 255 bins and searches over bins; the documentation describes it as orders of magnitude faster once the data exceeds tens of thousands of rows. It also handles missing values natively and switches on early stopping by default above 10,000 rows. The exact version remains the better teaching reference and is fine for small data. For real workloads use the histogram estimator, or XGBoost or LightGBM, set a learning rate near 0.1, give it more trees than it needs, and let early stopping on a validation fold choose the count.

## Exercises

1. In the widget, step through the stages with η = 1 and η = 0.1 and compare how the residuals shrink.
2. Run the demo: find the number of rounds where validation loss is lowest (early stopping) for each learning rate.
3. Switch the regression loss to `absolute` and add outliers - which loss is more robust?
