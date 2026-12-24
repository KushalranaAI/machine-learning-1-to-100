---
title: Ridge, Lasso & Elastic Net
order: 3
summary: Penalised least squares - Ridge's closed form and shrinkage, Lasso's soft-thresholding coordinate descent and sparsity, Elastic Net, and the Bayesian interpretation.
level: intermediate
minutes: 55
why: With many or correlated features, plain least squares overfits and its coefficients become unstable. Penalties trade a little bias for a large reduction in variance; Lasso additionally selects features by setting weights exactly to zero.
background: Ridge regression (Hoerl & Kennard, 1970; Tikhonov regularisation in maths, 1943). Lasso (Tibshirani, 1996). Elastic Net (Zou & Hastie, 2005) combines both. Coordinate descent made them fast for huge problems (Friedman et al., 2010 - glmnet).
use_cases:
  - Many features relative to samples (genomics, text)
  - Correlated predictors (economic indicators)
  - Automatic feature selection with Lasso
  - Default regularised baseline for regression
where_used:
  - 01-house-prices
prerequisites:
  - 07-regression/01-linear-regression
  - 06-model-evaluation/04-bias-variance-tradeoff
code:
  - mlscratch/linear_model.py:Ridge
  - mlscratch/linear_model.py:_soft_threshold
  - mlscratch/linear_model.py:ElasticNet
  - cpp/include/mlcpp/linear_regression.hpp
demo: demo.py
pros:
  - Ridge - always solvable, stable with collinearity, closed form
  - Lasso - sparse, interpretable models
cons:
  - Must standardise features (the penalty depends on scale)
  - Lasso picks one feature arbitrarily from a correlated group (Elastic Net fixes this)
workflow: |
  flowchart LR
    A[standardise X] --> B{penalty}
    B -->|L2: Ridge| C[w = XᵀX + αI ⁻¹ Xᵀy]
    B -->|L1: Lasso| D[coordinate descent + soft-threshold]
    B -->|L1+L2: Elastic Net| D
    C & D --> E[choose α by CV]
    E --> F[coefficient path, sparsity]
---

Ordinary least squares uses every feature as hard as the training data allows. With 50 rows and 40 features, of which 5 matter, it fits the 35 noise columns too, and in the demo its test error is 50.75 where the noise floor is 4. Regularised regression adds a penalty on the size of the weights to the loss, so that a weight has to earn its size by reducing the error. Ridge penalises squared weights and shrinks all of them; Lasso penalises absolute weights and sets some to exactly zero; Elastic Net mixes the two.

## Ridge (L2)

**Ridge regression** adds the squared length of the weight vector to the squared error, scaled by a strength $\alpha \ge 0$:

$$
\min_w\; \|y - Xw\|^2 + \alpha\|w\|_2^2
$$

The gradient is $-2X^\top(y - Xw) + 2\alpha w$, and setting it to zero gives a closed form:

$$
\boxed{\hat w_{ridge} = (X^\top X + \alpha I)^{-1}X^\top y}
$$

Adding $\alpha I$ raises every eigenvalue of $X^\top X$ by $\alpha$, so the matrix is invertible even when features are collinear or outnumber the rows; that was Hoerl and Kennard's motivation in 1970. The intercept should not be shrunk, so `Ridge.fit` centres $X$ and $y$, solves for $w$, and recovers the intercept afterwards.

What the penalty does is clearest in the basis of the singular value decomposition $X = USV^\top$, where $s_j$ are the singular values, $u_j$ the left singular vectors and $v_j$ the right ones:

$$
\hat w_{ridge} = \sum_j \frac{s_j^2}{s_j^2 + \alpha}\cdot\frac{u_j^\top y}{s_j}\,v_j
$$

Without the first fraction this is the least-squares solution. Ridge multiplies each component by $s_j^2 / (s_j^2 + \alpha)$. With $\alpha = 1$, a direction with $s_j = 10$ keeps 99% of its weight and a direction with $s_j = 0.1$ keeps 1%. Small singular values are directions in which the data barely varies, where least squares divides by a small $s_j$ and amplifies noise, and those are the directions Ridge suppresses. No weight becomes exactly zero.

## Lasso (L1)

The **Lasso** (Tibshirani, 1996) penalises the sum of absolute weights instead:

$$
\min_w\; \frac{1}{2n}\|y - Xw\|^2 + \alpha\|w\|_1
$$

$|w|$ has no derivative at 0, so there is no closed form, but the problem can be solved exactly one weight at a time, a method called **coordinate descent**. Hold every weight except $w_j$ fixed and let $r$ be the current residual. The one-dimensional problem is

$$
\min_{w_j}\; \frac{1}{2n}\|r + x_jw_j^{old} - x_jw_j\|^2 + \alpha|w_j|
$$

and its solution is the **soft-threshold**:

$$
w_j = \frac{S(\rho_j, \alpha)}{z_j}, \quad \rho_j = \frac1n x_j^\top(r + x_jw_j^{old}),\quad z_j = \frac1n x_j^\top x_j, \quad S(\rho,\alpha) = \text{sign}(\rho)\max(|\rho|-\alpha, 0)
$$

Here $\rho_j$ measures how strongly feature $j$ correlates with what the other features have left unexplained, and $z_j$ is the feature's mean square. The operator $S$ moves $\rho_j$ toward zero by $\alpha$ and stops at zero. If $|\rho_j| \le \alpha$, the weight is exactly 0 and the feature is out of the model. Cycle through the features until no weight changes by more than a tolerance; `ElasticNet.fit` is that loop in about 20 lines.

The geometric reason for exact zeros is the shape of the constraint. Minimising with an L1 penalty is equivalent to minimising the error subject to $\|w\|_1 \le t$, and that region is a diamond with corners on the axes. The elliptical contours of the squared error often first touch the diamond at a corner, where some coordinates are 0. The L2 region is a sphere with no corners, so Ridge shrinks and never selects.

## Elastic Net

The Lasso has two weaknesses that come from the same corners. Given a group of highly correlated features it keeps one, chosen almost arbitrarily, and drops the rest, so the selected set changes from sample to sample. And when features outnumber rows it can select at most $n$ of them. **Elastic Net** (Zou and Hastie, 2005) adds a Ridge term to stabilise the choice. With mixing ratio $\rho \in [0, 1]$ (the `l1_ratio` argument):

$$
\min_w \frac{1}{2n}\|y - Xw\|^2 + \alpha\,\rho\,\|w\|_1 + \frac{\alpha(1-\rho)}{2}\|w\|_2^2
$$

The coordinate update becomes $w_j = S(\rho_j, \alpha\rho)/(z_j + \alpha(1-\rho))$: the L1 part thresholds the numerator and the L2 part enlarges the denominator. The L2 term makes the objective strictly convex, so two identical features receive identical weights. The demo builds three near-copies of one signal. Lasso gives them weights of 2.38, 0.61 and 0; Elastic Net gives 1.11, 1.03 and 0.85. The cost is a second hyper-parameter to tune.

## Worked example

Take three standardised, uncorrelated features, so $z_j = 1$ and each $\rho_j$ equals the least-squares weight. Let those weights be $3.0$, $0.8$ and $-0.2$, and set $\alpha = 0.5$. The Lasso subtracts 0.5 from each magnitude and stops at zero: $2.5$, $0.3$ and $0$. Pure L2 in the same scaling divides each by $1 + \alpha = 1.5$: $2.0$, $0.533$ and $-0.133$. The Lasso removes a fixed amount, which eliminates small weights and leaves large ones 17% low. Ridge removes a fixed fraction, a third of every weight, which hurts the large one most in absolute terms and eliminates nothing.

On the demo's 50 rows and 40 features, with each $\alpha$ chosen by 5-fold cross-validation:

| Model | Test MSE | Non-zero weights | $\|w\|_2$ |
|-------|---------:|-----------------:|----------:|
| OLS | 50.75 | 40 | 9.56 |
| Ridge, $\alpha = 26.4$ | 24.46 | 40 | 2.77 |
| Lasso, $\alpha = 0.248$ | 8.73 | 17 | 4.67 |
| Elastic Net, $\alpha = 0.248$ | 14.76 | 26 | 3.75 |

The Lasso wins because the truth is sparse: it keeps all 5 real features and 12 noise features with small weights. Ridge halves the error of least squares and still spreads weight over all 40 columns. If the truth were 40 small effects, the ranking would reverse.

## Bayesian view

Each penalty is equivalent to a belief about the weights stated before seeing data. Suppose the noise is normal with variance $\sigma^2$ and each weight has an independent normal prior with mean 0 and variance $\tau^2$. The negative log of the posterior is $\frac{1}{2\sigma^2}\|y - Xw\|^2 + \frac{1}{2\tau^2}\|w\|^2$ plus constants. Multiplying by $2\sigma^2$ gives the Ridge objective with $\alpha = \sigma^2 / \tau^2$, so the Ridge solution is the most probable weight vector under that prior, the maximum a posteriori (MAP) estimate.

Replace the normal prior with a Laplace prior, whose density is proportional to $e^{-|w|/b}$, and the same steps give an L1 penalty. The Laplace density has a sharp peak at zero and heavier tails than the normal, which matches the Lasso's behaviour: most weights at zero, a few large. The reading of $\alpha$ is the practical part: noisier data (large $\sigma^2$) or a stronger belief that weights are small (small $\tau^2$) both call for more regularisation.

## Choosing α

Standardise the features before fitting. The penalty treats all weights alike, and a weight's size depends on its feature's units: a length in millimetres has a weight 1,000 times smaller than the same length in metres and would be penalised a million times less under L2. Then evaluate a grid of $\alpha$ values spaced evenly on a log scale by cross-validation, and plot the **coefficient path**, each weight as a function of $\alpha$, to see the order in which features enter.

Three things go wrong on a first attempt. The $\alpha$ of Ridge and of the Lasso are not on the same scale: the Ridge objective here uses the sum of squared errors and the Lasso uses the mean divided by 2, which is why the demo selects 26.4 for one and 0.248 for the other. Scaling fitted on all rows leaks into the folds, so put the scaler and the model in one `Pipeline`. And the set of features the Lasso selects is not a list of the true causes; with correlated features it is unstable, and resampling the rows changes it.

## In production

Friedman, Hastie and Tibshirani (2010, "Regularization Paths for Generalized Linear Models via Coordinate Descent") built the glmnet package on the update derived above and made it fast with two observations. First, the soft-threshold shows that every weight is zero once $\alpha \ge \max_j |x_j^\top y| / n$, so the search has a natural starting point. Second, the solution at one $\alpha$ is an excellent starting guess for the next smaller one, so computing 100 values along the path costs little more than computing the last one cold. scikit-learn's `LassoCV` and `ElasticNetCV` use the same scheme, with 100 values per path by default. Use those estimators inside a pipeline with a scaler, and do not write a grid search over `Lasso`, which refits from zero at every value.

## Exercises

1. Run the demo; compare OLS with the CV-tuned Ridge and Lasso. Which extra features does Lasso keep, and how large are their weights?
2. Verify the SVD shrinkage formula numerically against `Ridge.fit`.
3. Create 3 almost-identical features; compare how Lasso and Elastic Net distribute the weight.
