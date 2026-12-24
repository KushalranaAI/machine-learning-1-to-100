---
title: Linear Regression (OLS)
order: 1
summary: The model, the least-squares loss, the normal equation derived step by step, gradient descent, the probabilistic view, assumptions, interpretation and diagnostics.
level: beginner
minutes: 60
why: Linear regression is the simplest useful model and the foundation for almost everything else - logistic regression, neural networks and boosting all reuse its ideas. It is also still the right choice whenever interpretability and robustness matter.
background: Legendre (1805) and Gauss (1809) invented least squares to fit planetary orbits. Galton coined "regression" (1886) studying heights of parents and children ("regression to the mean").
use_cases:
  - House price, salary and demand prediction
  - Estimating the effect of a factor while controlling for others (economics, medicine)
  - Baseline model for any regression problem
  - Trend lines and forecasting components
where_used:
  - 01-house-prices
prerequisites:
  - 00-math-foundations/01-linear-algebra
  - 00-math-foundations/02-calculus-gradients
code:
  - mlscratch/linear_model.py:LinearRegression
  - cpp/include/mlcpp/linear_regression.hpp
demo: demo.py
widgets:
  - linear-regression
pros:
  - Fast, closed-form solution, no hyper-parameters
  - Coefficients are directly interpretable
  - Works well with little data when the relationship is roughly linear
cons:
  - Only straight-line (hyperplane) relationships unless you engineer features
  - Sensitive to outliers (squared loss) and to collinear features
workflow: |
  flowchart LR
    A[X n×d, y] --> B[add bias column]
    B --> C{n·d small?}
    C -->|yes| D[solve XᵀX w = Xᵀy  via lstsq]
    C -->|huge data| E[gradient descent on MSE]
    D & E --> F[w, b]
    F --> G[ŷ = Xw + b]
    G --> H[RMSE, R², residual plots]
---

Linear regression predicts a number as a weighted sum of the features. It is the one model in this course whose best weights you can write down as a formula, whose every weight has a unit and a meaning, and whose uncertainty can be computed exactly. Those three properties make it the baseline every other regressor must beat and the first model to try when someone needs to know why a prediction came out as it did.

## The model and the loss

The prediction for a row with features $x_1, \dots, x_d$ is

$$
\hat y = w_1x_1 + w_2x_2 + \dots + w_dx_d + b = w^\top x + b
$$

where the **weights** $w_j$ and the **intercept** $b$ are the parameters to learn. The weight $w_j$ is the change in $\hat y$ when $x_j$ rises by one unit with every other feature held fixed, so it carries the units of $y$ per unit of $x_j$. To simplify the algebra, append a constant feature $x_0 = 1$ to every row. The intercept becomes an ordinary weight and the predictions for all $n$ rows are $\hat y = Xw$, with $X$ an $n \times (d+1)$ matrix. `add_bias` in `mlscratch/base.py` does this.

Training means choosing $w$ to make the predictions close to the targets, and "close" needs a definition. Linear regression uses the mean squared error:

$$
L(w) = \frac{1}{n}\sum_{i=1}^n (y_i - x_i^\top w)^2 = \frac{1}{n}\|y - Xw\|^2
$$

Squaring is chosen for its consequences. The loss is a quadratic bowl in $w$, so it is differentiable everywhere, has no local minima other than the global one, and can be minimised in closed form. Absolute error is a reasonable alternative with none of those properties. The price is sensitivity: one target that is wrong by 100 contributes 10,000 to the sum and can drag the whole line toward it.

## The normal equation

Expand the squared norm: $\|y - Xw\|^2 = y^\top y - 2w^\top X^\top y + w^\top X^\top X w$. Two matrix-calculus rules, $\nabla_w(a^\top w) = a$ and $\nabla_w(w^\top A w) = 2Aw$ for symmetric $A$, give the gradient:

$$
\nabla_w L = \frac{1}{n}\left(-2X^\top y + 2X^\top X w\right)
$$

Setting it to zero gives the **normal equation**:

$$
\boxed{X^\top X\, w = X^\top y \quad\Rightarrow\quad \hat w = (X^\top X)^{-1}X^\top y}
$$

The matrix of second derivatives, $\frac{2}{n}X^\top X$, is positive semi-definite, so the point where the gradient vanishes is the global minimum. Rearranged, the equation reads $X^\top(y - X\hat w) = 0$: the residual vector is orthogonal to every column of $X$. Geometrically, $X\hat w$ is the orthogonal projection of $y$ onto the space spanned by the feature columns, the closest point to $y$ that any choice of weights can reach.

The formula is for understanding, not for code. Forming $X^\top X$ squares the condition number of the problem, and inverting it fails outright when two features are collinear. `LinearRegression(solver="normal")` calls `np.linalg.lstsq`, which solves the same minimisation through the singular value decomposition and returns the minimum-norm solution when $X^\top X$ is singular. Either way the cost is $O(nd^2 + d^3)$: affordable at $d = 1{,}000$, prohibitive at $d = 1{,}000{,}000$.

## Worked example

Fit a line to three points: $(1, 1)$, $(2, 3)$ and $(3, 4)$. With the bias column, the rows of $X$ are $(1, 1)$, $(1, 2)$, $(1, 3)$ and $y = (1, 3, 4)$. Then

$$
X^\top X = \begin{pmatrix} 3 & 6 \\ 6 & 14 \end{pmatrix}, \qquad X^\top y = \begin{pmatrix} 8 \\ 19 \end{pmatrix}
$$

The determinant is $3 \times 14 - 6 \times 6 = 6$, so the inverse is $\frac{1}{6}\begin{pmatrix} 14 & -6 \\ -6 & 3 \end{pmatrix}$ and $\hat w = \frac16 (14 \times 8 - 6 \times 19,\ -6 \times 8 + 3 \times 19) = (-\tfrac13,\ 1.5)$. The line is $\hat y = 1.5x - 0.333$. Its predictions are 1.167, 2.667 and 4.167, and the residuals are $-0.167$, $0.333$ and $-0.167$. Check the orthogonality: the residuals sum to 0 (orthogonal to the bias column), and $1(-0.167) + 2(0.333) + 3(-0.167) = 0$ (orthogonal to $x$).

The demo does the same with 375 training rows of synthetic house prices generated from $50 + 2.0 \cdot \text{area} + 8 \cdot \text{rooms} - 0.9 \cdot \text{age}$ plus noise with a standard deviation of 25. The fitted model is $49.07 + 2.010 \cdot \text{area} + 7.832 \cdot \text{rooms} - 0.946 \cdot \text{age}$, with a test RMSE of 24.47, which is the noise level, and $X^\top$ times the residuals prints as zeros.

## Gradient descent

When $d$ is too large for an $O(d^3)$ solve, or the data does not fit in memory, minimise the same loss iteratively. Start from $w = 0$ and repeatedly step against the gradient with **learning rate** $\eta$:

$$
w \leftarrow w - \eta\,\frac{2}{n}X^\top(Xw - y)
$$

One step costs $O(nd)$, and a mini-batch version computes the gradient on a few hundred rows at a time. The loss is convex, so gradient descent converges to the normal-equation solution provided $\eta < 2/\lambda_{max}$, where $\lambda_{max}$ is the largest eigenvalue of the Hessian $\frac{2}{n}X^\top X$. Above that bound each step overshoots by more than it corrects and the loss diverges.

Feature scaling decides whether this is practical. On the demo's raw features, where area ranges up to 250, $\lambda_{max}$ is about 54,800, so $\eta$ must stay below $3.7 \times 10^{-5}$, and the ratio of largest to smallest eigenvalue is about 278,000: the step size that is safe for the steepest direction makes almost no progress along the flattest. After standardising, $\lambda_{max}$ is 3.8 and the ratio is 22. The demo uses $\eta = 0.1$ on scaled features and stops after 1,520 iterations with the same weights as the closed form to three decimals.

## The probabilistic view

Squared error is also what you get from a noise model. Assume $y_i = x_i^\top w + \varepsilon_i$, where the errors $\varepsilon_i$ are independent draws from a normal distribution with mean 0 and variance $\sigma^2$. The log-likelihood of the observed targets is

$$
\log p(y\mid X, w) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i(y_i - x_i^\top w)^2
$$

Only the last term depends on $w$, and it is the negative sum of squared errors. Maximising the likelihood and minimising squared error select the same $w$.

The noise model buys something the loss alone does not: the uncertainty of each weight. The estimate $\hat w$ is a linear function of the noisy $y$, and its covariance is $\mathrm{Var}(\hat w) = \sigma^2(X^\top X)^{-1}$. The square roots of the diagonal are the **standard errors**. In the demo the area weight is $2.010 \pm 0.056$, giving a 95% interval of $[1.900, 2.121]$ that contains the true 2.0, and the rooms weight is $7.832 \pm 1.758$. Rooms is less certain because it is correlated at 0.91 with area, so the data contains few houses that differ in one and not the other. Adding a near-duplicate of the area column makes this extreme: the two weights come out as 2.77 and $-0.53$ with standard errors of 2.8, fifty times larger than before. Their sum, 2.24, stays close to the original 2.01 and predictions barely change, but neither weight can be interpreted.

## Assumptions and what breaks when they fail

The fit itself needs no assumptions: the normal equation returns the least-squares weights for any data. The assumptions matter for what you conclude afterwards, and they are not equally important. Linearity affects the predictions; if the true relation curves, the model is biased everywhere. Independence and constant variance of the errors affect the standard errors and intervals, which become too narrow. Normality of the errors matters only for small-sample intervals and tests.

Each assumption has a check you can run on the residuals, which is why the residual plot from the regression-metrics lesson is the standard diagnostic. The first mistake people make is to read a weight as a causal effect. "Holding the other features fixed" is a statement about the fitted plane, and when features move together in the data, as rooms and area do, it describes a comparison the data hardly contains.

| Assumption | Check | If violated |
|------------|-------|-------------|
| Linearity | residuals vs fitted - no curve | add polynomial/log features, or a non-linear model |
| Independent errors | no pattern over time / groups | time-series or mixed models |
| Constant variance (homoscedasticity) | no funnel in residuals | log the target, weighted least squares |
| Normal errors | Q-Q plot | matters for CIs, not for predictions |
| No perfect multicollinearity | condition number, VIF | drop/merge features, use Ridge |

## In production

No serious library inverts $X^\top X$. The scikit-learn documentation describes `LinearRegression` as ordinary least squares from `scipy.linalg.lstsq` wrapped as a predictor, and gives its cost as $O(n_{samples}\, n_{features}^2)$. This repository follows the same split: the Python `LinearRegression` calls `lstsq`, and the C++ version in `cpp/include/mlcpp/linear_regression.hpp` solves the normal equation with a Cholesky decomposition, which is faster and requires $X^\top X$ to be positive definite, so it fails on collinear features where `lstsq` does not. scikit-learn also reports no standard errors; statsmodels' `OLS` does. Use a least-squares solver for prediction, switch to gradient-based training only when the feature count makes $d^3$ unaffordable, and use a statistics library when the question is about a coefficient and not about a prediction.

## Exercises

1. In the interactive tab, train with gradient descent and compare the final line with the normal-equation solution.
2. Run the demo; verify the residuals are orthogonal to every feature column.
3. Make two features nearly identical and watch the coefficients' standard errors explode.
