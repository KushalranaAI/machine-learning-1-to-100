---
title: Polynomial & Non-linear Regression
order: 2
summary: Fit curves with polynomial basis expansions (still linear least squares!), compare with kNN and tree regression, and choose model complexity by cross-validation.
level: intermediate
minutes: 40
why: Real relationships curve. Basis expansions let the trusted linear-regression machinery fit curves, and comparing them with kNN and trees shows the different ways models can be flexible - and overfit.
background: Polynomial fitting was used by Gergonne (1815). Splines (Schoenberg, 1946) and later kernel methods generalise the same "linear in the parameters, non-linear in the inputs" idea.
use_cases:
  - Dose-response and growth curves
  - Physical relationships (drag ∝ velocity²)
  - Any curved trend where interpretability matters
where_used:
  - 01-house-prices
prerequisites:
  - 07-regression/01-linear-regression
  - 06-model-evaluation/04-bias-variance-tradeoff
code:
  - mlscratch/preprocessing.py:PolynomialFeatures
  - mlscratch/neighbors.py:KNeighborsRegressor
  - mlscratch/tree.py:DecisionTreeRegressor
demo: demo.py
widgets:
  - bias-variance
cons:
  - High-degree polynomials oscillate wildly at the edges (Runge's phenomenon) and extrapolate terribly
workflow: |
  flowchart LR
    A[x] --> B[basis expansion: 1, x, x², …, xᵖ]
    B --> C[ordinary least squares]
    C --> D[choose p by CV]
    A --> E[alternatives: kNN / tree regression]
    D & E --> F[compare validation RMSE]
---

A straight line fitted to a curved relationship is wrong in a systematic way: too high at the ends and too low in the middle, or the reverse, however much data you collect. Polynomial regression fixes this without a new algorithm. It adds powers of the features as extra columns and runs ordinary linear regression on the wider table. The method is cheap and interpretable, and it has two sharp failure modes: high degrees oscillate, and every polynomial misbehaves outside the range it was trained on.

## Linear in the parameters

For one feature $x$, a polynomial model of degree $p$ is

$$
\hat y = w_0 + w_1x + w_2x^2 + \dots + w_px^p = \phi(x)^\top w, \qquad \phi(x) = [1, x, x^2, \dots, x^p]
$$

The function $\phi$ is a **feature map**: it turns one input number into a vector of $p + 1$ numbers. The prediction is a curve in $x$, and it is still a weighted sum of the entries of $\phi(x)$. "Linear" in linear regression refers to the weights, not to the inputs. So the whole of the previous lesson applies after one substitution: build the matrix $\Phi$ whose row $i$ is $\phi(x_i)$ and solve $\hat w = (\Phi^\top\Phi)^{-1}\Phi^\top y$. The loss is still a convex bowl with one minimum.

With several features, `PolynomialFeatures` adds every product of features up to total degree $p$, so degree 2 on $(x_1, x_2)$ produces $x_1, x_2, x_1^2, x_1x_2, x_2^2$. The products are **interaction terms**: $x_1x_2$ lets the effect of one feature depend on the value of another. The column count grows fast. For $d$ features and degree $p$ it is $\binom{d+p}{p} - 1$: 285 columns for $d = 10$, $p = 3$, and 176,850 for $d = 100$, $p = 3$. Beyond a handful of features, a full polynomial expansion is the wrong tool; use trees or kernels, which reach the same interactions without materialising the columns.

## Worked example

Take four points on the curve $y = x^2 + 1$: $(-1, 2)$, $(0, 1)$, $(1, 2)$ and $(2, 5)$. First fit a line. The means are $\bar x = 0.5$ and $\bar y = 2.5$. The sum of products of deviations is $0.75 + 0.75 - 0.25 + 3.75 = 5$ and the sum of squared $x$ deviations is $2.25 + 0.25 + 0.25 + 2.25 = 5$, so the slope is 1 and the intercept is $2.5 - 0.5 = 2$. The line predicts 1, 2, 3, 4 against targets of 2, 1, 2, 5. The residuals are $1, -1, -1, 1$: positive at both ends and negative in the middle, the signature of missing curvature, with a squared error of 4.

Now add the column $x^2$. The rows of $\Phi$ are $(1, -1, 1)$, $(1, 0, 0)$, $(1, 1, 1)$ and $(1, 2, 4)$, and the weights $w = (1, 0, 1)$ reproduce every target exactly, so the squared error is 0. The same least-squares solver produced both fits; only the columns changed.

## Choosing the degree

Raising $p$ can only lower the training error, because the degree-$p$ model contains every model of lower degree: set the top weight to zero and you have the degree $p - 1$ fit. Training error therefore cannot choose $p$. With $n$ points, degree $n - 1$ passes through every one of them and has learned the noise exactly. Choose $p$ by cross-validated error, which falls while added flexibility removes bias and rises once it mostly adds variance.

The demo fits degrees 1 to 15 to 60 noisy points from $0.5x + \sin 3x$ on $[-1, 1]$ and prints the 5-fold RMSE for each. Degrees 1 and 2 score 0.415 and 0.440. Degree 3 drops to 0.173, the minimum. Degrees 4 to 9 stay between 0.18 and 0.21, then the error climbs to 0.375 at degree 14 and jumps to 2.118 at degree 15. The curve is flat near the minimum and steep on the right, so when two degrees are within noise of each other, take the lower one.

High degrees also break the arithmetic. With $x$ around 1,000, the column $x^{15}$ holds values near $10^{45}$ next to a column of ones, and $\Phi^\top\Phi$ cannot be solved accurately in 64-bit floats. The demo measures its condition number at degree 15 as $3.4 \times 10^{72}$ for $x$ in $[-1000, 1000]$ and $1.6 \times 10^{11}$ after rescaling $x$ to $[-1, 1]$. Rescale to $[-1, 1]$ before expanding. Orthogonal bases such as Legendre or Chebyshev polynomials reduce the conditioning problem further, because their columns are much less correlated than raw powers.

## Runge's phenomenon

More degrees do not always mean a better approximation, even with no noise. Runge showed in 1901 that interpolating $f(x) = 1/(1 + 25x^2)$ at equally spaced points on $[-1, 1]$ gets worse as the degree rises: the polynomial matches the function at the points and swings further and further from it between them, most violently near the two ends of the interval. This is **Runge's phenomenon**. A polynomial is a global object, with every weight affecting the curve everywhere, so forcing agreement in the middle is paid for at the edges.

The same global behaviour makes polynomials dangerous for **extrapolation**, prediction outside the training range. Far from the origin the highest power dominates, so the curve heads to plus or minus infinity at a rate set by $x^p$, whatever the data did. The demo trains four models on $[-1, 1]$ and scores them outside it. The degree-3 polynomial has an RMSE of 1.38 and the degree-15 polynomial 1,475.72. A 5-nearest-neighbour regressor scores 0.82 and a depth-4 tree 0.61; both predict a constant beyond the edge, which is wrong and bounded.

## Other non-linear regressors (preview)

A polynomial bends the whole curve with a few global weights. The alternatives in later parts are local: they predict from the training rows near the query point, so a change in one region does not disturb another. That removes the oscillation problem and gives up the single readable formula.

Each trades smoothness, cost and interpretability differently, and none of them extrapolates a trend, as the demo's numbers show. If you need a curve that continues sensibly outside the data, you need a model whose form encodes that trend, which is an argument for a low-degree polynomial or a transformation such as $\log x$ chosen from domain knowledge.

- **kNN regression**: $\hat y(x)$ is the mean of the $k$ nearest training targets. It has no training step, produces a step-like curve, and costs a search through the training set at prediction time.
- **Regression trees**: piecewise-constant predictions from recursive splits on one feature at a time (Part 8). They find interactions without being told and cannot produce a smooth curve.
- **Ensembles and neural networks**: averages of many trees and compositions of learned non-linear features (Parts 9 and 11). They are the most accurate on large tabular and perceptual datasets and the hardest to interpret.

## What engineers get wrong

The usual first error is to pick the degree by training R², which selects the highest degree offered. The second is to expand before splitting off the scaler: the range used for rescaling must come from the training fold, so the rescaling and `PolynomialFeatures` belong in one `Pipeline`. The third is to trust predictions at the edge of the data as much as those in the middle, where the fit is supported on both sides.

A subtler error is reading individual polynomial weights. Powers of one feature are strongly correlated: on $[1, 2]$ the correlation between $x$ and $x^2$ is 0.996, and on $[-1, 1]$ the correlation between $x$ and $x^3$ is 0.92. Their weights therefore have large standard errors and trade off against each other. Interpret the fitted curve by plotting it, not by reading $w_2$.

## In production

NumPy's own documentation steers users away from raw powers. The page for `numpy.polyfit` describes it as part of the old polynomial API, notes that the fit can be badly conditioned when the degree is high or the points are badly centred, and recommends `numpy.polynomial.Polynomial.fit`, which maps the data's domain onto $[-1, 1]$ before solving and maps it back afterwards. scikit-learn added `SplineTransformer` in version 1.0 as the alternative to `PolynomialFeatures` for curved effects: a spline is built from low-degree polynomial pieces joined at knots, so each weight influences only a short interval and the edge oscillation does not arise. Keep polynomial degree at 2 or 3, rescale inside the pipeline, and when a degree-3 fit is not flexible enough, change to splines or a tree-based model and do not raise the degree.

## Exercises

1. In the widget, find the degree where the test error is lowest for 15 and for 80 points.
2. Run the demo: which model extrapolates most sensibly beyond the training range?
3. Fit degree 15 with and without scaling x to [-1, 1]; compare the condition numbers.
