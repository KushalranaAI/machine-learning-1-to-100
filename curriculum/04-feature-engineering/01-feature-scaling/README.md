---
title: Feature Scaling
order: 1
summary: Standardisation, min-max, robust scaling and power transforms - why distance- and gradient-based models need them, and why trees don't.
level: beginner
minutes: 30
why: Features measured in different units (dollars vs years) dominate distance calculations and make gradient descent zig-zag. Scaling puts features on a comparable footing and can turn a useless kNN or a non-converging logistic regression into a good model.
background: Standardisation (z-scores) comes from classical statistics. Its importance for optimisation follows from the condition number of the loss (see the gradient descent lesson).
use_cases:
  - Before kNN, k-means, SVM, PCA, neural networks
  - Before regularised linear models (so the penalty treats all weights fairly)
  - Not needed for decision trees and tree ensembles
where_used:
  - 01-house-prices
  - 03-customer-segmentation
  - 05-digit-recognizer
prerequisites:
  - 00-math-foundations/04-optimization-gradient-descent
code:
  - mlscratch/preprocessing.py:StandardScaler
  - mlscratch/preprocessing.py:MinMaxScaler
  - mlscratch/preprocessing.py:RobustScaler
  - mlscratch/preprocessing.py:PowerTransformer
demo: demo.py
widgets:
  - scaling
pros:
  - Huge accuracy gains for distance-based models
  - Faster, more stable gradient descent
cons:
  - Must be fitted on training data only
  - Makes coefficients harder to read in original units (keep the scaler to invert)
workflow: |
  flowchart LR
    A[X_train] -->|fit: μ, σ / min, max / median, IQR| S[Scaler]
    S -->|transform| B[X_train scaled]
    T[X_test] -->|transform with TRAIN stats| C[X_test scaled]
    B --> M[Model]
    C --> M
---

A model that measures distance or follows a gradient treats a difference of 1 the same way in every column, whatever the unit. Put house size in square feet next to room count and the size column decides every nearest neighbour, every cluster and every gradient step, because its numbers are a few hundred times larger. **Feature scaling** rewrites each column so that one unit means roughly the same thing everywhere. In the demo it lifts a kNN classifier from 0.522 test accuracy (coin flipping) to 0.700 without touching the model.

## Why unscaled features break models

Take three houses described by (size in sq ft, rooms): $A = (1400, 3)$, $B = (1410, 8)$ and $C = (1500, 3)$. The Euclidean distance from $A$ to $B$ is $\sqrt{10^2 + 5^2} = 11.2$, and from $A$ to $C$ it is $100$. A distance-based model therefore calls the 8-room house the closest match to the 3-room house, because 10 sq ft counts as much as 10 rooms. Divide each column by a typical spread, say 300 sq ft and 1.5 rooms, and the distances become $3.33$ for $B$ and $0.33$ for $C$. The ranking flips.

Gradient descent fails for a related reason. For linear regression the Hessian of the mean squared error is $H = \frac{2}{n}X^\top X$, and its eigenvalues measure how curved the loss is along each direction. A feature with values near 10,000 produces curvature about $10^8$ times that of a feature with values near 1, so the **condition number** $\kappa = \lambda_{max}/\lambda_{min}$ is about $10^8$. The step size must satisfy $\eta < 2/\lambda_{max}$ or the steep direction diverges, and with a step that small the flat direction barely moves. Standardising makes $X^\top X/n$ equal to the correlation matrix, whose condition number is near 1 when features are not strongly correlated. The demo measures this: $\kappa$ falls from $9.4 \times 10^6$ to 1.1, standardised gradient descent converges in 133 iterations to an MSE of 21.34, and the raw version, forced down to $\eta = 10^{-10}$, still sits at an MSE of about 2,595 after 5,000 iterations.

## The scalers

Every scaler has the same two-part shape: subtract a **centre**, then divide by a **spread**. They differ in which statistics they use for the two, and that choice decides how they react to outliers. **Standardisation** uses the mean $\mu$ and standard deviation $\sigma$, so the output has mean 0 and standard deviation 1; it is the default. **Min-max scaling** uses the minimum and the range, which pins the output to $[0, 1]$; it suits inputs with hard physical bounds such as pixel intensities from 0 to 255. **Robust scaling** uses the median and the **interquartile range** (IQR, the 75th percentile minus the 25th), two statistics that ignore the most extreme quarter of the data on each side.

The last two rows of the table are a different kind of tool. A scaler is a linear map, so it shifts and stretches a distribution but cannot change its shape: a skewed column stays exactly as skewed. A **power transform** is nonlinear. It picks an exponent $\lambda$ by maximum likelihood so that the transformed values look as Gaussian as possible, then standardises the result. Box-Cox requires strictly positive values; Yeo-Johnson extends the same idea to zero and negative values. In the demo, Yeo-Johnson chooses $\lambda = -0.80$ for a log-normal sample and reduces its skewness from 2.89 to 0.13.

| Scaler | Formula | Output | Use when |
|--------|---------|--------|----------|
| **Standard** | $z = \frac{x-\mu}{\sigma}$ | mean 0, std 1 | default for most models |
| **Min-max** | $x' = \frac{x - \min}{\max - \min}$ | $[0, 1]$ | bounded inputs (pixels), neural nets |
| **Robust** | $x' = \frac{x - \text{median}}{IQR}$ | median 0 | outliers present |
| **Power (Yeo-Johnson / Box-Cox)** | $\lambda$ chosen by max likelihood | ≈ Gaussian | skewed features, linear models |
| **Log** | $\log(1+x)$ | compressed tail | positive, right-skewed (income, counts) |

## Worked example: one outlier, three scalers

Scale the column $x = (1, 2, 3, 4, 100)$ by hand. The mean is $110/5 = 22$. The squared deviations are $441, 400, 361, 324$ and $6084$, which sum to $7610$, so the variance is $1522$ and $\sigma = 39.01$. Standardising gives $(-0.538, -0.513, -0.487, -0.461, 2.00)$. The four ordinary values now span 0.077 units in total: the outlier inflated $\sigma$ so much that the differences between them have almost vanished. Min-max does the same thing more bluntly, with range $99$: $(0, 0.010, 0.020, 0.030, 1)$.

The robust scaler uses the median, 3, and the quartiles, 2 and 4, so the IQR is 2. The result is $(-1, -0.5, 0, 0.5, 48.5)$. The ordinary values keep a spread of 1.5 units and the outlier stays far away, where a model or an outlier filter can still see it. The demo repeats this with 200 normal points and two huge outliers: after standard scaling the normal points have a standard deviation of 0.084, after robust scaling 0.817. Robust scaling does not remove the outlier. It stops the outlier from deciding the scale of everything else.

One more number shows the rule for new data. Suppose a test row holds the value 200. With the training statistics, standardising gives $(200 - 22)/39.01 = 4.56$ and min-max gives $199/99 = 2.01$, outside $[0, 1]$. The test row is transformed with the training centre and spread, and a value outside the training range lands outside the nominal output range.

## Who needs scaling

The test is whether the model's arithmetic compares values across columns. kNN, k-means and RBF-kernel SVMs compute distances, so a large-scale column dominates them as in the three-house example. PCA finds directions of greatest variance, and variance is measured in squared units, so a column in grams outweighs the same column in kilograms by a factor of $10^6$. Ridge and Lasso add a penalty on $\|w\|$, and a feature measured in small units needs a large weight to have the same effect, so it is penalised more for no statistical reason. Neural networks combine both problems: ill-conditioned gradients and activations that saturate when inputs are in the thousands.

Decision trees, random forests and gradient-boosted trees are the exception. A split asks whether $x_j \le t$ for one feature at a time, and any strictly increasing rescaling of $x_j$ leaves the order of the samples, and so the set of possible splits, unchanged.

| Model | Needs scaling? | Why |
|-------|----------------|-----|
| kNN, k-means, SVM (RBF) | **yes** | distances are dominated by large-scale features |
| PCA | **yes** | variance is dominated by large-scale features |
| Linear/logistic regression with GD | **yes** | ill-conditioned loss, slow or divergent training |
| Ridge / Lasso | **yes** | the penalty $\lambda\|w\|$ should treat features equally |
| Neural networks | **yes** | stable activations and gradients |
| Decision trees, random forests, boosting | no | splits depend only on the order of values |

## What it costs and where it breaks

A scaler is a fitted object with state, and that state becomes part of the model. `StandardScaler.fit` in `mlscratch/preprocessing.py` stores `mean_` and `scale_`; `transform` applies them; `inverse_transform` undoes them, which is how you report predictions or coefficients in original units. Lose the scaler, or refit it on different data at serving time, and the model receives inputs in units it was never trained on. A constant column has $\sigma = 0$, and the implementation sets its scale to 1 so that the division returns 0 instead of `nan`.

Scaling also changes what the model means. Coefficients of a standardised linear model are in "per standard deviation" units, which makes them comparable to each other and unreadable in dollars until you divide by `scale_`. Centring destroys sparsity: subtracting a nonzero mean from a sparse matrix that is 99% zeros turns every zero into a stored number, so the matrix stores about 100 times as many numbers and a 1 GB input no longer fits in memory. And standardising a heavily skewed column produces mean 0 and standard deviation 1 with most of the mass still crammed near one end; use a log or power transform first.

## What engineers get wrong first

The first mistake is fitting the scaler on the full dataset before the train/test split. The mean and standard deviation then contain information from the test rows, which is a **leak**: the evaluation sees data it is supposed to be blind to. For a plain scaler on thousands of rows the leaked amount is small, but the habit is the same one that produces large leaks with target encoding and feature selection. Fit on the training fold only and transform everything else with those statistics.

The second is scaling the wrong things. One-hot columns are already 0 or 1, and standardising them makes rare categories look enormous (a category present in 0.1% of rows gets the value 31.6 after standardising). The third is choosing min-max for data with outliers, which the worked example shows squeezes the ordinary values into a few percent of the range.

## In production

scikit-learn solves the fit-on-train-only problem structurally. A `Pipeline([("scale", StandardScaler()), ("model", ...)])` is one estimator, so `cross_val_score` and `GridSearchCV` refit the scaler on the training part of every fold and apply it to the held-out part, and the pickled pipeline carries the training statistics to serving. The library also guards the sparsity failure: `StandardScaler` refuses to centre a sparse matrix and raises an error telling you to pass `with_mean=False`, which divides by the standard deviation without subtracting the mean. The scikit-learn user guide for stochastic gradient descent states that SGD is sensitive to feature scaling and recommends scaling inputs to $[0, 1]$ or $[-1, 1]$, or standardising them. In your own code, never call `fit_transform` on a full dataset that you will later split. Put the scaler in the pipeline, and ship the pipeline, not the bare model.

## Exercises

1. In the interactive visual, switch scalers with and without the outlier and watch the nearest neighbours change. Predict first which scaler keeps the neighbours stable.
2. Run the demo and compare kNN accuracy and gradient-descent convergence with and without scaling. Then multiply the noise column by 10 instead of 1,000 and predict what happens to the unscaled accuracy.
3. Why is it a leak to scale before splitting into train and test? Try both orders on a dataset of 30 rows and of 3,000 rows and compare the test scores.
