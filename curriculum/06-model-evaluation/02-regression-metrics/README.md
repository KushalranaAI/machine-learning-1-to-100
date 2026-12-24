---
title: Regression Metrics
order: 2
summary: MSE, RMSE, MAE, R², adjusted R², MAPE and RMSLE - what each measures, which loss it corresponds to, and how to read residual plots.
level: beginner
minutes: 30
why: The metric defines what "good" means. RMSE punishes big misses, MAE treats all errors alike, R² compares with a trivial baseline, RMSLE cares about relative error. Choosing wrong optimises the wrong behaviour.
background: Least squares (Gauss/Legendre, ~1805) made squared error the default. Robust statistics (Laplace, then Huber 1964) motivated absolute and hybrid losses.
use_cases:
  - Price, demand and sales forecasting
  - Any continuous target
where_used:
  - 01-house-prices
code:
  - mlscratch/metrics.py:mean_squared_error
  - mlscratch/metrics.py:mean_absolute_error
  - mlscratch/metrics.py:r2_score
demo: demo.py
workflow: |
  flowchart LR
    A[Predictions ŷ] --> B[Residuals y - ŷ]
    B --> C[Aggregate: RMSE / MAE / R²]
    B --> D[Plot residuals vs ŷ: patterns = missing structure]
    C --> E[Compare with a baseline: predict the mean]
---

A regression model produces one error per row, and a metric collapses those errors into a single number that the whole project then optimises. The collapse is a choice. Squaring the errors says one miss of 100 is as bad as a hundred misses of 10; taking absolute values says it is as bad as ten. Pick the metric that matches what a wrong prediction costs, or the model will be tuned to behave in a way nobody asked for.

## The metrics

Every metric starts from the **residual** $e_i = y_i - \hat y_i$, the true value minus the prediction for row $i$. **Mean squared error** (MSE) averages $e_i^2$. Squaring makes the contribution grow quadratically, so a residual of 10 counts 100 times as much as a residual of 1, and a few large misses dominate the total. MSE is in squared units (dollars squared), which nobody can read, so you report its square root, **RMSE**, in the units of $y$. **Mean absolute error** (MAE) averages $|e_i|$, so every unit of error costs the same wherever it occurs.

RMSE is never smaller than MAE on the same residuals, and the two are equal only when every residual has the same size. The ratio tells you about the tails. For normally distributed errors with standard deviation $\sigma$, RMSE is $\sigma$ and MAE is $\sigma\sqrt{2/\pi} \approx 0.80\,\sigma$, a ratio of about 1.25. A ratio of 3 means a small number of rows carry most of the squared error, and you should look at those rows before you look at the model.

Two metrics measure relative error. **MAPE** divides each absolute residual by the true value, which makes it unit-free and readable as a percentage, and undefined when $y = 0$. **RMSLE** is RMSE computed on $\log(1 + y)$, so it scores the ratio between prediction and truth: predicting 150 for a true 100 costs $\log(151/101) = 0.40$, while predicting 50 costs $\log(101/51) = 0.68$. It punishes under-prediction more than over-prediction of the same absolute size.

| Metric | Formula | Units | Optimal constant prediction | Sensitive to outliers |
|--------|---------|-------|------------------------------|------------------------|
| MSE | $\frac1n\sum(y-\hat y)^2$ | squared | mean | very |
| **RMSE** | $\sqrt{\text{MSE}}$ | same as $y$ | mean | very |
| **MAE** | $\frac1n\sum\lvert y-\hat y\rvert$ | same as $y$ | **median** | little |
| **R²** | $1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$ | none | - | very |
| Adjusted R² | $1-(1-R^2)\frac{n-1}{n-p-1}$ | none | - | very |
| MAPE | $\frac1n\sum\left\lvert\frac{y-\hat y}{y}\right\rvert$ | % | - | explodes near $y=0$ |
| RMSLE | $\sqrt{\frac1n\sum(\log(1+y)-\log(1+\hat y))^2}$ | ≈ relative | - | little |

## What each metric asks the model to predict

A metric used as a training loss decides which summary of the target the model learns. Ask what single constant $c$ minimises each loss. For squared error, the derivative of $\sum (y_i - c)^2$ with respect to $c$ is $-2\sum (y_i - c)$, which is zero when $c$ equals the mean. For absolute error, the derivative of $\sum |y_i - c|$ is $\sum \text{sign}(c - y_i)$: the number of points below $c$ minus the number above. That is zero when half the points lie on each side, which is the median.

The same holds row by row for a full model. Training on squared error produces an estimate of the conditional mean of $y$ given the features; training on absolute error produces the conditional median. For a symmetric target the two agree. For a skewed one, such as income or delivery time, they do not. The demo draws 1,000 values from a log-normal distribution with mean 27.09 and median 19.74, searches a grid of constants, and finds that 27.08 minimises MSE and 19.74 minimises MAE. A model evaluated on MAE but trained on MSE is being asked for the median and taught the mean.

## R² and its baseline

**R²** compares the model's squared error with the squared error of a fixed baseline that always predicts $\bar y$, the mean of the evaluation targets. A value of 0.8 says the model removes 80% of the baseline's squared error. A value of 0 says it does no better than the mean. On test data nothing stops the model from doing worse than the mean, so R² can be negative; in the demo, predicting the targets in reversed order scores $-1.05$.

R² has two traps. On training data, adding a feature to a least-squares model never lowers it, because the fit can always set the new coefficient to zero and keep the old error. **Adjusted R²** corrects for this by charging for each of the $p$ features: with $n = 50$, $p = 10$ and $R^2 = 0.80$, it is $1 - 0.20 \times 49/39 = 0.749$. Cross-validated error is the more direct fix. The second trap is that R² depends on the spread of the targets in the evaluation set. The same RMSE of 8 gives $R^2 = 0.83$ when the targets have a standard deviation of 19.2 and $R^2 = 0.36$ when it is 10, so R² values from different datasets are not comparable.

## Worked example

Five houses sell for 200, 250, 300, 350 and 400 (thousand dollars), and the model predicts 210, 240, 310, 330 and 420. The residuals are $-10, 10, -10, 20, -20$. MAE is $70 / 5 = 14$. The squared residuals are 100, 100, 100, 400 and 400, so MSE is $1{,}100 / 5 = 220$ and RMSE is $\sqrt{220} = 14.8$. The mean price is 300 and the squared deviations from it sum to 25,000, so $R^2 = 1 - 1{,}100 / 25{,}000 = 0.956$.

Now change one prediction: the model says 600 for the last house, a residual of $-200$. MAE becomes $250 / 5 = 50$. MSE becomes $40{,}700 / 5 = 8{,}140$, RMSE is 90.2, and $R^2 = 1 - 40{,}700 / 25{,}000 = -0.63$. One bad row multiplied MAE by 3.6 and RMSE by 6.1, and moved R² from "excellent" to "worse than the mean". The demo repeats this on 200 rows: one prediction off by 300 moves RMSE from 8.23 to 22.40, MAE from 6.53 to 7.98, and R² from 0.817 to $-0.358$.

## Read the residuals

An aggregate metric cannot tell noise from a pattern the model missed. Two models with the same RMSE can be wrong in different ways: one is off by a random amount everywhere, the other is accurate for small predictions and badly wrong for large ones. A correct model leaves residuals that look like noise, centred on zero with the same spread at every prediction level. Any visible structure in the residuals is signal that is still in the data and not in the model.

Plot the residuals against the predictions, and then against each feature and against time if the rows have an order. The demo fits a straight line to three targets and saves the three plots: a linear target gives a flat band, a target containing $x^2$ gives a U-shaped curve, and an exponential target gives a spread that widens to the right.

- A random cloud around 0 means the model has captured the structure it can.
- A curve means missing non-linearity: add a transformed feature or use a non-linear model.
- A funnel means the error grows with the prediction: model $\log y$ and report RMSLE.
- A few huge residuals are outliers or data errors: inspect those rows before changing the model.

## What it costs and where it breaks

Each metric fails in a known place. RMSE lets a handful of rows decide the ranking of two models. MAE ignores how bad the worst misses are, which matters when one large miss causes an outage or a stock-out. MAPE cannot be computed when a target is zero and is dominated by small targets: an error of 5 on a true value of 10 counts as 50%, the same error on a true value of 1,000 counts as 0.5%. It is also asymmetric. A forecast that cannot go below zero has a worst case of 100% when it under-predicts and no upper bound when it over-predicts, so selecting models by MAPE favours low forecasts.

The common first mistakes are reporting R² without the RMSE in real units, comparing RMSE between targets on different scales, and evaluating a model trained on $\log y$ in log units when the business reads currency. Back-transform the predictions before you score them, and remember that the exponential of a predicted mean log is not the mean of the target; for a right-skewed target it sits below it.

## In production

Retail demand shows why the choice is forced. Hyndman and Koehler (2006, "Another look at measures of forecast accuracy") showed that percentage errors are infinite or undefined for series containing zeros and proposed scaling each error by the error of a naive forecast instead. The M5 forecasting competition on Walmart sales (Makridakis, Spiliotis and Assimakopoulos, 2022) adopted a scaled squared error for that reason: item-level daily sales are zero on many days. scikit-learn's `mean_absolute_percentage_error` does not raise on a zero target; it divides by a tiny constant and returns an enormous number, and the function in this repository does the same with $10^{-12}$. Before you agree to a metric, check the target for zeros and for skew, and compute the metric for the predict-the-mean baseline so the model's number has something to stand against.

## Exercises

1. Run the demo: one outlier changes RMSE far more than MAE - by how much?
2. Show numerically that the constant minimising MAE is the median.
3. When would you report MAPE to a business stakeholder, and when would it mislead?
