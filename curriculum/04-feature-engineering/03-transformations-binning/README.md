---
title: Transformations & Binning
order: 3
summary: Log, square-root, Box-Cox/Yeo-Johnson and target transforms; equal-width and quantile binning; when non-linear transforms help a linear model.
level: intermediate
minutes: 35
why: Linear models assume straight-line relationships and roughly symmetric errors. A log turns a multiplicative effect into an additive one, binning captures thresholds, and transforming a skewed target often cuts error dramatically.
background: Box and Cox proposed their power transform in 1964; Yeo and Johnson extended it to negative values in 2000.
use_cases:
  - Log of prices, incomes, counts and populations
  - Age groups, income brackets for interpretable models
  - Log-transforming a skewed regression target (house prices)
where_used:
  - 01-house-prices
  - 03-customer-segmentation
code:
  - mlscratch/preprocessing.py:PowerTransformer
  - mlscratch/preprocessing.py:KBinsDiscretizer
demo: demo.py
workflow: |
  flowchart LR
    A[Skewed feature / curved relation] --> B{Shape?}
    B -->|multiplicative, right-skew| C[log1p]
    B -->|counts| D[sqrt]
    B -->|unknown skew| E[Yeo-Johnson, λ by MLE]
    B -->|thresholds / steps| F[Quantile bins → one-hot]
    C & D & E & F --> G[Linear model fits better]
---

A linear model can only draw a straight line through a feature and assumes its errors have the same size everywhere. Prices, incomes and counts violate both: effects multiply instead of adding, a few huge values pull the fit, and errors grow with the prediction. A **transformation** rewrites a column, or the target, so that the relationship becomes straight and the spread constant; **binning** replaces a number by the interval it falls in so that a linear model can fit steps. In the demo a straight line through a step-shaped effect explains 0.0% of the variance, and the same model on binned input explains 74.1%.

## Monotone transforms

A **monotone transform** is a function that preserves order: if $a < b$ before, then $f(a) < f(b)$ after. It changes the spacing between values and leaves their ranking alone, which is why it matters to models that use spacing (linear models, kNN, neural networks) and is invisible to trees, which only use ranking. The **log** compresses large values the most: 10, 100 and 1,000 become 1, 2 and 3 on a base-10 scale, so equal ratios turn into equal steps. `log1p` computes $\log(1+x)$, which is defined at $x = 0$. The **square root** is milder and is the standard choice for counts, because a Poisson count with mean $\mu$ has variance $\mu$, and its square root has variance close to $1/4$ for any mean above about 5.

The log matters most because of what it does to products. If $\text{price} = a \cdot \text{area}^{b} \cdot e^{\varepsilon}$, where $\varepsilon$ is noise, then taking logs of both sides gives $\log \text{price} = \log a + b \log \text{area} + \varepsilon$. That is a straight line in the logs, with slope $b$, intercept $\log a$ and noise that is added instead of multiplied, so it has the same size for small and large houses. The slope has a direct reading: a 1% increase in area goes with a $b$% increase in price.

| Transform | Formula | Effect |
|-----------|---------|--------|
| log | $\log(1+x)$ | compresses large values; multiplicative → additive |
| square root | $\sqrt{x}$ | milder; stabilises variance of counts (Poisson) |
| reciprocal | $1/x$ | very strong; reverses order |
| Box-Cox ($x>0$) | $\frac{x^\lambda - 1}{\lambda}$ (log when $\lambda=0$) | λ chosen to make data most Gaussian |
| Yeo-Johnson | Box-Cox extended to $x \le 0$ | works for any real values |

## Worked example: a power law by hand

Take three houses that lie exactly on $\text{price} = 300 \cdot \text{area}^{1.2}$: areas of 50, 100 and 200 m² cost 32,801, 75,357 and 173,124. Each doubling of area multiplies the price by $2^{1.2} = 2.297$, so the points curve upward. A straight line through the first and last point predicts $32{,}801 + 50 \cdot (173{,}124 - 32{,}801)/150 = 79{,}575$ for the middle house, 5.6% too high.

Now take natural logs. The areas become 3.912, 4.605 and 5.298, equally spaced by $\ln 2 = 0.693$. The prices become 10.398, 11.230 and 12.062, equally spaced by 0.832. The slope is $0.832/0.693 = 1.2$, the exponent $b$, and the intercept is $10.398 - 1.2 \cdot 3.912 = 5.704 = \ln 300$, so $a = e^{5.704} = 300$. The demo does the same on 800 noisy houses and recovers $b = 1.201$.

## Transforming the target

For a right-skewed target such as price, fit the model on $z = \log(1+y)$ and predict $\exp(\hat z) - 1$. The loss changes meaning when you do this. A difference in logs is a ratio: $\log 120{,}000 - \log 100{,}000 = 0.182$ for a 20% error, and $\log 2{,}020{,}000 - \log 2{,}000{,}000 = 0.010$ for a 1% error, although both are off by \$20,000. Squared error on the log scale therefore measures relative error, which is usually what a pricing or forecasting problem cares about. Kaggle's House Prices competition scores exactly this: the RMSE between the log of the predicted and the log of the observed sale price.

On the price scale the log model's test $R^2$ is 0.781 against 0.782 for the raw model, no better, because $R^2$ is dominated by the expensive houses that the raw model was trained to favour. The mean relative error falls from 23.1% to 19.5%. Transforming the target changes which errors the model works to reduce; whether that is an improvement depends on the metric you are judged by.

## Choosing λ by maximum likelihood

When you do not know which power fits, a **power transform** estimates it. Box-Cox defines $x^{(\lambda)} = (x^\lambda - 1)/\lambda$ for $x > 0$, which is the identity up to a shift at $\lambda = 1$, the square root up to a shift and a factor of 2 at $\lambda = 0.5$, and tends to $\log x$ as $\lambda \to 0$. Yeo-Johnson applies the same formula to $x + 1$ for $x \ge 0$ and a mirrored version with exponent $2 - \lambda$ for $x < 0$, so it accepts any real value. Both choose the $\lambda$ that maximises the Gaussian log-likelihood of the transformed data:

$$
\ell(\lambda) = -\frac{n}{2}\log\hat\sigma^2(\lambda) + (\lambda - 1)\sum_i \operatorname{sign}(x_i)\log(1+|x_i|)
$$

The first term rewards a small variance $\hat\sigma^2(\lambda)$ after the transform. Alone it would always win by shrinking everything to a point, so the second term, the log-Jacobian of the transform, charges for the compression. `PowerTransformer.fit` in `mlscratch/preprocessing.py` evaluates $\ell$ on a grid of 241 values of $\lambda$ from $-2$ to $4$ and keeps the best. For the demo's prices it returns $\lambda = 0.475$, between a log and no transform at all, which is a reminder that the estimate describes the marginal shape of one column and knows nothing about its relationship with the target.

## Binning (discretisation)

**Binning** cuts a numeric feature into intervals and replaces each value by its interval's index. One-hot encode the index and a linear model gets one free weight per bin, so it can fit any step-shaped relationship: the demo's risk is 3.0 below age 25, 1.0 from 25 to 60 and 2.0 above, a shape with no linear trend at all. The edges can be placed three ways. **Equal-width** bins split the range into intervals of the same size. **Equal-frequency** (quantile) bins put about the same number of samples in each. **Domain** bins use edges that mean something, such as tax brackets or legal ages.

The difference shows on the incomes $(20, 25, 30, 35, 40, 45, 50, 1000)$ with 4 bins. Equal-width edges are 20, 265, 510, 755 and 1000: seven values land in the first bin, one in the last, and two bins are empty, so a single outlier has destroyed the feature. Quantile edges are 20, 28.75, 37.5, 46.25 and 1000, and every bin holds two values. Use quantile bins unless the edges come from the domain.

## What it costs and where it breaks

Every transform here discards or distorts something. The log is undefined for negative values and `log1p` only moves the problem to $-1$; applying it to a column with refunds or temperatures produces `nan`. Binning throws away all variation inside a bin and makes two values on either side of an edge look as different as two values a whole bin apart. The demo's 8 quantile bins are each about 8 years wide and their edges do not coincide with 25 and 60, so two bins mix two risk levels: the noise alone caps $R^2$ near 0.84, and the misplaced edges cost the rest of the way down to 0.741. Trees find their own cut points from the data, so binning before a tree model removes information and adds nothing.

Back-transforming a prediction introduces a bias that is not visible in log-scale metrics. A model trained on $\log y$ predicts the mean of $\log y$, and the exponential of a mean of logs is the geometric mean of $y$, which for log-normal noise is the median, not the mean. For log-normal noise with standard deviation $\sigma$ the mean is larger by the factor $e^{\sigma^2/2}$; with the demo's $\sigma = 0.25$ that is 1.032, so the sum of predicted prices falls about 3% short of the sum of actual prices. The correction is to multiply by an estimate of that factor, such as the mean of the exponentiated residuals (Duan's smearing estimator, 1983).

## What engineers get wrong first

The first mistake is evaluating on the wrong scale. A model trained and scored on log prices reports an RMSE of 0.15 that cannot be compared with a model scored in dollars. Transform predictions back before computing any metric you will report, and compare models on one scale. A related slip is forgetting the inverse at serving time and returning $\hat z = 12.1$ as a price.

The second is fitting the transform on all the data. The $\lambda$ of a power transform and the quantile edges of a binner are learned parameters, the same as a scaler's mean, and they belong inside the training fold.

## In production

scikit-learn packages the target transform so that the inverse cannot be forgotten. `TransformedTargetRegressor(regressor=..., func=np.log1p, inverse_func=np.expm1)` applies `func` to $y$ inside `fit`, trains the regressor on the result, and applies `inverse_func` inside `predict`, so every metric and every caller sees predictions on the original scale. Its `PowerTransformer` defaults to `method="yeo-johnson"` with `standardize=True`, and `KBinsDiscretizer` defaults to `strategy="quantile"` with one-hot output. None of them corrects the retransformation bias: `predict` returns $\exp(\hat z) - 1$, an estimate of the median. Wrap the target transform in `TransformedTargetRegressor` and put feature transforms in the pipeline. If the predictions will be summed into a total, compare the sum of predictions with the sum of actuals on a validation set and apply a smearing correction when they disagree.

## Exercises

1. Run the demo and compare the linear model on the raw and on the log-transformed target. Explain why $R^2$ is unchanged while the mean relative error falls.
2. Plot the transformed income for $\lambda = 0$, $\lambda = 0.5$ and the fitted $\lambda$. Which is closest to symmetric?
3. Bin age into quantiles and plot the churn rate per bin. Then move the demo's bin count from 8 to 3 and to 30, and predict the $R^2$ of the binned model each time before you run it.
