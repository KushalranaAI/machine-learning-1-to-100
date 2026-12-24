---
title: Outlier Detection & Treatment
order: 3
summary: Find unusual values with z-scores, the IQR rule, MAD, Mahalanobis distance and Isolation Forest - then decide whether to fix, cap, transform, keep or remove them.
level: intermediate
minutes: 40
why: A few extreme values can drag a regression line, inflate a standard deviation and dominate a squared-error loss. But outliers are also sometimes the most important data (fraud, failures) - handling them is a judgement call you must make deliberately.
background: Tukey introduced box-plot fences in 1977. Robust statistics (Huber, Hampel, 1960s-70s) studied estimators that resist outliers. Isolation Forest (Liu, Ting & Zhou, 2008) brought tree-based anomaly detection.
use_cases:
  - Catching data-entry errors (age 999, negative prices)
  - Protecting regression models from extreme points
  - Fraud and fault detection (where the outliers ARE the target)
where_used:
  - 01-house-prices
  - 03-customer-segmentation
code:
  - mlscratch/anomaly.py:iqr_outliers
  - mlscratch/anomaly.py:mahalanobis
  - mlscratch/anomaly.py:IsolationForest
demo: demo.py
widgets:
  - outliers
workflow: |
  flowchart TD
    A[Detect: plot + rules] --> B{Why is it extreme?}
    B -->|impossible value / typo| C[Fix or set to NaN]
    B -->|real but extreme| D{Does the model care?}
    D -->|squared loss, linear model| E[Cap / winsorise or log-transform]
    D -->|trees, robust loss| F[Keep]
    B -->|the thing we want to find| G[Keep - anomaly detection problem]
---

A handful of extreme values can set a mean, a standard deviation and a regression slope. In this lesson's income column, four values out of 600 raise the standard deviation from about 30,000 to 240,000. The work has two parts that are often confused: detecting which values are extreme, which is arithmetic, and deciding what an extreme value means, which is not.

## Univariate rules

The **z-score** $z_i = \frac{x_i - \bar x}{s}$ measures distance from the mean in standard deviations, and the usual rule flags $|z| > 3$, which for normal data is 0.27% of points. Its weakness is that $\bar x$ and $s$ are computed from the same data, outliers included. Each outlier inflates $s$, which shrinks every z-score, so a group of outliers can hide itself and everything smaller. This is **masking**. On the income column the z-rule flags 4 values, the four above 1.9 million. With those four removed, $s$ falls from 240,173 to 30,058 and the same rule would flag 12 more.

Robust rules use statistics that extreme values cannot move. **Tukey's fences** flag $x < Q_1 - k \cdot IQR$ or $x > Q_3 + k \cdot IQR$, where the **interquartile range** is $IQR = Q_3 - Q_1$ and $k$ is usually 1.5 (3 for "extreme"). Quartiles depend on ranks, so almost a quarter of the data can be arbitrarily large without shifting them. For normal data, $k = 1.5$ places the fences at $\pm 2.7$ standard deviations and flags 0.70% of points. The **modified z-score** replaces the mean with the median and $s$ with the **median absolute deviation**, $\text{MAD} = \text{median}(|x_i - \text{median}|)$:

$$
M_i = 0.6745\,\frac{x_i - \text{median}}{\text{MAD}}, \qquad \text{flag } |M_i| > 3.5
$$

The constant 0.6745 is the 75th percentile of the standard normal distribution. It rescales the MAD so that $M$ reads on the same scale as $z$ for normal data; the 3.5 cut-off is the recommendation of Iglewicz and Hoaglin (1993). On the 600 incomes the demo counts 4 flags for the z-score, 30 for the IQR rule (everything above 118,412), 7 for $k = 3$, 19 for the modified z-score and 8 for the IQR rule applied to $\log(\text{income})$. The spread from 4 to 30 is not noise. It is the open question of whether a long right tail is an anomaly.

## Worked example: ten values and one outlier

Take the values $10, 11, 12, \dots, 18$ and add $100$. The mean is 22.6 and the sample standard deviation is 27.32, so the z-score of 100 is $(100 - 22.6)/27.32 = 2.83$. The rule $|z| > 3$ does not flag it. Nothing could have been flagged: in a sample of $n$ values no z-score can exceed $(n-1)/\sqrt{n}$, which is 2.85 for $n = 10$, because the outlier itself enters $s$. The z-rule with a threshold of 3 is blind in any sample of 10 or fewer.

The robust rules see it. With NumPy's default quantiles, $Q_1 = 12.25$ and $Q_3 = 16.75$, so $IQR = 4.5$ and the fences are $12.25 - 6.75 = 5.5$ and $16.75 + 6.75 = 23.5$; 100 lies far outside. The median is 14.5, the absolute deviations from it have a median of 2.5, and the modified z-score is $0.6745 \times 85.5 / 2.5 = 23.1$, against a threshold of 3.5. Replace 100 with 1,000,000 and the fences and the MAD do not change at all, while the z-score stays below 2.85.

## Multivariate outliers

A value can be ordinary in every column and impossible in combination. A height of 1.95 m is plausible and a weight of 40 kg is plausible; the pair is suspicious, and no univariate rule can see it because each coordinate is inside its own range. The **Mahalanobis distance** measures how far a point lies from the centre $\mu$ in units of the data's own covariance $\Sigma$:

$$
D_M(x) = \sqrt{(x-\mu)^\top \Sigma^{-1} (x-\mu)}
$$

It equals the Euclidean distance after the data has been rotated and rescaled so that the features are uncorrelated with unit variance, which is why a point off the trend of two correlated features scores high. Under a multivariate Gaussian, $D_M^2$ follows a $\chi^2_d$ distribution with $d$ the number of features. For $d = 2$ the 97.5% quantile is 7.38, so the rule flags $D_M > 2.72$. The demo's five largest distances on (height, log income) are 3.43, 5.96, 6.48, 6.75 and 7.15.

The method inherits the z-score's flaw: $\mu$ and $\Sigma$ are estimated from the contaminated data, so masking returns. It also needs $\Sigma$ to be invertible, which fails for collinear features or fewer rows than columns, and it assumes an elliptical cloud, which is why the demo takes the log of income first. **Isolation Forest** (Liu, Ting and Zhou, 2008; Part 10) makes no distribution assumption: it splits the data at random and scores a point by how few splits isolate it. Its `contamination` parameter is the fraction to flag. The demo sets 0.02 and gets 12 of 600 points, because the parameter fixes the count. The model ranks; you choose the cut.

## What to do with them

Detection produces a list, and the action depends on the cause. An impossible value such as an age of 999 is an error: set it to `NaN` and impute it. Do not clip it, because clipping 999 to 110 keeps a false value in the table. A unit mistake is repaired, not removed. A real but extreme value is a modelling question. Squared loss gives a residual ten times larger a hundred times the weight, so a linear regression bends toward extremes. A tree splits on the order of values, so stretching the largest income changes nothing in its splits.

Real extremes have two repairs. **Winsorising** clips values at chosen percentiles, commonly the 1st and 99th, which keeps the row and its rank and discards its magnitude. A log transform keeps the order and compresses the tail. The demo regresses monthly visits on income in thousands: the raw slope is $-0.00015$, and after winsorising 12 of 555 rows it is $-0.00354$, 24 times larger. Neither differs from zero ($p = 0.72$ and $0.27$), which is correct, since the generator draws visits independently of income. The lesson is the sensitivity: a coefficient that moves by a factor of 24 when 2% of rows are clipped was being set by those rows.

| Situation | Action |
|-----------|--------|
| Impossible value (age 999, negative price) | error: set to NaN and impute |
| Unit or format mistake | fix it (inches to cm) |
| Real but extreme, model uses squared loss | **winsorise** (cap at the 1st/99th percentile) or **log-transform** |
| Real and extreme, tree-based model | usually keep: trees split on order, not distance |
| The outliers are what you are looking for | keep them: it is an anomaly-detection problem |

## What it costs and where it breaks

Every rule flags a fixed share of clean data. On normal data the IQR rule marks 0.7%, which is 7,000 rows in a million with nothing wrong in any of them. On skewed data the share is far higher: the IQR rule flags 30 of 600 incomes, 5%, and on the log scale only 8, two of them low. The number of flags therefore says more about the shape of the distribution than about data quality. Transform a skewed column first and test for outliers on the transformed scale.

Treatment has a price as well. Deleting or capping extremes reduces the variance, so later standard errors are too small. Caps are parameters: compute them on the training set, store them and apply the same numbers to validation data and to production, where every future value beyond the cap is clipped and the model can no longer distinguish large from very large. When the extremes are the event you want to predict, such as fraud or equipment failure, removing them deletes the positive class.

## What engineers get wrong first

The first mistake is applying a rule in a loop until nothing is flagged. Each pass of IQR trimming narrows the fences, so the next pass finds new "outliers" in what was the ordinary tail, and a skewed column can lose a large share of its rows this way. Run a rule once, look at what it flagged, and decide per cause.

The second is cleaning the wrong side of the evaluation. Removing extreme rows from the test set, or extreme values from the target, improves the reported error and nothing else, because production will send those rows anyway. The third is pooling groups with different scales: an income that is ordinary in one city can be extreme in another, and a rule computed over the pooled column flags most of the high-income group. Compute the statistics within the group when groups differ.

## In production

Scaling is where outliers do the most routine damage. `StandardScaler` subtracts the mean and divides by the standard deviation, and on this income column both are set by four rows: after standardising, the other 596 incomes all fall between $-0.26$ and $0.57$, a band less than one unit wide, while the four extremes sit at 7.6 and above. scikit-learn's `RobustScaler` exists for this case; its documentation describes it as removing the median and scaling by the quantile range, the IQR by default. `HuberRegressor` addresses the loss instead: it is quadratic for small residuals and linear for large ones, with the switch at `epsilon=1.35` by default. For a feature with real extremes, use a log transform or `RobustScaler` inside the pipeline. Do not delete rows to make a scaler behave.

## Exercises

1. In the interactive visual, inject 30 outliers and observe the masking effect on the z-score rule. How many of the 30 does it still flag?
2. Run the demo and compare a linear regression slope with and without winsorising. Then repeat with caps at the 5th and 95th percentiles and predict the direction of the change first.
3. Compute Mahalanobis distances on (height, weight) and list the top 5 suspicious people. Which of them would a univariate rule have missed?
