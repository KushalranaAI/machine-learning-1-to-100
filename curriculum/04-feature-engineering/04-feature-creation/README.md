---
title: Feature Creation & Leakage
order: 4
summary: Polynomial and interaction terms, ratios, date/time and cyclical features, group aggregates, domain knowledge - and how to recognise target leakage.
level: intermediate
minutes: 45
why: Models only see the columns you give them. A well-chosen ratio, interaction or aggregate often beats switching to a fancier algorithm - and leakage is the most common reason a model that looked great fails in production.
background: Polynomial regression dates back to Gergonne (1815). Kaggle competitions repeatedly showed that winning solutions owe more to feature engineering (and leak hunting) than to model choice.
use_cases:
  - Price per square metre, debt-to-income ratio, BMI
  - Day of week, hour, holidays, time since last event
  - Customer-level aggregates of transactions
  - Interactions such as area × quality
where_used:
  - 01-house-prices
  - 02-titanic-survival
code:
  - mlscratch/preprocessing.py:PolynomialFeatures
demo: demo.py
cons:
  - Polynomial features grow combinatorially (d features, degree p → C(d+p, p) columns)
  - Every feature must be computable at prediction time with the information available then
workflow: |
  flowchart LR
    A[Domain knowledge] --> B[Ratios & differences]
    C[Dates] --> D[parts + sin/cos cycles + durations]
    E[Transactions] --> F[groupby aggregates]
    G[Numeric features] --> H[interactions / polynomials]
    B & D & F & H --> I{Available at prediction time?}
    I -->|yes| J[Keep & validate with CV]
    I -->|no| K[LEAKAGE - drop it]
---

A model can only use the columns it is given, in the form it is given them. A linear model handed `area` and `quality` cannot discover that quality is worth more in a large house, and no model handed a raw timestamp knows that 23:00 and 00:00 are an hour apart. **Feature creation** computes those columns for it. The same activity produces the most damaging bug in applied ML: a created feature that contains the answer. In the demo one honest product term raises cross-validated $R^2$ from 0.893 to 0.926, and one leaking column raises a churn model from 0.767 to 0.978 accuracy that it can never reach in production.

## Polynomials and interactions

A linear model on $[x_1, x_2]$ predicts $w_0 + w_1x_1 + w_2x_2$, a flat plane: the effect of $x_1$ is the same whatever $x_2$ is. Adding the columns $x_1^2$, $x_1x_2$ and $x_2^2$ lets it fit curves and **interactions**, where the effect of one feature depends on the value of another. The model is still linear in its parameters, since each new column gets one weight, so it is still solved by least squares.

The demo's prices are generated as $900 \cdot \text{area} \cdot (0.6 + 0.08 \cdot \text{quality})$ plus other terms, which expands to $540 \cdot \text{area} + 72 \cdot \text{area} \cdot \text{quality}$. A 100 m² house gains 36,000 when quality rises from 5 to 10 (90,000 to 126,000); a 200 m² house gains 72,000 (180,000 to 252,000). No single weight on `quality` can represent both numbers, and the one column `area * quality` represents them exactly. The number of terms of degree at most $p$ in $d$ features is $\binom{d+p}{p} - 1$: 3 features at degree 2 give the demo's 9 columns, 10 features at degree 3 give 285, and 100 features at degree 2 give 5,150, most of them noise. In the demo all 9 degree-2 terms score 0.9258, no better than the single interaction at 0.9260. Add the terms you can argue for, and regularise with Ridge or Lasso when you add many.

## Domain features

The most valuable features come from asking what an expert in the field would compute before looking at a single model. They fall into four kinds. **Ratios** put a quantity in relation to its natural denominator: price per m², debt-to-income, clicks per visit, fare per person. A tree needs many splits to approximate a ratio of two columns and a linear model cannot represent one at all, so computing it directly hands over something neither model would find. **Differences** measure change or surprise: days between signup and first purchase, temperature minus the seasonal average.

**Counts and flags** summarise several columns or a condition into one number: family members aboard, `has_garage`, `is_weekend`. **Text-derived** features pull structure out of strings, such as the title (Mr, Mrs, Master) inside a passenger name.

## Dates and cycles

A timestamp is useless to most models as a raw number, because it only increases and every prediction-time value lies outside the training range. Extract the parts that repeat: year, month, day of week, hour, a holiday flag, and durations such as `now - last_purchase`. Parts that repeat on a cycle have a second problem. Encoded as 0 to 23, hour 23 and hour 0 are 23 units apart, when they are adjacent on a clock.

The fix places the values on a circle, using two columns:

$$
\text{hour}_{\sin} = \sin\!\left(\frac{2\pi\cdot\text{hour}}{24}\right), \qquad \text{hour}_{\cos} = \cos\!\left(\frac{2\pi\cdot\text{hour}}{24}\right)
$$

Work three hours through it. Hour 0 maps to $(0, 1)$, hour 23 to $(-0.259, 0.966)$ and hour 12 to $(0, -1)$. The distance between hours 23 and 0 is $\sqrt{0.259^2 + 0.034^2} = 0.261$, the same as between hours 0 and 1, and the distance between hours 0 and 12 is 2, the diameter. Both columns are needed: the sine alone gives hours 0 and 12 the same value, 0. The demo applies this to months, where December and January are 11 apart as numbers and 0.518 apart on the circle. With a seasonal price effect in the data, month as a number moves $R^2$ from 0.9260 to 0.9268, and month as sine and cosine moves it to 0.9490.

## Group aggregates

A **group aggregate** describes a row relative to the rows it belongs with: income relative to the city average, a product's price relative to its category median, a customer's spend this month against their own 12-month mean. In pandas this is `df.groupby("city")["income"].transform("mean")`, which returns one value per original row. For transaction data, with one row per event and one prediction per customer, aggregates are how events become features at all.

Aggregates are also where leakage enters quietly, in two ways. An aggregate of the target, such as the mean churn rate per city, is target encoding and needs the out-of-fold treatment from the encoding lesson. An aggregate over time must use only rows from before the moment of prediction: "average basket over the customer's whole history" computed on a full export includes purchases made after the event you are predicting.

## Target leakage

A feature **leaks** when it carries information that will not exist at the moment you predict, or that is derived from the target. The model learns to rely on it, validation rewards the model for doing so, and the feature is missing or meaningless in production. The demo's `refund_issued` is the standard case: a refund is recorded after a customer churns, 90% of churners have one and no one else does, so the column is nearly a copy of the label. Accuracy becomes $1 - 0.2 \cdot 0.1 = 0.98$ in theory and 0.978 in the run.

Leaks come from a short list of sources, and each has a check. A column recorded after the outcome fails the question "at what time is this value written, and is that before the prediction?". Statistics fitted on train and test together (scaling, imputation, encodings, feature selection) are caught by putting every fitted step inside the cross-validation pipeline. A random split on time-ordered data trains on the future; split by time. The same entity on both sides of the split, such as one patient with several scans, lets the model recognise the patient instead of the disease; split by group. The symptoms are a validation score that looks too good, one feature with a dominant importance, and a large drop after deployment.

## What it costs and where it breaks

Each created feature is code that must run identically in training and serving. A ratio computed in a notebook with pandas and reimplemented in a service in another language is two definitions that drift apart, and a difference in how they handle a zero denominator or a missing value produces **training-serving skew**: the model is correct and its inputs are not. Ratios also create their own outliers, since a denominator near zero turns an ordinary row into a value of millions.

Every added column is another chance to fit noise, so with $n$ rows fixed, a model with 5,150 polynomial terms needs far stronger regularisation than one with 100 raw features. Trees and neural networks learn interactions on their own, so explicit products help them less than they help a linear model; ratios, aggregates and date parts still help.

## What engineers get wrong first

The first mistake is judging a feature by its importance instead of by where its values come from. A new feature that tops the importance chart feels like a success, and it is the single strongest sign of a leak. Before celebrating, write down when each of its inputs becomes known.

The second is computing aggregates on the full table before splitting, which leaks both across the split and across time. The third is adding hundreds of generated features at once, so that when the score jumps you cannot tell which column is leaking. Add features one hypothesis at a time and keep the cross-validated score for each.

## In production

Kaufman, Rosset and Perlich, "Leakage in Data Mining: Formulation, Detection, and Avoidance" (KDD 2011), document the case that made the term standard. In the KDD Cup 2008 breast-cancer detection task, the patient ID turned out to be strongly predictive of malignancy, because the records had been assembled from sources with different proportions of sick patients and the IDs kept a trace of the source. The rule to take from the paper: a feature is legitimate only if its value is available, for that row, at the time the prediction is made. In practice, give every feature a timestamp of availability, build training rows as the data looked at prediction time, split by time or by entity when rows are related, and treat a result that looks too good as a bug report.

## Exercises

1. Run the demo. Which created feature helps the most, and why do all degree-2 terms together not beat the single interaction?
2. Encode month as 1 to 12 and as sine and cosine, and plot both encodings. Which keeps December next to January? Compute the distance between June and December in each.
3. Find the leak in the demo's "too good to be true" feature and explain it. Then lower the refund probability from 0.9 to 0.3 and predict the leaky model's accuracy before you run it.
