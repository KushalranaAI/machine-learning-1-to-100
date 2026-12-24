---
title: Encoding Categorical Variables
order: 2
summary: One-hot, ordinal, frequency and target encoding - when each is right, the dummy-variable trap, high cardinality, unseen categories and target leakage.
level: beginner
minutes: 35
why: Models need numbers, but "city", "plan" and "colour" are labels. The wrong encoding invents fake orderings (red < green < blue) or leaks the target; the right one can be the biggest single improvement to a model.
background: Dummy (indicator) variables are as old as regression. Target encoding was formalised by Micci-Barreca (2001) and is the core idea behind CatBoost's ordered target statistics.
use_cases:
  - Country, product category, plan type, colour
  - Ordinal levels like education or "low/medium/high"
  - High-cardinality IDs (zip code, merchant) via target or frequency encoding
where_used:
  - 02-titanic-survival
  - 01-house-prices
code:
  - mlscratch/preprocessing.py:OneHotEncoder
  - mlscratch/preprocessing.py:OrdinalEncoder
  - mlscratch/preprocessing.py:TargetEncoder
demo: demo.py
workflow: |
  flowchart TD
    A{Categorical feature} -->|natural order| B[Ordinal encoding with explicit order]
    A -->|no order, few levels| C[One-hot]
    A -->|many levels| D{Target available?}
    D -->|yes| E[Target encoding inside CV folds + smoothing]
    D -->|no| F[Frequency / hashing]
---

A model multiplies, adds and compares numbers, and a column such as `city` or `plan` holds labels. Every way of turning labels into numbers adds an assumption the data never made: an order between cities, an equal distance between plans, or, in the worst case, a copy of the answer. In the demo, one encoding of a column of pure noise gives 0.744 training accuracy and 0.492 test accuracy. This lesson covers the four standard encodings, the assumption each one makes, and how to stop target encoding from leaking the label.

## The encoders

A **categorical feature** takes one of a fixed set of values, its **levels**. It is **nominal** when the levels have no order (colour, city) and **ordinal** when they do (basic < premium < enterprise). The number of distinct levels is the feature's **cardinality**, and it drives the choice: a method that works for 3 colours fails for 40,000 zip codes.

**One-hot encoding** creates one binary column per level and sets exactly one of them to 1 in each row. It assumes nothing about order, which makes it the default for nominal features with up to a few dozen levels. **Ordinal encoding** maps each level to an integer. A linear or distance-based model reads those integers as quantities, so red=0, green=1, blue=2 tells it that blue is twice as far from red as green is. Use it only with an order you state yourself, as the demo does with `categories=[["basic", "premium", "enterprise"], ...]`; left to itself an encoder sorts alphabetically and puts "enterprise" between "basic" and "premium". **Frequency encoding** replaces a level by the share of rows that have it, one column whatever the cardinality. **Target encoding** replaces a level by the mean of the target $y$ over the rows with that level.

| Encoding | Result for `colour ∈ {red, green, blue}` | Good for | Danger |
|----------|------------------------------------------|----------|--------|
| **One-hot** | 3 binary columns | nominal, few levels | many columns for high cardinality |
| **Ordinal** | red=0, green=1, blue=2 | truly ordered levels, trees | fake order for nominal data in linear/distance models |
| **Frequency** | share of rows with that value | high cardinality | different categories with the same frequency collide |
| **Target (mean)** | smoothed mean of $y$ for that value | high cardinality, strong signal | **target leakage** if done on the full data |

## One-hot and the dummy-variable trap

One-hot columns carry a hidden linear dependency. In every row exactly one of the $K$ columns is 1, so the columns sum to a vector of ones, and a model with an intercept already has a column of ones. One column is therefore a linear combination of the others, $X^\top X$ is singular, and the least-squares weights are not unique: add a constant to every one-hot weight, subtract it from the intercept, and every prediction is unchanged. This is the **dummy-variable trap**. The demo builds the matrix $[1 \mid \text{one-hot(plan)}]$ and reports rank 3 for 4 columns.

The fix is to drop one level (`drop_first=True`), which becomes the **reference level**: its effect is absorbed by the intercept and each remaining weight reads as "difference from the reference". Drop a column for unregularised linear models, where you need unique, interpretable coefficients. Keep all $K$ columns for trees, which never invert a matrix, and for Ridge or Lasso, where the penalty already picks one solution and dropping a level would make the result depend on which level you dropped.

The cost of one-hot grows with cardinality. A zip-code column with 10,000 levels becomes 10,000 columns that are 99.99% zeros. Each column is 1 in so few rows that the model has almost no evidence for its weight, and trees waste splits isolating single levels.

## Target encoding with smoothing

Target encoding compresses any number of levels into one column. For level $c$ with $n_c$ rows and mean target $\bar y_c$, the smoothed encoding is

$$
\text{enc}(c) = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}
$$

where $\bar y$ is the global mean of the target and $m \ge 0$ is the **smoothing** strength. The formula is a weighted average of the level's own mean and the global mean, with weights $n_c$ and $m$: it behaves as if every level started with $m$ imaginary rows at the global mean. A level with thousands of rows keeps its own mean, and a level with two rows is pulled most of the way to $\bar y$. Without smoothing ($m = 0$), a level seen once is encoded as its single label.

That last case is the **leak**. If a row's own target contributes to its encoding, the feature contains the answer for that row, and the model learns to trust a column that will not contain the answer at prediction time. The remedy is **out-of-fold encoding**: split the training data into folds and encode each fold with statistics computed from the other folds, so no row sees its own label. Test rows are encoded with statistics from the whole training set.

## Worked example: eight customers

Eight training rows, with `city` and a churn label $y$: Lima has four rows with $y = (1, 1, 0, 1)$, Berlin three rows with $y = (0, 0, 1)$, and Oslo one row with $y = 1$. The global mean is $\bar y = 5/8 = 0.625$. Frequency encoding gives Lima 0.5, Berlin 0.375 and Oslo 0.125. Plain target means are 0.75, 0.333 and 1.0, and the Oslo value shows the problem: its encoding equals its own label.

With smoothing $m = 2$, Lima becomes $(4 \cdot 0.75 + 2 \cdot 0.625)/6 = 0.708$, Berlin $(3 \cdot 0.333 + 1.25)/5 = 0.45$ and Oslo $(1 + 1.25)/3 = 0.75$. Oslo has moved from 1.0 to 0.75, two thirds of the way to the global mean, because its one real row is outweighed two to one by the imaginary ones. Smoothing has reduced the leak and not removed it, since Oslo's own label is still inside the number. Out-of-fold encoding removes it: when the Oslo row is the one being encoded, the other folds contain no Oslo row at all, so it receives the global mean of those folds.

The demo runs the same experiment at scale. It draws 2,000 rows with a random ID from 600 values and a random label, so the feature carries no signal. About 2.3 training rows share each ID, so the unsmoothed mean is dominated by the row's own label: logistic regression reaches 0.744 training accuracy and 0.492 on the test set. The out-of-fold version with $m = 20$ scores 0.514 on training data and 0.492 on test, which is the truth about a noise column.

## Unseen categories and other costs

Levels that were absent from training will appear at prediction time: a new city, a new product code, a typo. Each encoder needs a decided answer, because the default in many libraries is to raise an error in the middle of serving. One-hot with `handle_unknown="ignore"` returns all zeros for that feature, which the model reads as "none of the known levels"; the demo shows this for the unseen city "Tokyo". Target encoding falls back to the global mean $\bar y$. Ordinal encoding reserves a value such as $-1$.

Each encoding also fails in its own way as data changes. Frequency encoding gives two unrelated levels the same number whenever they are equally common, and its values drift when traffic shifts. Target encoding stores a snapshot of $\bar y_c$, so it goes stale when a level's behaviour changes, and it hides interactions: two cities with the same churn rate become indistinguishable even if they churn for different reasons. One-hot keeps levels distinct and pays in width.

## What engineers get wrong first

The most expensive mistake is computing a target encoding on the full dataset before splitting or cross-validating. Validation scores then look excellent, because validation rows were encoded with their own labels, and the model collapses in production.

The second is letting an encoder choose the order for an ordinal feature, or applying integer codes to a nominal feature and feeding them to a linear model or kNN. The third is using `pd.get_dummies` separately on training and serving data: the two frames get different columns whenever their sets of levels differ, and the model receives features in the wrong positions or fails on a shape mismatch. A fitted encoder object remembers the training levels and their column order; a stateless function cannot.

## In production

scikit-learn's `TargetEncoder` builds out-of-fold encoding into the API. Its `fit_transform` splits the training data into 5 folds (`cv=5`) and encodes each fold from the other four, while `fit(X, y).transform(X)` uses the full-data statistics and is meant for test data; the documentation states that the two are not equivalent. On 1,400 rows with 600 random IDs and random labels, the correlation between the encoded column and the label is 0.02 after `fit_transform` and 0.63 after `fit` followed by `transform` on the same rows. CatBoost solves the same problem with ordered target statistics, where each row is encoded from the rows that precede it in a random permutation (Prokhorenkova et al., 2018, who name the failure "target leakage"). In your own pipeline, call `fit_transform` on training data and `transform` on everything else, keep the encoder inside the cross-validation pipeline, and treat any target-encoded feature with a suspiciously high importance as a leak until you have proved otherwise.

## Exercises

1. Run the demo and compare naive with out-of-fold target encoding on the random high-cardinality feature. Predict what happens to the naive training accuracy if the number of distinct IDs falls from 600 to 20, then check.
2. Encode `plan` as ordinal (basic < premium < enterprise) and as one-hot. When could each be better, and for which model family does the choice matter least?
3. What happens to `OneHotEncoder` with 10,000 zip codes? Propose two alternatives and name the assumption each one makes.
