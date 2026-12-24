---
title: Filter Methods
order: 1
summary: Rank features by a statistic computed independently of any model - variance, correlation, ANOVA F, chi-square and mutual information.
level: intermediate
minutes: 35
why: Filters are fast, model-agnostic first passes that remove constant, redundant and irrelevant columns before expensive modelling - essential when you start with thousands of features (text, genomics, sensors).
background: The statistics are classic (Pearson, Fisher, Shannon's information theory, 1948); using them for selection became standard practice in text classification in the 1990s.
use_cases:
  - Removing constant / near-constant columns
  - Dropping one of each pair of highly correlated features
  - Keeping the top-k words for a text classifier (χ²)
  - Quick relevance ranking on a new dataset
where_used:
  - 04-spam-detector
  - 02-titanic-survival
code:
  - mlscratch/feature_selection.py:VarianceThreshold
  - mlscratch/feature_selection.py:correlation_filter
  - mlscratch/feature_selection.py:f_classif
  - mlscratch/feature_selection.py:chi2
  - mlscratch/feature_selection.py:mutual_info_classif
demo: demo.py
pros:
  - Very fast, scales to huge feature counts
  - Independent of the model
cons:
  - Scores each feature alone - misses interactions (XOR features look useless individually)
  - Must be computed on training data only
workflow: |
  flowchart LR
    A[All features] --> B[Variance threshold]
    B --> C[Correlation filter: drop redundant]
    C --> D[Score vs target: F / χ² / MI]
    D --> E[Keep top-k on TRAIN folds]
---

Datasets from text, genomics and sensors arrive with thousands of columns, most of which are constant, duplicated or unrelated to the target. Training on all of them costs time, and with few rows it costs accuracy, because every useless column is another chance to fit noise. A **filter method** scores each feature with a statistic computed from the data alone, without training any model, and keeps the best. Filters run in seconds on problems where a model-based search would take hours. Their weakness is built into the definition: a score for one feature at a time cannot see what features do together.

## The statistics

Two filters need no target at all. The **variance threshold** drops a feature whose variance is at most $\tau$, since a column that never changes cannot separate anything; the demo's `constant` column, 7.0 in every row, has variance 0 and is removed. The **correlation filter** looks at pairs: when the absolute Pearson correlation $|r(x_i, x_j)|$ exceeds a threshold such as 0.9, the two columns carry nearly the same information, and `correlation_filter` in `mlscratch/feature_selection.py` keeps the earlier column and drops the later one. In the demo that removes `copy_of_inf0`, a copy of feature 0 scaled by 0.98 with a little noise added.

The other three score a feature against the target $y$, and each asks a different question. The **ANOVA F statistic** applies to a numeric feature and a categorical target. It asks whether the class means differ by more than the spread within classes would explain:

$$
F_j = \frac{\sum_k n_k(\bar x_{jk} - \bar x_j)^2/(K-1)}{\sum_k\sum_{i\in k}(x_{ij}-\bar x_{jk})^2/(n-K)}
$$

Here $K$ is the number of classes, $n_k$ the number of rows in class $k$, $\bar x_{jk}$ the mean of feature $j$ in class $k$ and $\bar x_j$ its overall mean. The numerator is the variance between class means and the denominator the variance within classes, so a large $F$ means well-separated classes. It only detects a shift in means: a feature whose classes share a mean and differ in spread scores near 1.

The **chi-square statistic** applies to non-negative counts, such as word counts, and a categorical target. It compares the observed total of feature $j$ in class $k$, $O_{jk}$, with the total $E_{jk}$ expected if the feature were independent of the class, which is the feature's overall total times the class's share of the rows: $\chi^2_j = \sum_k (O_{jk}-E_{jk})^2/E_{jk}$. It is the standard way to choose words for a text classifier. **Mutual information** measures how much knowing $x$ reduces uncertainty about $y$:

$$
I(X;Y) = \sum_{x,y} p(x,y)\log\frac{p(x,y)}{p(x)\,p(y)} \;\ge 0, \quad = 0 \iff \text{independent}
$$

It is zero only under independence, so it detects any dependence, linear or not, where $F$ detects only mean shifts. The cost is estimation: $p(x, y)$ must be estimated for a continuous $x$, and `mutual_info_classif` in this repository does it by cutting $x$ into 10 quantile bins, which makes the score noisy on small samples.

## Worked example: three scores by hand

**F statistic.** A feature takes the values $(1, 2, 3)$ in class 0 and $(5, 6, 7)$ in class 1. The class means are 2 and 6 and the overall mean is 4. Between classes: $3(2-4)^2 + 3(6-4)^2 = 24$, divided by $K - 1 = 1$, gives 24. Within classes: $(1 + 0 + 1) + (1 + 0 + 1) = 4$, divided by $n - K = 4$, gives 1. So $F = 24$. Shuffle the same six values into $(1, 5, 3)$ and $(2, 6, 4)$ and the class means become 3 and 4, and $F$ falls to 0.375.

**Chi-square.** Spam is 40% of a corpus. The word "free" occurs 50 times in total, 40 times in spam and 10 in other mail. Independence predicts $0.4 \times 50 = 20$ and $0.6 \times 50 = 30$. Then $\chi^2 = (40-20)^2/20 + (10-30)^2/30 = 20 + 13.3 = 33.3$. A word split 21 to 29 would score 0.08.

**Mutual information.** For a binary feature and a balanced binary target, a feature that equals the label has $I = \ln 2 = 0.693$ nats, the full uncertainty of a fair coin. A feature that agrees with the label in 80% of rows has $I = 0.193$ nats, and an independent one has 0. The demo's table shows all three scores agreeing on its data: the informative features score $F$ of 959, 438 and 219, and the best noise feature scores 4.3.

## The blind spot: interactions

Every score above looks at one feature and the target, a **univariate** view. In an XOR problem, $y = 1$ exactly when one of $x_1, x_2$ is positive and the other is not. For any fixed value of $x_1$, the label is 1 half the time, so $x_1$ alone is independent of $y$, and the same holds for $x_2$. Together they determine $y$ with no error. The demo builds this case and prints $F$ scores of 0.24 and 0.06 for the two XOR features against 0.44 for a pure noise column, and mutual information of 0.004 and 0.011 against 0.004. A filter would discard the only two features that matter.

The opposite failure is redundancy. A filter ranks by individual score, so ten near-copies of the best feature occupy the top ten places and push out a weaker feature that would have added new information. The correlation filter removes exact near-duplicates, but features correlated at 0.7 pass under a 0.9 threshold and still overlap heavily. Wrapper and embedded methods, in the next lesson, evaluate features together and handle both cases, at the cost of training models.

## What it costs and where it breaks

Scoring $d$ features on $n$ rows with $F$ or chi-square takes $O(nd)$ time and one pass over the data, which is why filters scale to millions of columns. The correlation filter is the exception: it needs the full $d \times d$ correlation matrix, which is $O(nd^2)$ time and, at 10,000 features, $10^8$ entries or 800 MB in float64.

The statistical cost is multiple comparisons. Under no relationship at all, $F$ still exceeds its 5% critical value, 3.86 for the demo's degrees of freedom, in 5% of features. The demo's `noise5` does exactly that with $F = 4.3$ ($p = 0.039$), and with 7 noise features the chance that at least one passes is $1 - 0.95^7 = 30\%$. With 10,000 noise features, about 500 pass. A threshold on the score, or a top-$k$ with $k$ too generous, lets them in, and the fewer the rows the larger the scores that noise can reach. Thresholds also depend on units: the variance of a length in metres is $10^6$ times its variance in kilometres, so a variance threshold has no meaning across columns with different units.

## What engineers get wrong first

The first and most damaging mistake is selecting features on the whole dataset and then cross-validating the model on the selected columns. The selection has already seen the validation labels, so features that correlate with them by chance are kept, and the cross-validated score rewards the model for using them. Selection is a fitted step and belongs inside each training fold.

The second is using the wrong statistic for the data type: chi-square on standardised features, which contain negative values and make the "expected count" meaningless (the demo shifts each column to start at 0 before calling `chi2`), or $F$ on a feature whose relationship with the class is not a shift in means. The third is reading a filter score as importance to the final model. A score says how a feature relates to the target alone; it says nothing about whether a model that already has the other features needs it.

## In production

Hastie, Tibshirani and Friedman give the standard demonstration of the leak in *The Elements of Statistical Learning* (section 7.10.2): with 50 samples, 5,000 predictors that are pure noise and random labels, choosing the 100 predictors most correlated with the label and then cross-validating a nearest-neighbour classifier reports an error rate of about 3%, where the true error is 50%. A smaller version reproduces in seconds with scikit-learn. On 50 rows of 1,000 noise features, `SelectKBest(f_classif, k=10)` applied before `cross_val_score` gives a mean accuracy of 0.87 over 30 random datasets; the same selector inside a `Pipeline` with the classifier gives 0.51. The only change is where the selector is fitted. Put every selector in the pipeline that is cross-validated, and distrust any result where selection touched the rows used for scoring.

## Exercises

1. Run the demo and check which statistic ranks the informative features highest. Do the three scores agree on the order?
2. Add an XOR pair to the data. Predict how $F$ and mutual information rank it, then check, and add the product $x_1 x_2$ as a third feature and score that.
3. Why must selection happen inside the cross-validation loop? Reproduce the experiment from "In production": select on all rows and then cross-validate, against selecting inside a pipeline, on labels that are pure noise.
