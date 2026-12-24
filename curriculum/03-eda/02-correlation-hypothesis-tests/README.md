---
title: Correlation & Hypothesis Testing
order: 2
summary: Pearson, Spearman and Cramér's V; t-tests, ANOVA and chi-square tests computed from their formulas; correlation vs causation and Simpson's paradox.
level: intermediate
minutes: 45
why: EDA produces many apparent patterns. Correlation measures and statistical tests tell you which relationships are strong and which differences are real rather than noise - and filter-based feature selection (Part 5) is built directly on these statistics.
background: Pearson's correlation (1896), Student's t-test (Gosset at the Guinness brewery, 1908), Fisher's ANOVA (1918) and Pearson's chi-square test (1900) are the workhorses of applied statistics.
use_cases:
  - Ranking features by their association with the target
  - Checking whether two groups (A/B test) really differ
  - Finding redundant features
  - Testing independence of two categorical variables
where_used:
  - 02-titanic-survival
code:
  - mlscratch/feature_selection.py:f_classif
  - mlscratch/feature_selection.py:chi2
demo: demo.py
workflow: |
  flowchart TD
    A{Variable types?} -->|numeric-numeric| B[Pearson linear / Spearman monotonic]
    A -->|numeric-categorical| C[t-test 2 groups / ANOVA k groups]
    A -->|categorical-categorical| D[chi-square test, Cramér's V]
    B & C & D --> E[effect size + p-value]
    E --> F[Correlation ≠ causation: check confounders]
---

Exploration produces patterns faster than you can check them: this feature looks higher for churners, those two columns seem to move together. Some are real and some are what random data looks like in a sample of 600 rows. A correlation coefficient states the strength of a relationship as one number, and a hypothesis test states how often chance alone would produce a pattern at least that strong. Neither says the relationship is causal, and both rest on assumptions that fail without an error message.

## Correlation coefficients

**Pearson's $r$** measures linear association between two numeric variables. It is the covariance divided by both standard deviations, so it lies between $-1$ and $1$, and $r^2$ is the share of the variance of one variable that a straight line in the other explains. It sees only the linear part: $y = x^2$ on symmetric $x$ has $r = 0$ although $y$ is a function of $x$. It is also built from sums, so one point can create it. Fifty independent pairs with $r = -0.11$ reach $r = 0.88$ when the single point $(20, 20)$ is added.

**Spearman's $\rho$** is Pearson's $r$ computed on the ranks of the values. It measures monotonic association, any relationship that only rises or only falls, and because ranks are bounded an outlier has limited pull: in the example above $\rho$ stays at 0.01. **Cramér's $V$** handles two categorical variables by rescaling the chi-square statistic, defined below, to the range 0 to 1 for a table with $r$ rows and $c$ columns.

$$
r = \frac{\sum (x_i-\bar x)(y_i - \bar y)}{\sqrt{\sum(x_i-\bar x)^2}\sqrt{\sum(y_i-\bar y)^2}}, \qquad
V = \sqrt{\frac{\chi^2/n}{\min(r-1,\,c-1)}}
$$

The demo runs the first two on three relationships. For a noisy line, both give 0.964. For $y = e^x$, which is monotone and not linear, Pearson gives 0.828 and Spearman 0.951. For $y = x^2$ they give 0.098 and 0.167: neither detects a relationship that goes down and then up. Mutual information (Part 5) does.

## Hypothesis testing in one picture

A test starts from a **null hypothesis** $H_0$ that there is no effect: two means are equal, or two variables are independent. A **test statistic** reduces the data to one number that grows as the data disagree with $H_0$. The **p-value** is the probability, computed under the assumption that $H_0$ is true, of a statistic at least as extreme as the one observed. If $p$ falls below a threshold $\alpha$ chosen in advance, commonly 0.05, you reject $H_0$. The threshold is the false-positive rate you accept: when the null is true, one test in twenty rejects it anyway.

The p-value is not the probability that $H_0$ is true, and it is not the size of the effect. It combines effect size with sample size, so with enough data any nonzero difference becomes significant. A correlation of $r = 0.003$ on a million rows has $p = 0.003$ and explains 0.0009% of the variance. Report an **effect size** next to every p-value: the difference in means in real units, $r$ or $V$.

### Welch's t-test (two group means)

$$
t = \frac{\bar x_1 - \bar x_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}
$$

The numerator is the difference between the two sample means and the denominator is its standard error. Welch's form does not assume equal variances, which makes it the default choice over Student's version. The demo compares petal length for versicolor (mean 4.26 cm) and virginica (5.55 cm) and gets $t = -12.60$, the same value as `scipy.stats.ttest_ind(..., equal_var=False)`, with $p \approx 5 \times 10^{-22}$.

### One-way ANOVA (k group means)

$$
F = \frac{\text{between-group variance}}{\text{within-group variance}} = \frac{\sum_k n_k(\bar x_k - \bar x)^2/(K-1)}{\sum_k\sum_{i\in k}(x_i-\bar x_k)^2/(n-K)}
$$

With $K$ groups and $n$ samples, $F$ is close to 1 when all group means are equal and grows when they differ. For sepal width across the three iris species the demo gets $F = 49.16$ and $p = 4.5 \times 10^{-17}$. A significant $F$ says that at least one group differs, not which one.

### Chi-square test of independence (two categorical variables)

$$
\chi^2 = \sum_{cells} \frac{(O - E)^2}{E}, \qquad E_{ij} = \frac{\text{row}_i \cdot \text{col}_j}{n}
$$

$O$ is the observed count in a cell and $E$ the count expected if rows and columns were independent. The statistic has $(r-1)(c-1)$ degrees of freedom.

## Worked example: a chi-square test by hand

Does churn depend on the plan? Of 100 basic customers, 30 churned and 70 stayed. Of 100 premium customers, 20 churned and 80 stayed. The column totals are 50 churned and 150 stayed out of $n = 200$, so under independence every plan expects $100 \times 50/200 = 25$ churners and 75 who stay. The four contributions are $(30-25)^2/25 = 1.0$, $(70-75)^2/75 = 0.333$, $(20-25)^2/25 = 1.0$ and $(80-75)^2/75 = 0.333$, so $\chi^2 = 2.667$. With $(2-1)(2-1) = 1$ degree of freedom, $p = 0.102$. Cramér's $V$ is $\sqrt{2.667/200} = 0.115$.

Churn of 30% against 20% looks decisive in a bar chart, and with 100 customers per plan chance produces a gap that large about one time in ten. Now keep the rates and multiply every count by four. $\chi^2$ scales with $n$ to 10.67 and $p$ drops to 0.001, while $V$ stays at 0.115. The effect is the same size; only the evidence for it changed. One practical trap: `scipy.stats.chi2_contingency` applies Yates' continuity correction to 2 by 2 tables by default and returns $\chi^2 = 2.16$, $p = 0.142$ for this table. Pass `correction=False` to reproduce the hand calculation. On the course's customer file the demo finds $\chi^2 = 0.13$ with 2 degrees of freedom, $p = 0.935$ and $V = 0.016$: churn does not depend on plan there.

## Correlation is not causation

A real, significant association says that two variables move together and nothing about why. A **confounder** is a third variable that influences both; it can produce an association where no causal link exists, or hide one that does. **Simpson's paradox** is the extreme case, in which a trend present in every subgroup reverses when the groups are pooled.

The demo reproduces the kidney-stone data of Charig et al. (1986), shown in the table below. Treatment A has the higher success rate for small stones and for large stones, and the lower rate overall. The cause is the case mix: 75% of A's patients had large stones, which are harder to treat by either method, while 77% of B's had small ones. Stone size affects both the choice of treatment and the outcome, so the pooled comparison measures who received each treatment, not how well it works. Before you trust a comparison between groups, ask what decided group membership.

| Stone size | Treatment A | Treatment B |
|------------|-------------|-------------|
| small | 81 / 87 = 93.1% | 234 / 270 = 86.7% |
| large | 192 / 263 = 73.0% | 55 / 80 = 68.8% |
| all | 273 / 350 = 78.0% | 289 / 350 = 82.6% |

**Multiple testing** creates associations out of nothing. Each test at $\alpha = 0.05$ has a 5% chance of a false positive, so across $m$ independent tests of true nulls the chance of at least one is $1 - 0.95^m$, which is 92% for $m = 50$. The demo tests 50 pure-noise features against a random target and finds 2 "significant" ones, where 2.5 are expected. The **Bonferroni correction** compares each p-value with $\alpha/m$, here 0.001, and leaves none. It controls the chance of any false positive and becomes very strict for large $m$; the Benjamini-Hochberg procedure, available as `scipy.stats.false_discovery_control`, limits the expected share of false discoveries instead.

## What it costs and where it breaks

Every test here assumes independent observations. Ten measurements from each of 60 customers are not 600 independent rows, and treating them as such shrinks the standard error and makes every p-value too small. The same applies to consecutive points of a time series. Aggregate to the independent unit before testing.

Each test adds its own conditions. The t-test and ANOVA assume the group means are approximately normal, which the central limit theorem provides for moderate samples and does not provide for small samples from a heavy-tailed variable such as income; test on the log scale or use a rank-based test such as Mann-Whitney. The chi-square approximation needs expected counts of about 5 or more per cell; for sparse tables use Fisher's exact test. Pearson's $r$ on skewed data is decided by the few points in the tail.

## What engineers get wrong first

The first mistake is peeking. An A/B test is checked every day and stopped the first time $p < 0.05$. Each look is another chance for noise to cross the line. In a simulation with no true effect, a t-test after every 100 samples per group, up to 1,000, with a stop at the first $p < 0.05$, declared a difference in 19% of runs. Fix the sample size before the experiment, or use a method designed for sequential looks.

The second is reading "not significant" as "no effect". The worked example's $p = 0.10$ does not show that the plans churn equally; it shows that 200 customers cannot separate a ten-point gap from chance. The third is the mirror image, reading "significant" as "important", which the million-row correlation above refutes. In both cases the effect size and its uncertainty carry the information, and the p-value only says whether the sample was large enough to see it.

## In production

Univariate tests are used as feature filters: scikit-learn's `SelectKBest` ranks features by a score such as `f_classif`, the ANOVA $F$ of this lesson (implemented from the formula in `mlscratch/feature_selection.py`). That is multiple testing at scale, and Hastie, Tibshirani and Friedman show the consequence in The Elements of Statistical Learning (2nd edition, section 7.10.2). They simulate 50 samples with 5,000 predictors that are independent of the class labels, so every classifier has a true error rate of 50%. Choosing the 100 predictors most correlated with the labels on all the data, and then cross-validating a 1-nearest-neighbour classifier on those 100, gives an average cross-validation error of 3%. Selection saw the labels of the held-out folds. Put the selector inside the `Pipeline`, so that each fold selects on its own training portion.

## Exercises

1. Run the demo and verify the hand-computed t and F statistics against `scipy.stats`. Then redo the worked chi-square example with `chi2_contingency` and explain the difference.
2. Generate $y = x^2 + \text{noise}$ and compare Pearson, Spearman and mutual information.
3. Test 50 pure-noise features against a random target. How many have $p < 0.05$? Repeat with 10 different seeds and compare the average with 2.5.
