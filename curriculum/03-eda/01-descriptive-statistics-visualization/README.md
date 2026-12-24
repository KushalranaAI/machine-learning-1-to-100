---
title: Descriptive Statistics & Visualisation
order: 1
summary: Summarise and plot data - centre, spread, shape, histograms, box plots, scatter plots, grouped comparisons and correlation heatmaps - and learn what to look for.
level: beginner
minutes: 40
why: Summary numbers can hide everything (Anscombe's quartet has identical means, variances and correlations but completely different shapes). Plots reveal skew, outliers, clusters, non-linearity and leakage that a model would otherwise learn blindly.
background: John Tukey's "Exploratory Data Analysis" (1977) made looking at data a discipline of its own. Anscombe's quartet (1973) remains the classic warning.
use_cases:
  - First look at every new dataset
  - Choosing transformations (log for skewed income)
  - Spotting class imbalance and leakage
  - Communicating findings to stakeholders
where_used:
  - 01-house-prices
  - 02-titanic-survival
  - 03-customer-segmentation
demo: demo.py
workflow: |
  flowchart LR
    A[describe: centre & spread] --> B[histograms: shape, skew]
    B --> C[box plots by group]
    C --> D[scatter: relationships]
    D --> E[correlation heatmap]
    E --> F[write down findings + feature ideas]
---

A model learns whatever is in the table, including the typo, the duplicated month and the column that leaks the answer. Exploratory data analysis is the step where you look before the model does. Summary numbers are fast and can hide almost anything: four datasets in this lesson share the same mean, variance, correlation and regression line and have nothing else in common. The claim is narrow: compute the summaries, then plot, and trust the plot when they disagree.

## Centre, spread and shape

Three questions describe one numeric column: where is its middle, how wide is it, and is it symmetric. Each has a classical answer built on sums (mean, standard deviation, skewness) and a robust answer built on ranks (median, interquartile range). The difference is the **breakdown point**, the share of the data that can be made arbitrarily extreme before the statistic itself becomes arbitrary. For the mean it is zero, since one value is enough. For the median it is 50%, and for the interquartile range 25%.

The income column of `clean_customers.csv` shows what that means. Its mean is 73,382 and its median 48,350, and 79% of the 600 customers earn less than the mean, so the mean describes almost nobody. The standard deviation is 240,173 while the interquartile range is 33,725. **Skewness**, the average cubed standardised deviation, is 0 for a symmetric distribution and positive for a long right tail; here it is 13.07, and 1.76 after taking the logarithm. A mean far above the median is the quick signal for right skew, which is the normal state of incomes, prices and counts, and such columns usually model better on a log scale.

| Statistic | Formula | Robust to outliers? |
|-----------|---------|---------------------|
| mean | $\bar x = \frac1n\sum x_i$ | no |
| median | middle value | yes |
| variance / std | $s^2 = \frac{1}{n-1}\sum (x_i-\bar x)^2$ | no |
| IQR | $Q_3 - Q_1$ | yes |
| skewness | $\frac{1}{n}\sum\left(\frac{x_i-\bar x}{s}\right)^3$ | no |
| kurtosis | $\frac{1}{n}\sum\left(\frac{x_i-\bar x}{s}\right)^4 - 3$ (weight of the tails) | no |

## Worked example: one value moves the mean

Five salaries in thousands: $30, 35, 40, 45, 50$. The mean is 40 and so is the median. The squared deviations are $100, 25, 0, 25, 100$, so $s^2 = 250/4 = 62.5$ and $s = 7.91$. The quartiles are 35 and 45, an interquartile range of 10. Sum-based and rank-based summaries agree, as they do on any symmetric sample.

Now replace 50 with 500, one data-entry error or one executive. The mean becomes $650/5 = 130$, larger than four of the five values. The standard deviation becomes 206.9, twenty-six times its old value. The median is still 40 and the interquartile range is still 10, because the middle three values did not move. If you report "average salary 130 with a spread of 207", every number is arithmetically correct and the description fits no employee. This is why the first line of any summary is the median with the quartiles, and why a gap between mean and median is itself a finding to investigate.

## Which plot for which question

A plot answers one question, so choose it by the question and by the types of the variables. A **histogram** shows the distribution of one numeric variable by counting values in bins, and the bins are a parameter you must set. Matplotlib's default is 10 equal-width bins: on raw income that puts 596 of 600 customers in the first bar and the plot shows nothing. On $\log(\text{income})$ the same data spreads over the axis. A **box plot** compresses a distribution to five numbers: the box runs from $Q_1$ to $Q_3$ with a line at the median, the whiskers reach the last points within 1.5 interquartile ranges of the box, and anything beyond is drawn individually. That makes it the right tool for comparing a feature across classes side by side.

A **scatter plot** shows the relationship between two numeric variables and fails by overplotting: with many points, dense regions saturate into a blob and the eye sees only the fringe. Add transparency, and beyond roughly 100,000 points switch to a 2D histogram or plot a random sample. A **correlation heatmap** summarises every pair with one number each, which is fast and inherits every limitation of that number, as the next two sections show.

| Question | Plot |
|----------|------|
| How is one numeric variable distributed? | histogram / KDE, box plot |
| How often does each category occur? | bar chart of `value_counts()` |
| Does a numeric feature differ by class? | box or violin plot per class, overlaid histograms |
| Are two numeric variables related? | scatter plot (add transparency for many points) |
| How do all numeric variables relate? | correlation heatmap, pair plot |
| Does a category relate to the target? | target rate per category (bar), crosstab |

## Anscombe's quartet

Anscombe (1973) built four datasets of 11 points to make one argument. The demo recomputes them: each has a mean of 9.00 for $x$ and 7.50 for $y$, a variance of $y$ of 4.12 or 4.13, a correlation of 0.816 (0.817 for the fourth) and the fitted line $y = 0.50x + 3.00$. A report made of those numbers cannot tell them apart.

The plots can. Set I is a noisy linear trend, the case the numbers describe. Set II is a smooth curve, so the line is the wrong model. Set III is an exact line plus one outlier that tilts the fit. Set IV has ten points at $x = 8$ and one at $x = 19$; that single high-leverage point determines the slope, and without it there is no slope to estimate. Matejka and Fitzmaurice (CHI 2017) extended the argument with the Datasaurus Dozen, thirteen datasets, one shaped like a dinosaur, whose summary statistics agree to two decimals. Iris gives a milder version: sepal length and sepal width correlate at $-0.12$ over all 150 flowers and at $+0.74$, $+0.53$ and $+0.46$ within the three species. Colour a scatter plot by class before you believe a pooled correlation.

## A checklist for every dataset

A fixed list keeps a first look from turning into aimless plotting. Start with the target, because it decides the metric and the split: a class holding 2% of rows makes accuracy useless, and a right-skewed regression target suggests modelling its logarithm. Then take each feature alone, then each feature against the target, then features against each other. On iris the per-class box plots answer the central question in one figure: petal length runs from 1.0 to 1.9 for setosa and from 3.0 upward for the other two species, so one threshold separates setosa perfectly, while the sepal-width ranges overlap for all three.

The last item is the one that saves projects. A feature that separates the classes almost perfectly in a plot is more often a mistake than a discovery: an identifier that encodes the collection order, or a field filled in only after the outcome was known. This is **leakage**, and a plot is the cheapest place to catch it.

- Target: is it balanced, is it skewed, are there impossible values?
- Each feature: its type, missing share, number of unique values, range and skew.
- Feature against target: which features separate the classes or correlate with the target? In the demo the churn rate is 23.8%, 25.4% and 23.8% across the three plans, so plan alone carries no signal.
- Feature against feature: which groups are redundant ($|r| > 0.9$)? Petal length and petal width correlate at 0.96.
- Anything too predictive? Check for an ID or a post-outcome column before you celebrate.

## What it costs and where it breaks

Exploration has no natural end, and each extra plot is another chance to find a pattern that is noise. Twenty features compared with a target at a 5% significance level yield one spurious "relationship" on average. Write down what you expect before plotting, limit the time, and treat anything surprising as a hypothesis to test on data you have not looked at (next lesson).

Looking is also a form of fitting. Decisions made after viewing the full dataset, which transformation to apply, which rows to drop, which features to keep, use information from rows that will later serve as the test set, and the test score becomes optimistic. Split first and explore the training portion. Scale is the practical limit: a scatter plot of ten million points is slow and unreadable, so plot a random sample of 10,000 to 100,000 rows and compute the quantiles on the full data.

## What engineers get wrong first

The first mistake is reporting a mean for a skewed column and reasoning from it, as in the worked example. The second is accepting plot defaults: ten bins, linear axes and opaque markers produce the uninformative versions of the histogram and scatter plot described above, and the reader concludes that the data has no structure. Change the bins and the axis scale before changing the conclusion.

The third is reading a pale cell in a correlation heatmap as "unrelated". The coefficient measures linear association only, so a strong curved relationship such as $y = x^2$ on symmetric $x$ scores zero. The fourth is pooling groups. An average or a correlation over a mixture of populations can point the opposite way from every population inside it, as iris showed.

## In production

`DataFrame.describe()` is the most used EDA call and it is selective without saying so. By default pandas summarises numeric columns only. On this course's raw `messy_customers.csv` it returns three of the ten columns, `customer_id`, `height_cm` and `monthly_visits`: age and income were read as text because of cells like `?` and `$50,800`, so the two columns you care about most are absent from the output with no warning. It also reports a mean for `customer_id`, which is meaningless, and its `count` excludes missing values, so different columns are summarised over different rows. Before reading `describe()`, check `df.dtypes`, call `describe(include="all")` to see every column, and print `df.isna().mean()` next to it.

## Exercises

1. Run the demo and describe each Anscombe dataset in one sentence. For which of the four is the fitted line a fair summary?
2. Which iris feature separates the species best? Back it up with a plot, and state the threshold you would use.
3. For `clean_customers.csv`, plot income on a linear and a log axis. Predict first how many of the 600 customers land in the first of 10 bins on the linear axis.
