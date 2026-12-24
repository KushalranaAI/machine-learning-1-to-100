---
title: Data Cleaning & Missing Values
order: 2
summary: Fix types, parse dates, standardise categories, remove duplicates and handle missing values (MCAR/MAR/MNAR, deletion, mean/median/mode, KNN imputation, missing indicators).
level: beginner
minutes: 55
why: Models can't read "$52,000", "N/A" or "Bombay vs Mumbai". Most libraries crash on NaN, and naive fixes (dropping rows, filling with 0) silently bias your results.
background: Rubin's 1976 framework (MCAR / MAR / MNAR) is still how statisticians reason about missing data. Multiple imputation (Rubin, 1987) and KNN imputation (Troyanskaya et al., 2001) are standard tools.
use_cases:
  - Preparing any real-world dataset for modelling
  - Survey data with skipped questions
  - Sensor data with gaps
  - Merging sources with different conventions
where_used:
  - 02-titanic-survival
  - 01-house-prices
code:
  - mlscratch/preprocessing.py:SimpleImputer
  - mlscratch/preprocessing.py:KNNImputer
demo: demo.py
widgets: []
pros:
  - Imputation keeps every row (more data for the model)
  - Missing-indicator columns let the model learn from missingness itself
cons:
  - Mean imputation shrinks variance and distorts correlations
  - Imputing before the train/test split leaks test information
workflow: |
  flowchart TD
    A[Load raw] --> B[Standardise missing codes → NaN]
    B --> C[Fix dtypes: numbers, dates, booleans]
    C --> D[Normalise categories: strip, lower, map synonyms]
    D --> E[Drop exact duplicates]
    E --> F{Missing values}
    F -->|few rows, MCAR| G[Drop rows]
    F -->|numeric| H[Median / KNN impute + indicator]
    F -->|categorical| I[Mode or 'missing' category]
    G & H & I --> J[Clean table]
---

A model cannot read `$52,000`, `N/A` or two spellings of one city, and most libraries raise an error on `NaN`. The fixes that make the error go away, dropping the rows or filling with 0, change the distribution of the data without telling you. Cleaning is a fixed sequence and the order matters: a value must be visible as missing before its column can be typed, and a column must be typed before its gaps can be filled.

## Step 1 - make missing values visible

Missing data is rarely stored as an empty cell. Upstream systems write `N/A`, `?`, `unknown`, `-1` or `999`, and to a parser each of these is a valid string or number. `pd.read_csv` converts a built-in list of strings to `NaN`, including the empty string, `N/A`, `NA` and `null`, and nothing else. On `messy_customers.csv` (625 rows) that default finds 30 missing cities and leaves 16 rows whose city is the literal text `unknown`. It finds 29 missing ages and leaves 17 cells containing `?`, which is why the whole age column loads as text.

Numeric sentinels are worse, because they survive type conversion. Eight rows of this file hold an age of 0 or below, 150 or 999. They move the mean age from 37.7 to 39.2 while the median stays at 38, and a model that receives 999 treats it as a very old customer. The demo maps the text codes to `NaN` and then sets ages outside 1 to 110 to `NaN`. Which values count as impossible is a domain decision: 0 is a valid number of visits and an invalid age.

```python
df = df.replace({"": np.nan, "N/A": np.nan, "?": np.nan, "unknown": np.nan})
```

## Step 2 - fix types

Once gaps are `NaN`, each column can be converted to the type it means. A number stored as text needs its formatting stripped first: 207 of the 625 incomes are written like `$50,800`. `pd.to_numeric(..., errors="coerce")` then turns anything still unparseable into `NaN` instead of raising. That is convenient and risky, because a new formatting variant upstream becomes missing data with no error. Count `NaN` before and after every conversion and investigate any increase.

Dates, booleans and units each need an explicit rule. The file writes dates in three formats (`2024-04-12`, `14/03/2022`, `Feb 15, 2023`), and `format="mixed"` parses each cell on its own. A string such as `04/05/2023` is ambiguous, and `dayfirst=True` is a preference, not a guarantee. Booleans arrive as `yes`, `Y`, `1`, `no`, `N` and `0`; lower-case them and map through one dictionary, so that a spelling you did not list becomes `NaN` and shows up in the count. Units are inferred from the distribution: 99 heights lie below 75 with a median of 66.5, while every other height is above 145. The gap says inches, and the demo multiplies those rows by 2.54.

```python
df["income"] = pd.to_numeric(df.income.str.replace(r"[$,]", "", regex=True), errors="coerce")
df["signup_date"] = pd.to_datetime(df.signup_date, format="mixed", dayfirst=True)   # then check the result
df["churned"] = df.churned.str.strip().str.lower().map({"yes": 1, "y": 1, "1": 1, "no": 0, "n": 0, "0": 0})
df.loc[df.height_cm < 100, "height_cm"] *= 2.54                                     # inches to centimetres
```

## Step 3 - categories and duplicates

A free-text category splits one group into several. The city column holds 11 spellings of four cities, among them `lima `, `LIMA`, `Bombay` and `NYC`, so a group-by on the raw column reports 11 cities, each with a fraction of its true count. `str.strip()` and `str.title()` remove whitespace and case differences. Synonyms need an explicit mapping, because no string function knows that Bombay is Mumbai.

Duplicates come in two kinds. **Exact duplicates** are rows equal in every column; the file has 25, and `drop_duplicates()` reduces it to 600 rows. Drop them after normalising text, since `Lima` and `lima ` are different strings. **Duplicate entities** are rows with the same key and different values, and removing them is a decision: `drop_duplicates(subset="customer_id")` keeps the first row in file order, which is arbitrary unless you sorted by a timestamp first. Duplicates matter to a model beyond the wasted rows. Copies of one record can land on both sides of a train/test split, and the test score then rewards memorisation.

```python
df["city"] = df.city.str.strip().str.title().replace({"Bombay": "Mumbai", "Nyc": "New York"})
df = df.drop_duplicates()                       # exact duplicates
df = df.drop_duplicates(subset="customer_id")   # duplicate entities: sort first, so the kept copy is a choice
```

## Step 4 - missing values: understand the mechanism

Before choosing how to fill a gap, ask why it is there. Rubin (1976) classifies the **missingness mechanism** by what the probability of a gap depends on, and the class decides which repairs are unbiased. If values are **missing completely at random** (MCAR), the rows with gaps are a random sample of all rows; deleting them costs data, not correctness. If they are **missing at random** (MAR), the chance of a gap depends on columns you did observe, so those columns can predict the missing value. If they are **missing not at random** (MNAR), the chance depends on the unobserved value itself, and no method that uses only the observed data can recover it.

You cannot prove a mechanism from the data, but you can test MCAR against the observed columns by comparing missing rates across groups. The demo prints the share of missing ages by plan: 8.9% for basic, 5.9% for enterprise, 10.6% for premium. A chi-square test on those counts gives $p = 0.35$, so the spread is what random deletion produces at this sample size. That is the right answer here, since the generator removed ages at random. MNAR cannot be checked this way, because the evidence is the part you do not have.

| Mechanism | Meaning | Example | Consequence |
|-----------|---------|---------|-------------|
| **MCAR** | unrelated to anything | sensor packet lost | dropping rows is unbiased and only loses data |
| **MAR** | depends on *observed* columns | older users skip "income" | impute from the other columns (KNN, model-based) |
| **MNAR** | depends on the *missing value itself* | high earners hide income | no imputation fixes it fully; add a **missing indicator** and use domain knowledge |

## Step 5 - strategies

Every strategy trades bias against lost data. Deletion is unbiased under MCAR and expensive when gaps are spread across columns: after cleaning, city, plan, age and visits are each missing in 45 to 52 of 600 rows, and `dropna()` on those four columns removes 170 rows, 28% of the table. Filling with a constant keeps the rows. On skewed data the constant should be the median, which half the values lie below, not the mean, which the long tail drags upward: income here has a mean of 73,382 and a median of 48,350.

The demo hides 60 known incomes and scores each method by mean absolute error: 31,710 for the mean, 20,345 for the median and 24,948 for KNN with $k = 5$. **KNN imputation** fills a gap with the average of that feature over the $k$ rows closest on the observed features. It loses to the median here because this generator draws income independently of age, height and visits, so the neighbours carry no information and averaging five of them adds noise. KNN and model-based imputers pay off only when other columns predict the missing one. A **missing indicator**, an extra 0/1 column recording that the value was absent, lets the model use missingness as a signal and costs one column.

| Strategy | Formula / idea | When |
|----------|----------------|------|
| Drop rows | `dropna()` | few rows, MCAR |
| Drop column | | more than about 60% missing and not informative |
| Mean | $\hat x = \bar x$ | symmetric numeric, quick baseline |
| **Median** | $\hat x = \text{median}(x)$ | skewed numeric (income), robust to outliers |
| Mode / "Missing" category | most frequent / new level | categorical |
| **KNN imputation** | mean of the feature over the $k$ most similar rows | MAR, related features |
| Model-based / iterative | predict the column from the others | MAR, many features |
| **+ missing indicator** | extra 0/1 column `x_was_missing` | whenever missingness may be predictive |

## Worked example: mean imputation shrinks variance

Take six values of which two are missing: $2, 4, 6, 8$, and two gaps. The observed mean is 5 and the sample variance is $(9 + 1 + 1 + 9)/3 = 6.67$. Fill both gaps with 5. The sum of squared deviations is still 20, because the new values sit exactly on the mean, but it is now divided by $n - 1 = 5$, so the variance is 4.0. The ratio is $4.0 / 6.67 = 0.6$.

In general, mean imputation multiplies the variance by $\frac{n_{obs} - 1}{n - 1}$, here $3/5$. The demo shows it on income: with 60 of 600 values hidden, the standard deviation falls from 252,691 to 239,723, a factor of $\sqrt{540/600} = 0.949$. The damage goes further than one number. Imputed points contribute nothing to any covariance, so correlations with other features weaken, the histogram gains a spike at the mean, and every later confidence interval is too narrow because it counts 600 observations where 540 exist.

## The golden rule: fit on train only

Imputation statistics (means, medians, neighbours) must be learned from the training set and then applied unchanged to validation and test data. Computing a median over all rows lets test values influence a number the model trains on, which is **leakage**: the evaluation is no longer a measurement on unseen data. The cross-validation score becomes optimistic by an amount you cannot see.

There is also a practical reason. At prediction time the service receives one row, and a median cannot be computed from one row, so the fill value has to be a stored number. That is why `SimpleImputer` and `KNNImputer` in `mlscratch/preprocessing.py` split the work into `fit`, which stores the statistics or the reference rows, and `transform`, which applies them. `Pipeline` (Part 6) calls `fit` on each training fold automatically.

## What engineers get wrong first

The quickest fixes are the most damaging. `fillna(0)` writes a real value: 45 imputed zeros in the visits column form a cluster of inactive customers that the data never contained. A bare `dropna()` applies to every column, including ones the model will never use, and removes rows for gaps that did not matter.

Date parsing fails without an error. The copy of this lesson's cleaned file that was first committed has 53 ISO dates with day and month swapped: `2024-04-12` is stored as 4 December, which is what applying `dayfirst=True` to an ISO string produces. pandas 2.3 parses the same cell as 12 April. Neither run raised anything. When dates feed a feature or a time-based split, select each format with a pattern and parse it with an explicit `format=`.

## In production

scikit-learn builds these rules into its API. `SimpleImputer` learns its fill values in `fit` and reuses them in `transform`, and `add_indicator=True` appends a 0/1 column for every feature that had gaps during fitting. `IterativeImputer`, the model-based option, is still marked experimental in version 1.8 and has to be switched on with `from sklearn.experimental import enable_iterative_imputer`. `HistGradientBoostingClassifier` needs no imputation: its documentation states that at each split the tree learns whether samples with missing values go to the left or the right child, based on the potential gain. So for gradient-boosted trees, pass `NaN` through and let the split use missingness. For linear models and neural networks, put a median imputer with an indicator inside the `Pipeline`, so that cross-validation refits it on each training fold.

## Exercises

1. Run the demo and compare the income distribution after mean, median and KNN imputation. Which one adds a spike, and where?
2. Is `age` missing at random with respect to `plan`? Compute the missing rate per plan, then decide whether the differences exceed what 600 rows would produce by chance.
3. Add missing-indicator columns and check whether `age_was_missing` correlates with churn. The demo prints 11.5% churn where age was missing against 26.1% elsewhere, and the first figure rests on 6 churners among 52 rows. How would you test it?
