---
title: pandas Essentials
order: 1
summary: Series and DataFrames, selecting with loc/iloc and boolean masks, vectorised operations, groupby, dtypes and memory - the toolkit for every later step.
level: beginner
minutes: 45
why: pandas is how Python data scientists hold and manipulate tables. Fluency with selection, vectorisation and groupby makes every other part of the workflow faster and less buggy.
background: Wes McKinney started pandas in 2008 at a hedge fund to bring R-style data frames to Python. It sits on top of NumPy arrays.
use_cases:
  - Loading, inspecting and summarising any tabular dataset
  - Building features with groupby/merge
  - Preparing train/test matrices for models
where_used:
  - 01-house-prices
  - 02-titanic-survival
  - 03-customer-segmentation
demo: demo.py
workflow: |
  flowchart LR
    A[read_csv] --> B[head / info / describe]
    B --> C[select: loc, iloc, masks]
    C --> D[vectorised new columns]
    D --> E[groupby → aggregate]
    E --> F[to_numpy → model]
---

A model never sees a CSV file. It sees a numeric matrix, and most bugs in that matrix are introduced between `read_csv` and `to_numpy`: a column read as text, a filter that wrote to a copy, a loop that takes minutes where a column operation takes milliseconds. pandas holds the table in between. This lesson covers the operations the rest of the course depends on, and the behaviour of each that surprises people who arrive from SQL or plain Python.

## Two objects

A **Series** is a one-dimensional array of values with a label attached to each value. A **DataFrame** is a table: a set of Series, the columns, that share one **index**, the row labels. Each column is stored as its own typed array. A `float64` column is a contiguous block of 8-byte numbers, and arithmetic on it runs in compiled code. A column of Python strings has dtype `object` and holds 8-byte pointers to separate Python objects, which is slower and several times larger.

The index has no equivalent in a NumPy array or a SQL table. Arithmetic between two Series matches rows by label, not by position. Add a Series labelled `a, b, c` holding `1, 2, 3` to one labelled `b, c, d` holding `10, 20, 30` and the result is `NaN, 12, 23, NaN` for `a, b, c, d`. A label present on one side only produces a missing value, and no error is raised. Alignment makes time series convenient and produces the most confusing pandas bug: a new column full of `NaN`, because the Series you assigned was filtered or re-indexed and its labels no longer match. When you want positional behaviour, assign `.to_numpy()`.

## First look at any dataset

Run the same six calls on every new dataset and read each one for a specific fault. `shape` tells you whether the row count matches what the source promised. `info()` and `dtypes` show how pandas typed each column, and a numeric column reported as `object` means at least one cell contains text. `value_counts(dropna=False)` exposes spelling variants in a categorical column.

On `data/messy_customers.csv` the demo prints a shape of 625 rows by 10 columns. `age`, `annual_income` and `churned` come back as `object`, because cells such as `?` and `$50,800` cannot be parsed as numbers and one such cell changes the type of the whole column. That matters immediately: `describe()` summarises numeric columns only, so on this file it reports on `customer_id`, `height_cm` and `monthly_visits` and says nothing about age or income, with no warning. The plan column has eight spellings of three plans (`premium`, `prem`, `Premium ` with a trailing space, and so on) plus 49 missing values.

```python
df.shape            # (rows, columns)
df.info()           # dtypes, non-null counts, memory
df.head()           # first rows
df.describe()       # count, mean, std, quartiles of numeric columns
df.isna().sum()     # missing values per column
df["col"].value_counts(dropna=False)   # category frequencies, including missing
```

## Selecting data

pandas has two indexers and they follow different rules. `.loc` selects by label and includes both ends of a slice: `df.loc[10:20]` returns the rows labelled 10 through 20, eleven rows if the labels are consecutive integers. `.iloc` selects by integer position and excludes the end, like a Python list: `df.iloc[0:10]` returns ten rows. The two agree only while the index is the default `0, 1, 2, ...`, which stops being true after the first filter or sort.

A **boolean mask** is a Series of `True` and `False` with one entry per row; indexing with it keeps the `True` rows. Masks combine with `&`, `|` and `~`, which work element by element. Python's `and` and `or` ask for a single truth value for the whole Series and raise `ValueError: The truth value of a Series is ambiguous`. Each condition needs its own parentheses, because `&` binds tighter than `>` and `==`.

| Goal | Code |
|------|------|
| one column | `df["age"]` |
| several columns | `df[["age", "plan"]]` |
| rows by label | `df.loc[10:20, "age"]` |
| rows by position | `df.iloc[0:10, 2]` |
| rows by condition | `df[(df.age > 30) & (df.plan == "basic")]` |
| membership | `df[df.city.isin(["Lima", "Berlin"])]` |

Writing through a selection has one rule: use a single `.loc` call, `df.loc[mask, "col"] = value`. The chained form `df[mask]["col"] = value` first builds a temporary copy of the filtered rows and then writes to that copy. pandas 2.3 prints a `SettingWithCopyWarning` and leaves `df` unchanged; under Copy-on-Write, the default from pandas 3.0, chained assignment never reaches the original.

## Vectorise, don't loop

A **vectorised** operation is one expression applied to a whole column, executed by a compiled loop over the underlying array. `df["bmi"] = df.weight / df.height**2` performs 500,000 divisions without running the Python interpreter once per row. The alternatives pay per-row overhead: a Python loop creates a Python float for every element, and `df.apply(f, axis=1)` is worse because it builds a full Series object for every row before calling `f`.

The demo measures all three on 500,000 rows. In one run the vectorised column took 9 ms, the Python loop 0.23 s and `apply(axis=1)` 5.2 s, ratios of about 25 and 570; the numbers vary by machine but the order does not. Most row-wise logic has a vectorised form: `np.where(cond, a, b)` for if/else, the `.str` and `.dt` accessors for text and dates, `.map(dict)` for lookups and `pd.cut` for binning. The cost of vectorising is memory, since every intermediate expression allocates a full-length temporary array. Reach for `apply` only when the function cannot be expressed on columns, and expect it to be slow.

## groupby: split → apply → combine

`groupby` splits the rows into groups by the values of a key column, applies a function to each group and combines the results. The two ways of combining answer different questions. `agg` returns one row per group, the shape of a report. `transform` returns one value per original row, the group's result repeated for every member, which is the shape of a feature.

Named aggregation, `new_name=("column", "function")`, computes several statistics in one pass and labels the output columns. A feature such as "this customer's income relative to the average for their plan" needs `transform`, because the result must line up with the original rows. By default groups with a missing key are dropped, so the per-group counts can add up to less than `len(df)`; pass `dropna=False` to keep them.

```python
df.groupby("plan").agg(customers=("customer_id", "nunique"),
                       avg_income=("income", "mean"),
                       churn_rate=("churned", "mean"))
df["income_vs_plan_avg"] = df.income / df.groupby("plan").income.transform("mean")   # same shape as df
```

## Worked example: agg and transform on six rows

Take six customers, three per plan. The basic customers made 2, 4 and 6 visits this month and the premium customers made 8, 10 and 18. `df.groupby("plan").visits.agg("mean")` returns two rows: basic $(2 + 4 + 6)/3 = 4$ and premium $(8 + 10 + 18)/3 = 12$. `df.groupby("plan").visits.transform("mean")` returns six values, `4, 4, 4, 12, 12, 12`, in the original row order. Dividing visits by that column gives `0.5, 1.0, 1.5, 0.667, 0.833, 1.5`.

Compare the third and the fifth customer. Ten visits is more than six, but the premium customer sits at 0.83 of their plan's average and the basic customer at 1.5. The ratio carries information that neither the raw column nor the plan column holds alone. The demo computes the same feature on the real file after normalising the plan spellings.

## dtypes and memory

The dtype decides both the size of a column and which operations are fast. In the demo the cleaned plan column, 625 strings with three distinct values, takes 33,906 bytes as `object`: about 54 bytes per row, 8 for the pointer and the rest for each Python string object. Converted to `category` it takes 1,034 bytes. A **categorical** column stores each distinct value once and replaces the column with small integer codes, here one `int8` per row, so memory falls by a factor of 33 and `groupby` compares integers instead of strings.

Two costs come with it. A categorical column rejects values outside its category list: assigning a new plan name raises `TypeError: Cannot setitem on a Categorical with a new category`, a useful check on closed sets and an obstacle on open ones. And it only pays off for low cardinality; a column of unique IDs gets larger. For numbers, `pd.to_numeric(s, downcast="integer")` picks the smallest integer type that fits, and `df.memory_usage(deep=True)` reports the true size including string contents. The whole messy file is 43 kB on disk and 256 kB in memory, six times larger.

## What engineers get wrong first

The first surprise is that an integer column with one missing value becomes `float64`. NumPy integers have no representation for missing, so pandas converts the column and `monthly_visits` prints as `4.0`. IDs read this way lose exactness above $2^{53}$. Use the nullable `Int64` dtype (capital I) or read IDs as strings.

The second is ignoring `SettingWithCopyWarning` because the script still runs; the write it reports did not happen. The third is index misalignment after `concat` or a filter: two frames that both have rows labelled 0 and 1 align those rows with each other whether or not they describe the same entity. Call `reset_index(drop=True)` when the labels carry no meaning.

## In production

pandas loads the whole table into RAM, and its author has published the working ratio. In "Apache Arrow and the 10 Things I Hate About pandas" (Wes McKinney, 2017) the rule of thumb is to have 5 to 10 times as much RAM as the size of the dataset, because of object-dtype strings and the temporary copies that operations make. The 6x measured above is the same effect at small scale, and a 4 GB CSV on a 16 GB machine is therefore already a risk. Before loading a large file, read 10,000 rows with `nrows=`, measure `memory_usage(deep=True)` and extrapolate. If the estimate exceeds about half your RAM, select columns with `usecols=`, set `dtype=` to categories and small integers, or process the file in chunks.

## Exercises

1. Find the 5 cities with the highest average monthly visits (after cleaning, next lesson). How many rows does each average rest on?
2. Add a column with each customer's visits rank within their plan (`groupby(...).rank()`). Is this an `agg` or a `transform` shape, and why?
3. Time a loop, an `apply(axis=1)` and a vectorised version of the same column computation on 1,000 rows and on 1,000,000 rows. Predict the ratios before you run it.
