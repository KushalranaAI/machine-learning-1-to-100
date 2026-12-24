---
title: Reshaping, Merging & Aggregating
order: 4
summary: Combine and reshape tables - merge/join types, concat, pivot and melt, groupby aggregations, and time-based resampling - to build one modelling table.
level: intermediate
minutes: 40
why: Real data is spread across tables (customers, orders, products) and stored in shapes that don't match what a model needs. Most feature engineering is really joining and aggregating.
background: Relational joins come from Codd's relational algebra (1970). Wide vs long ("tidy") data was formalised by Wickham (2014).
use_cases:
  - Joining labels to features from several sources
  - Turning event logs into per-customer features
  - Pivoting survey answers or monthly sales into columns
  - Resampling time series to daily/weekly
where_used:
  - 03-customer-segmentation
demo: demo.py
cons:
  - Wrong join keys or types silently drop or duplicate rows
  - Many-to-many joins can explode the row count
workflow: |
  flowchart LR
    A[(customers)] -->|left merge on id| M[combined]
    B[(orders)] -->|groupby customer → agg| G[per-customer stats] -->|merge| M
    M --> P[pivot / melt to the needed shape]
    P --> T[one row per sample = model table]
---

A model needs one row per sample, and real data arrives as several tables at different grains: one row per customer, one per order, one per day. Joining and aggregating them is where most features are built, and where rows are dropped or duplicated without any error. Every operation in this lesson can change the row count, so the habit to form is to predict the row count before each step and check it after.

## Joins

A **join** (`merge` in pandas) matches rows of two tables on a **key**, one or more columns that identify the same entity in both. The `how` argument decides what happens to rows without a match. `inner` keeps only keys present in both tables, `left` keeps every row of the left table and fills the right-hand columns with `NaN`, `right` is the mirror image and `outer` keeps everything. The choice states which table defines your samples. To build a customer table, put customers on the left with `how="left"`, so that a customer without orders stays in the data with missing order features instead of disappearing.

The demo has 60 orders that refer to customer ids 1 to 12 and a customers table with ids 1 to 10. A left join from orders keeps 60 rows. An inner join keeps 48: the 12 orders of unknown customers, 729 of 2,885 in revenue or 25%, are gone and nothing is printed. `inner` is the default of `merge`. Two arguments make the loss visible. `indicator=True` adds a `_merge` column that says `left_only`, `right_only` or `both` for every row. `validate=` checks that the key is unique on the side you name and raises a `MergeError` before merging when it is not.

| `how=` | keeps | rows without a match |
|--------|-------|----------------------|
| `inner` | only keys in both | dropped |
| `left` | every left row | right columns filled with NaN |
| `right` | every right row | left columns filled with NaN |
| `outer` | everything | NaN on the side that is missing |

```python
merged = customers.merge(orders_agg, on="customer_id", how="left", validate="one_to_one", indicator=True)
merged["_merge"].value_counts()      # left_only / right_only / both: read this before going on
```

## Worked example: a duplicated key inflates revenue

Take four orders: order 100, 101 and 102 belong to customer 1 with amounts 10, 20 and 30, and order 103 belongs to customer 3 with amount 40. Total revenue is 100. The customers table has three rows: customer 1 (retail), customer 1 again by accident, and customer 2 (business).

Run `orders.merge(customers, on="customer_id", how="left")`. Each of the three orders of customer 1 matches two customer rows, giving $3 \times 2 = 6$ rows. Order 103 matches nothing and is kept once with a missing segment. The result has 7 rows from 4 orders, and the amount column sums to $2 \times 60 + 40 = 160$, which is 60% above the truth. The rule is general: for each key value the output holds (rows on the left) times (rows on the right). One duplicated key on the "one" side multiplies every matching row on the "many" side, and any sum computed afterwards is inflated. With `validate="many_to_one"` the same call stops with `MergeError: Merge keys are not unique in right dataset; not a many-to-one merge`.

## Concatenation

`pd.concat([df_2023, df_2024])` stacks frames on top of each other. It matches columns by name, not by position, and fills a column that one frame lacks with `NaN`. A column renamed in one year's file therefore produces two half-empty columns and no error; compare the column sets before stacking. Row labels are kept as they are, so two frames with default indexes give labels `0, 1, 0, 1`. Pass `ignore_index=True` unless the labels carry meaning.

With `axis=1` the frames are placed side by side, and the rows are paired by index label, not by position. If one frame was filtered and the other was not, labels decide which rows meet: a filtered frame with labels 1 and 2 next to a fresh frame with labels 0, 1 and 2 gives three rows, one of them half empty, where you expected the first two rows of each to line up. Use `merge` whenever a key exists, and keep `axis=1` for frames that are known to share an index.

## Wide ↔ long

The same data can be stored **wide**, with one column per month (`jan`, `feb`, `mar`), or **long**, with one row per (store, month) pair and a single value column. Long is the shape that `groupby`, plotting libraries and databases expect, since a new month adds rows and leaves the columns alone; it is the layout behind tidy data (Wickham, 2014). Wide is the shape a model expects: one row per sample, one column per feature. `melt` goes from wide to long and `pivot_table` from long to wide.

A wide table of 2 stores and 3 months has 2 rows, and melting it gives $2 \times 3 = 6$ rows of 3 columns. In the other direction the two pandas functions differ in a way that matters. `pivot` requires each (index, column) pair to occur once and raises `ValueError: Index contains duplicate entries, cannot reshape` otherwise. `pivot_table` aggregates duplicates, and its default `aggfunc` is the mean: two January rows of 10 and 30 for one store become 20, not 40. State the aggregation explicitly. `fill_value=0` is correct only when an absent combination means zero, as it does for spend per category.

```python
long = sales.melt(id_vars="store", var_name="month", value_name="revenue")
wide = long.pivot_table(index="store", columns="month", values="revenue", aggfunc="sum")
```

## Aggregation = features

An event table has many rows per entity and a model table has one. `groupby` with named aggregations collapses each customer's orders into one row, and each aggregate answers a question about behaviour: the count is frequency, the sum is volume, the mean is typical order size, the latest date is recency and the number of distinct categories is variety. Aggregate before you join. The aggregated table has one row per customer, so the merge onto customers is one-to-one and cannot multiply rows.

After a left merge, a customer with no orders has `NaN` in every order feature, and the fill depends on the meaning of each column. Their order count and total spend are truly 0. Their average order value and last order date do not exist, and writing 0 there claims an average order of zero. The demo fills only `n_orders` and `total` and leaves the others missing for the imputation step.

```python
feats = orders.groupby("customer_id").agg(
    n_orders=("order_id", "count"),
    total=("amount", "sum"),
    avg=("amount", "mean"),
    first=("date", "min"),
    last=("date", "max"),
    n_categories=("category", "nunique"),
)
```

## Time series resampling

With a `DatetimeIndex`, `resample("W")` groups rows into calendar bins. Weekly bins end on Sunday and carry that date as their label, so the demo's first row, 2025-01-12, is the revenue from 6 to 12 January. `rolling(4).mean()` averages a trailing window of four periods and `shift(1)` moves every value one period later, which makes a **lag feature**. The first rows of a rolling column are `NaN` until the window fills: in the demo the first value appears in the week of 2 February, $(284.2 + 9.9 + 73.5 + 343.3)/4 = 177.7$.

A feature for time $t$ may only use information from before $t$. `weekly.rolling(4).mean()` includes the current week, which is fine as an input for forecasting next week and a leak as an input for predicting this week. For the second case write `weekly.shift(1).rolling(4).mean()`. The same rule applies to the aggregates above: features for a prediction dated 1 March are computed from orders before 1 March. Resampling also invents rows. A day with no orders gets a sum of 0, which is right for revenue and wrong for a sensor, where an empty bin means "no reading".

## What it costs and where it breaks

A merge is built in memory and its size is the sum over key values of left count times right count. On a key with few distinct values that product is large: 10,000 rows per side sharing one country code produce 100 million rows. Joining on anything but an identifier is usually a mistake, and `validate=` catches it before the allocation.

Keys must be equal as values, not as intentions. pandas refuses to merge an integer key with a string key and raises `ValueError: You are trying to merge on int64 and object columns`. It cannot detect two string keys that differ by case or a trailing space; those rows fail to match and show up only as `left_only` in the indicator. Clean and type the key columns first. Pivoting has its own limit: a column with thousands of distinct values becomes thousands of mostly empty columns.

## What engineers get wrong first

The most common error is not looking. A join that should add columns to 10,000 customers must return 10,000 rows, and one `assert len(merged) == len(customers)` after it costs nothing. Without it, a fan-out or a dropped tenth of the data surfaces weeks later as a model that performs oddly.

The second error is order of operations. Joining customers to raw orders and then summing a customer-level column, such as a credit limit, counts it once per order: a customer with 7 orders contributes 7 limits. Aggregate first, then join. The third is joining on a name. Two customers called `A. Kumar` are one key to a merge, and their orders cross-match; join on an identifier, and when only names exist, build a key and validate its uniqueness first.

## In production

pandas does not follow SQL on null keys. The `DataFrame.merge` documentation states that when both key columns contain null values, those rows are matched against each other, and that this differs from usual SQL join behaviour. One left row with a `NaN` key and two such rows on the right produce two output rows in pandas and none in SQL, where `NULL = NULL` is not true. A join logic ported from a warehouse query to pandas therefore changes its result on exactly the rows whose identity is unknown: 1,000 orders without a customer id against 1,000 customers without one become 1,000,000 rows. Before every merge, handle missing keys explicitly, pass `validate=`, and compare the row count and the `_merge` counts with what you predicted.

## Exercises

1. Run the demo and find the orders whose `customer_id` has no matching customer (`indicator=True`). What share of revenue do they carry?
2. Create a wide table with one column per category containing each customer's total spend. How many rows and columns do you expect before you run it?
3. Build a weekly revenue series and a 4-week rolling mean that is safe to use as a feature for the current week.
