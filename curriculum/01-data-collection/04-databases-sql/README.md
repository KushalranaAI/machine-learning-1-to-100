---
title: Databases & SQL
order: 4
summary: Pull training data out of relational databases - SELECT, WHERE, JOIN, GROUP BY, window functions - and load it into pandas safely.
level: beginner
minutes: 45
why: Company data lives in databases. Data scientists write SQL every day to build training tables - joining customers, orders and events, and aggregating them into features.
background: Codd's relational model (1970) and SQL (1974, IBM) still run most businesses. Analytical databases (Postgres, BigQuery, Snowflake, DuckDB) speak the same language.
use_cases:
  - Building a churn dataset from customers + orders + support tickets
  - Aggregating event logs into per-user features
  - Joining labels with features from different tables
where_used:
  - 03-customer-segmentation
demo: demo.py
pros:
  - The database does the heavy lifting (filtering, joins, aggregation) close to the data
  - Declarative, reproducible queries
cons:
  - Easy to create target leakage with time-unaware joins
  - Never build SQL with string formatting from user input (SQL injection)
workflow: |
  flowchart LR
    A[(customers)] --> J[JOIN on customer_id]
    B[(orders)] --> J
    C[(tickets)] --> J
    J --> G[GROUP BY customer → features]
    G --> F[Filter by cut-off date - no leakage]
    F --> P[pd.read_sql → DataFrame]
---

A company's data is not one table. Customers, orders and support tickets live in separate tables of a relational database, and a model needs exactly one row per entity with one column per feature. Turning the first shape into the second is done in SQL, and two errors made there are invisible in the result: a join that silently duplicates or drops rows, and a feature computed from data that would not have existed at prediction time. Both produce a clean-looking table and a model that fails in production.

## The core of SQL for ML

A feature query has a fixed job: choose the entity (one row per customer), attach related rows from other tables, and collapse them into aggregates. The query below builds three features per customer from an orders table.

```sql
SELECT c.customer_id,
       c.country,
       COUNT(o.order_id)              AS n_orders,      -- aggregate per customer
       SUM(o.amount)                  AS total_spent,
       MAX(o.order_date)              AS last_order
FROM customers c
LEFT JOIN orders o                                      -- keep customers with zero orders
       ON o.customer_id = c.customer_id
      AND o.order_date < '2025-06-01'                   -- only data known before the cut-off
WHERE c.signup_date < '2025-06-01'
GROUP BY c.customer_id, c.country
HAVING COUNT(o.order_id) >= 0
ORDER BY total_spent DESC;
```

SQL is written in one order and evaluated in another, and most surprises come from the difference. The database evaluates `FROM` and `JOIN` first, then `WHERE`, then `GROUP BY`, then `HAVING`, then the `SELECT` list, and last `ORDER BY` and `LIMIT`. `WHERE` therefore filters individual rows before any group exists and cannot mention `COUNT` or `SUM`; `HAVING` filters whole groups afterwards. In the query above `HAVING COUNT(o.order_id) >= 0` keeps every group; changing it to `>= 1` would keep only customers who have ordered.

The join type decides who is in your dataset. An `INNER JOIN` returns only customers that have at least one matching order, so customers who never ordered vanish, and those are often the cases a churn or conversion model most needs. A `LEFT JOIN` keeps every row of the left table and fills the right-hand columns with `NULL` when nothing matches. `NULL` then flows into the aggregates in a specific way: `COUNT(o.order_id)` counts non-null values and gives 0, `COUNT(*)` counts rows and gives 1, and `SUM` over no values gives `NULL`, not 0, which is why the demo wraps it in `COALESCE(SUM(o.amount), 0)`.

| Clause | Purpose |
|--------|---------|
| `SELECT ... FROM` | columns and table |
| `WHERE` | filter rows **before** grouping |
| `JOIN ... ON` | combine tables (`INNER` = matches only, `LEFT` = keep all left rows) |
| `GROUP BY` + `COUNT/SUM/AVG/MAX` | one row per group → features |
| `HAVING` | filter groups **after** grouping |
| `ORDER BY`, `LIMIT` | sort and cut |
| Window functions `OVER (PARTITION BY ... ORDER BY ...)` | running totals, ranks, lags, without collapsing rows |

## Worked example: three customers by hand

Take three customers and four orders, with a cut-off of 2025-06-01. Customer 1 ordered 50 on 2025-02-10, 30 on 2025-04-02 and 20 on 2025-06-15. Customer 2 ordered 80 on 2025-05-20. Customer 3 never ordered. The join condition admits three of the four orders, because the one on 2025-06-15 is after the cut-off.

Trace the query in evaluation order. `FROM customers` supplies 3 rows. The `LEFT JOIN` attaches two orders to customer 1 and one to customer 2, and gives customer 3 a single row whose order columns are all `NULL`, for 4 joined rows. `WHERE` keeps all of them, since all three customers signed up before the cut-off. `GROUP BY` collapses the 4 rows into 3 groups, and the aggregates are computed per group: for customer 3, `COUNT(o.order_id)` skips the `NULL` and returns 0, while `SUM` and `MAX` have nothing to work on and return `NULL`.

| customer_id | n_orders | total_spent | last_order |
|---|---|---|---|
| 1 | 2 | 80 | 2025-04-02 |
| 2 | 1 | 80 | 2025-05-20 |
| 3 | 0 | NULL | NULL |

Now move the date condition from `ON` to `WHERE`, which looks equivalent. Customer 3's joined row has `o.order_date = NULL`, the comparison `NULL < '2025-06-01'` is not true, and the row is filtered out: the result has two customers and the `LEFT JOIN` has quietly become an inner join. A condition on the right-hand table belongs in `ON`, or in a subquery that filters that table before the join, which is how the demo does it. Drop the condition altogether and customer 1 gets 3 orders and 100 spent, including an order from the future.

A second trap appears with two one-to-many tables. Suppose customer 1 also has 2 support tickets and you add `LEFT JOIN tickets t ON t.customer_id = c.customer_id`. Each of the 2 orders pairs with each of the 2 tickets, giving 4 rows, and the query reports 4 orders and 160 spent. This is **fan-out**. The demo avoids it by aggregating tickets to one row per customer in a `WITH` clause first, then joining that.

## Avoiding time leakage

A model that predicts whether a customer will order in the next 90 days is trained on past examples, and for each example the features must contain only what was known at that example's cut-off date. Anything later is **leakage**: information from the future that will not exist when the model is used. The demo fixes the cut-off at 2025-03-01, builds features from orders and tickets strictly before it, and builds the label from orders in the 90 days after it. Of its 200 customers, 150 ordered in that window and 50 did not.

The filter on event dates is the visible part. The harder leaks are columns that are overwritten in place. A `customers.total_spent` column maintained by the application, a `status` field that now says "cancelled", or a `last_login` timestamp all reflect today, not the cut-off, and no `WHERE` clause can rewind them. Build features from append-only event tables (orders, logins, tickets), where each row has its own timestamp, and treat any mutable column as suspect. The symptom of a leak is a validation score that is too good and a production score that is not.

## Window functions

`GROUP BY` returns one row per group, which destroys the individual rows. A **window function** computes an aggregate over a set of related rows and keeps every row. `PARTITION BY` defines the set, and `ORDER BY` inside `OVER` defines an order within it, which turns a sum into a running sum.

```sql
SELECT customer_id, order_date, amount,
       SUM(amount) OVER (PARTITION BY customer_id ORDER BY order_date) AS running_total,
       RANK() OVER (PARTITION BY customer_id ORDER BY amount DESC)     AS amount_rank
FROM orders;
```

For customer 7 the demo prints orders of 65.96, 15.99 and 174.91 with running totals of 65.96, 81.95 and 256.86, and the 174.91 order has `amount_rank` 1. Window functions are how you compute the gap since the previous order (`LAG`), the first event per user (`ROW_NUMBER`), or a 30-day rolling spend. A running total is also leakage-safe by construction: each row sees only itself and the rows before it in the ordering.

## From SQL to pandas safely

`pd.read_sql` runs a query and returns the result as a DataFrame. Values that vary, such as a country or a cut-off date, must be passed as **parameters**, separately from the SQL text:

```python
import sqlite3, pandas as pd
con = sqlite3.connect("shop.db")
df = pd.read_sql("SELECT * FROM orders WHERE country = ?", con, params=("PE",))   # parameterised: no injection
```

The reason is **SQL injection**. If you build the query with an f-string and the value is `PE' OR '1'='1`, the text sent to the database is `WHERE country = 'PE' OR '1'='1'`, a condition that is true for every row. The demo runs both versions: the f-string query returns all 200 customers and the parameterised one returns 0, because the driver sends the value as data and the database never parses it as SQL. Placeholder syntax depends on the driver: `?` or `:name` for `sqlite3`, `%s` for `psycopg2`. Parameters can stand for values only; a table or column name chosen at run time has to be checked against a fixed list in your code.

Two costs matter once tables are large. `read_sql` loads the entire result into memory, so aggregate in the database and select only the columns you need; `SELECT *` on a wide table transfers data you then discard. For results that still do not fit, `chunksize=` returns an iterator of DataFrames. And a filter on a column without an index reads the whole table; SQLite's `EXPLAIN QUERY PLAN` reports `SCAN orders` in that case, and other databases have an equivalent `EXPLAIN`.

## What engineers get wrong first

The first mistake is not counting rows. After every join, compare the row count with the number of entities you expect: more rows means fan-out, fewer means an inner join or a `WHERE` on the right-hand table dropped someone. The demo's feature table has shape `(200, 6)` for 200 customers, which is the check passing. The second is reading `NULL` as zero or as false. `NULL` means unknown, any comparison with it yields unknown, and `WHERE x <> 'PE'` therefore excludes rows where `x` is `NULL`.

The third is running a heavy analytical query against the database that serves the application. A full-table aggregation competes with user requests for the same disks and locks. Use a read replica or the analytics warehouse, and ask before you run anything long on a system you do not own.

## In production

Getting the cut-off right for one date is manageable by hand. Training data usually needs a different cut-off for every row, the moment each prediction would have been made, and that is the problem feature stores exist to solve. Feast, an open-source feature store, exposes `get_historical_features`: you pass a table of entities with one event timestamp per row, and for each row it joins the latest feature values recorded at or before that timestamp, within a configured time-to-live. Its documentation calls this a point-in-time join. The same definition then serves the latest values at prediction time, which removes one source of disagreement between training and serving. Whether or not you adopt such a tool, write every feature query with an explicit "as of" timestamp parameter, and reject any feature that cannot be expressed that way.

## Exercises

1. Run the demo, then add a feature "number of support tickets in the last 90 days before the cut-off". Check that the feature table still has 200 rows.
2. Rewrite the RFM query with a window function (`LAG`) to compute each customer's average number of days between orders.
3. Point `pd.read_sql` at a Postgres database with SQLAlchemy (`create_engine("postgresql://...")`). Which placeholder style does your driver use?
