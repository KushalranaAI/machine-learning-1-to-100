---
title: Data Validation & Quality Checks
order: 5
summary: Write explicit expectations about your data - schema, ranges, uniqueness, allowed values, freshness and distribution drift - and fail loudly when they break.
level: intermediate
minutes: 30
why: Data pipelines break silently - a column changes units, an upstream system starts sending nulls, a category is renamed. Validation catches these before they poison training or production predictions.
background: Software engineering has unit tests; data teams adopted the same idea as "data contracts" and tools like Great Expectations (2017), pandera and TensorFlow Data Validation.
use_cases:
  - Guarding a training pipeline against bad input files
  - Checking production inputs before predicting (train/serve skew)
  - Detecting data drift over time
where_used:
  - 02-titanic-survival
demo: demo.py
workflow: |
  flowchart LR
    A[New data batch] --> B[Schema: columns & dtypes]
    B --> C[Values: ranges, allowed sets, nulls]
    C --> D[Uniqueness & row counts]
    D --> E[Distribution vs reference: drift]
    E -->|all pass| F[Train / predict]
    E -->|fail| G[Stop + alert with a clear report]
---

A data pipeline fails differently from code. When an upstream team switches a column from years to months, renames a category or starts sending nulls, nothing crashes: the job finishes, the model trains or predicts, and the numbers are wrong. **Data validation** is a set of explicit, executable expectations about a batch of data, run before the batch is used, so that the failure happens at the entrance with a message instead of in the predictions.

## Types of checks

Checks run from structural to statistical, and a failure at an early level makes the later ones meaningless: there is no point comparing the distribution of a column that is absent. **Schema** checks confirm that the expected columns exist with the expected dtypes. **Completeness** checks bound the share of nulls; for a key the bound is zero, and for an optional field it is a tolerance, 10% for age in the demo. **Validity** checks constrain single values: a range, an allowed set, a date that is not in the future.

The remaining checks look at the batch as a whole. **Uniqueness** of keys protects every later join from the row multiplication shown in the previous lesson. **Consistency** checks relate columns to each other. **Volume and freshness** checks catch the most common pipeline failure, a partial or stale load, which passes every per-row check because each row that did arrive is fine. **Distribution** checks compare the batch with a reference, usually the training data, and catch changes that leave every value individually valid.

| Check | Example |
|-------|---------|
| **Schema** | columns present, dtypes as expected |
| **Completeness** | `customer_id` never null; `age` under 10% null |
| **Validity** | `0 < age < 110`; `plan ∈ {basic, premium, enterprise}`; dates not in the future |
| **Uniqueness** | `customer_id` is unique |
| **Consistency** | `end_date ≥ start_date`; totals add up |
| **Volume / freshness** | row count within ±20% of yesterday; newest record under 24 h old |
| **Distribution drift** | mean, quantiles or category shares close to the training data |

The demo corrupts a clean batch in three ways: ages multiplied by 12 in 21 rows (someone sent months), one duplicated id and a new plan name, `Platinum`. The validator reports three failures, among them "20 values above 110". Twenty, not 21, because one of the corrupted ages was 6 and became 72, which is inside the allowed range. A range check cannot see corruption that stays in range. That gap is what distribution checks are for.

## Measuring drift

**Drift** is a change in the distribution of a feature between a reference sample and a current one. A model learned its mapping on the region of inputs it saw during training. When the inputs move, predictions come from extrapolation, and the labels that would reveal the error arrive days or months later, so drift in the inputs is the earliest warning available. The **Population Stability Index** measures it for one feature. Cut the reference into bins, usually its deciles, and let $p_b$ be the share of the reference in bin $b$ and $q_b$ the share of the current batch:

$$
PSI = \sum_b (p_b - q_b)\,\ln\frac{p_b}{q_b}
$$

Each term is non-negative, because the two factors always have the same sign, so the index is zero only when every share matches. It equals the sum of the two Kullback-Leibler divergences, $KL(p\,\|\,q) + KL(q\,\|\,p)$, which makes it symmetric in the two samples. The usual reading, below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 a large shift, is a convention from credit-risk scorecards and not a statistical test. In the demo a fresh sample of 400 incomes from the same distribution scores 0.041 and a second sample with every income multiplied by 1.35 scores 0.409. For a categorical feature, compare the share of each category directly and flag any category the training data never contained, since an encoder fitted in training has no column for it.

## Worked example: PSI on three bins

Let the reference shares be $p = (0.5, 0.3, 0.2)$ and the current shares $q = (0.4, 0.3, 0.3)$: a tenth of the population has moved from the first bin to the third. The first term is $0.1 \times \ln(0.5/0.4) = 0.1 \times 0.2231 = 0.0223$. The second is zero. The third is $(-0.1) \times \ln(0.2/0.3) = (-0.1)(-0.4055) = 0.0405$. The index is $0.0629$, "stable" by the rule of thumb. The third bin contributes almost twice as much as the first for the same absolute shift, because the logarithm weighs relative change and 0.1 is a larger fraction of 0.2 than of 0.5.

Now the step that the thresholds hide. Two samples from the same distribution do not score zero, because the bin shares are estimates. For $B$ bins, a reference of $n$ rows and a current batch of $m$ rows, the expected index under no drift is approximately $(B - 1)\left(\frac{1}{n} + \frac{1}{m}\right)$. With $B = 10$, $n = 600$ and $m = 400$ that is $9 \times (1/600 + 1/400) = 0.0375$, which puts the demo's 0.041 inside the range of sampling noise: it is not a small drift. With a current batch of 100 rows the expected value is 0.105, and in a simulation about half of all clean batches exceed the 0.1 threshold. The standard thresholds assume batches of thousands of rows; for smaller ones, use fewer bins or calibrate the threshold on past batches.

## Make checks code

A check in a notebook runs once. A check in the pipeline is a function that runs at the start of every training and prediction job, with the expectations declared as data. In the demo, `SCHEMA` maps each column to its rules (`dtype`, `min`, `max`, `allowed`, `unique`, `nullable`, `max_null_frac`) and `validate(df)` returns a list of failure messages. Two design choices are worth copying. The function collects every failure instead of stopping at the first, so one run shows the full extent of the damage. And the rules are a dictionary, not code, so a change to an expectation appears in review as a one-line diff.

What happens on failure is a policy you set per check. For training, stop: a model fitted on a broken batch is worse than yesterday's model. For serving, a row that fails validity gets a fallback answer, while batch-level drift raises an alert and does not block traffic. Three libraries implement the pattern at scale. **pandera** declares DataFrame schemas as Python classes, **Great Expectations** stores suites of expectations and renders reports, and **TFDV** (TensorFlow Data Validation) infers a schema from computed statistics and compares batches against it. A function like the demo's is enough for one table; adopt a library when the number of tables grows.

## What it costs and where it breaks

Every check is a threshold that someone chose, and every threshold produces false alarms. A volume check of ±20% fires on each public holiday. Alerts that fire weekly without cause get muted, and a muted check protects nothing. Start with checks whose failure always demands action, such as a missing column, a null key or a duplicated key, and add statistical checks only with thresholds calibrated on historical batches.

PSI has two specific weaknesses. An empty bin makes the logarithm infinite, so implementations add a small constant to every share; the demo adds $10^{-6}$. A bin holding 10% of the reference and none of the current batch then contributes $0.1 \times \ln(0.1/10^{-6}) = 1.15$, and with a constant of $10^{-4}$ it would contribute 0.69, so an arbitrary constant decides the result. PSI is also univariate. It cannot see a change in the relationship between two features, or between the features and the target, while each marginal distribution stays put; detecting that requires labels and monitoring of the model's error.

## What engineers get wrong first

The first mistake is validating only the training data. The batch that breaks a model in production is a serving batch, and the difference between the two paths, **training-serving skew**, is invisible unless the same schema runs on both. The second is deriving ranges from the observed minimum and maximum of one sample. Such a check fails on the next legitimate record-high value. Write validity rules from domain constraints (an age is between 1 and 110) and leave the observed spread to the drift checks.

The third is repairing instead of reporting. A validation step that silently drops invalid rows changes the population the model sees and hides the upstream fault; count the rejected rows and fail when the share passes a limit. The fourth is checking too late. Imputation removes nulls and clipping removes impossible values, so a completeness or range check placed after cleaning always passes. Validate the raw batch at the boundary, before any transformation.

## In production

TensorFlow Data Validation is the open-source form of the validation system Google runs inside its TFX pipelines, described by Breck et al. in "Data Validation for Machine Learning" (SysML 2019). Its design answers the costs above. The schema is not written from scratch: the tool computes statistics on the training data and infers a schema, which an engineer then reviews and edits, so expectations start from evidence and end as a decision. The same schema is applied to serving data, with explicit detection of training-serving skew. The structure is worth copying without the tool. Keep one versioned schema per dataset, generate its first draft from data, review changes to it like code, and run it on both the training path and the prediction path.

## Exercises

1. Run the demo, then break the data on purpose (for example, multiply ages by 12) and confirm the right check fails. Which corrupted rows does it miss, and which check would catch them?
2. Add a "no future dates" check for `signup_date`.
3. Compute PSI between two months of a feature you care about. Then compute the noise floor $(B-1)(1/n + 1/m)$ for your sample sizes and compare.
