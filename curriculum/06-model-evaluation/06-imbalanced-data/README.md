---
title: Imbalanced Data
order: 6
summary: When positives are rare - the right metrics, class weights, random over/under-sampling, SMOTE from scratch, and threshold moving.
level: intermediate
minutes: 40
why: Fraud, disease, churn and defects are rare by nature. A model can reach 99% accuracy by never predicting the rare class - and be worthless. Handling imbalance is essential for most real classification problems.
background: SMOTE (Chawla et al., 2002) is the best-known oversampling method. Cost-sensitive learning and threshold moving are older and often just as effective.
use_cases:
  - Fraud detection (≪1% fraud)
  - Medical diagnosis of rare conditions
  - Predictive maintenance (failures are rare)
  - Spam detection (moderately imbalanced)
where_used:
  - 04-spam-detector
  - 02-titanic-survival
code:
  - mlscratch/metrics.py:precision_recall_curve
  - mlscratch/model_selection.py:StratifiedKFold
demo: demo.py
workflow: |
  flowchart LR
    A[Rare positive class] --> B[Stratified splits]
    B --> C[Metric: recall, precision, F1, PR-AUC]
    C --> D{Fix}
    D --> E[Class weights in the loss]
    D --> F[Resample TRAIN only: under / over / SMOTE]
    D --> G[Move the decision threshold]
    E & F & G --> H[Compare on an untouched, imbalanced test set]
---

When 3% of rows are positive, a model that always predicts negative is 97% accurate and finds nothing. Fraud, disease, churn and machine failure are all rare, so most classification problems worth solving are imbalanced. The imbalance causes two separate problems: the usual metric stops measuring what you care about, and the usual threshold of 0.5 sits in the wrong place. Fix them in that order, because you cannot judge a remedy with a broken metric.

## Step 1: measure correctly

Accuracy is dominated by the majority class, so replace it with metrics that describe the positives: recall (the fraction of positives found), precision (the fraction of flagged rows that are positive), F1, and the area under the precision-recall curve. A random ranking has a precision equal to the positive rate at every recall, so on data with 3% positives a PR-AUC of 0.03 is the floor, where the ROC-AUC floor is 0.5.

The number of positives, not the number of rows, sets how precise your estimates are. The demo's test set has 1,800 rows and 53 positives. One positive is worth 1.9 points of recall, and a measured recall of 0.36 has a standard error of $\sqrt{0.36 \times 0.64 / 53} \approx 0.07$. Use stratified splits so that every fold receives its share of the positives; with 125 positives in 4,200 training rows, stratified 5-fold gives each fold 25. Keep the validation and test sets at the natural class ratio. A test set balanced to 50/50 reports a precision the model will never reach in production, because precision depends on the base rate.

## Step 2: change the training signal

A model trained on imbalanced data minimises a loss in which positives contribute 3% of the terms, so it learns that predicting a low probability everywhere is cheap. Three techniques change that balance. **Class weights** multiply each row's loss by a weight inversely proportional to its class frequency:

$$
w_k = \frac{n}{K\,n_k}
$$

with $n$ rows, $K$ classes and $n_k$ rows in class $k$. For the demo's training set, $w_{pos} = 4{,}200 / (2 \times 125) = 16.8$ and $w_{neg} = 4{,}200 / (2 \times 4{,}075) = 0.515$. One missed positive now costs as much as 32.6 misclassified negatives, which is the ratio of the class counts, so both classes carry equal total weight. No row is added or removed.

Resampling reaches a similar balance by changing the rows. **Random undersampling** drops majority rows until the classes match: training gets faster and 3,950 of 4,075 negatives are thrown away. **Random oversampling** duplicates minority rows, which for a model trained by gradient descent acts like a larger weight on them; a flexible model can memorise the duplicates. **SMOTE** (Chawla et al., 2002) creates synthetic minority rows by interpolation. For a minority point $x_i$, pick one of its $k$ nearest minority neighbours $x_{nn}$ and a random $u$ in $[0, 1]$:

$$
x_{new} = x_i + u\,(x_{nn} - x_i), \qquad u \sim U(0,1)
$$

With $x_i = (1, 2)$, $x_{nn} = (3, 6)$ and $u = 0.25$, the new point is $(1.5, 3)$, a quarter of the way along the segment between them. SMOTE assumes the segment between two positives contains positives. That fails when the classes overlap, and interpolation has no meaning for categorical features.

Apply any resampling to the training fold only. Resampling before the split places copies or interpolations of validation rows into training, and the validation score then measures recognition of rows the model has already seen.

## Step 3: move the threshold

A model trained on imbalanced data often ranks rows well and still flags almost nothing, because its probabilities are low and 0.5 is far above most of them. The ranking is the hard part and it is already done. Choose the threshold on validation data, either the one that maximises F1 or the one that minimises a cost you can write down, and apply it to the scores. Nothing is retrained.

For logistic regression, resampling and threshold moving are close to the same operation. Keeping each negative with probability $\beta$ leaves the positives unchanged and multiplies the number of negatives by $\beta$, so the odds the model learns are the true odds divided by $\beta$. Balancing the demo's data uses $\beta = 125 / 4{,}075 = 0.031$. A resampled-model probability of 0.5 is odds of 1, which corresponds to true odds of 0.031 and a true probability of 0.030. Training on balanced data and cutting at 0.5 is therefore roughly the original model cut at the base rate. The practical consequence is that probabilities from a model trained on resampled or reweighted data are not calibrated. Convert them back with $\text{odds} = \beta \times \text{odds}_s$ before using them as probabilities.

## Worked example

The demo generates 6,000 rows with overlapping classes and about 3% positives, trains logistic regression on 4,200 of them under each strategy, and scores the same 1,800-row test set.

| Strategy | Recall | Precision | F1 | AUC | Accuracy |
|----------|-------:|----------:|---:|----:|---------:|
| baseline, threshold 0.5 | 0.132 | 0.583 | 0.215 | 0.907 | 0.972 |
| random undersampling | 0.868 | 0.119 | 0.210 | 0.907 | 0.808 |
| random oversampling | 0.830 | 0.126 | 0.218 | 0.907 | 0.825 |
| SMOTE | 0.811 | 0.130 | 0.225 | 0.908 | 0.835 |
| baseline, threshold 0.17 | 0.358 | 0.275 | 0.311 | 0.907 | 0.953 |

Read the baseline row first. It finds 7 of 53 positives and flags 12 rows in total, so recall is $7/53 = 0.132$ and precision is $7/12 = 0.583$. Its accuracy of 0.972 is one tenth of a point above the 0.971 of predicting negative everywhere. Now read the AUC column: 0.907 or 0.908 in every row. No strategy improved the ranking. Each one moved the operating point along the same curve. The three resampling strategies moved it a long way, to about 0.85 recall and 0.12 precision, where 7 of every 8 flagged rows are false alarms. The threshold chosen for F1 on a validation split, 0.17, lands between the extremes and has the best F1, 0.311.

## What it costs and where it breaks

None of these techniques adds information about the positive class. If 125 positives are too few to learn the boundary, the remedy is more positives or better features. Undersampling raises variance by discarding rows. Oversampling and SMOTE multiply the training set, here from 4,200 to 8,150 rows, and with it the training time. Threshold moving depends on the scores keeping their meaning, so the threshold must be chosen again whenever the model is retrained or the base rate in production shifts.

The first-time mistakes are consistent. Resampling the whole dataset before splitting produces scores that collapse in production. Evaluating on a balanced test set does the same more quietly. Selecting the technique by accuracy picks the baseline every time, as the table shows. Selecting by recall alone picks undersampling at 12% precision. Decide first what a missed positive and a false alarm cost, and select by that.

## In production

Library support matches the two safe paths. scikit-learn's `class_weight="balanced"` computes exactly `n_samples / (n_classes * np.bincount(y))`, the formula above, and applies it inside the loss, so nothing can leak across folds. The imbalanced-learn library provides `SMOTE` and the random samplers together with its own `Pipeline` class, which runs samplers during `fit` and skips them during `predict`; that is what keeps resampling inside each training fold under cross-validation. The original SMOTE paper itself evaluated the method in combination with undersampling of the majority class, not alone. Start with class weights or the unmodified model plus a tuned threshold. Reach for SMOTE only if it beats those on PR-AUC measured on untouched folds, and only inside an imbalanced-learn pipeline.

## Exercises

1. Run the demo: which technique gives the best F1? the best recall?
2. Combine SMOTE with threshold moving.
3. Why does resampling before splitting leak information? Demonstrate it.
