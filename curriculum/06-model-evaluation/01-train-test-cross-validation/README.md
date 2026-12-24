---
title: Train/Test Splits & Cross-Validation
order: 1
summary: Hold-out splits, stratification, k-fold and stratified k-fold, time-series splits, group splits, nested CV - and the leakage they prevent.
level: beginner
minutes: 35
why: Training error is always optimistic. Without a clean estimate of performance on unseen data you can't compare models, tune hyper-parameters or know whether the model is ready for production.
background: Cross-validation was formalised by Stone (1974) and Geisser (1975). k-fold CV became the default model-selection tool in the 1990s.
use_cases:
  - Estimating generalisation error
  - Comparing algorithms and feature sets
  - Tuning hyper-parameters without touching the test set
where_used:
  - 01-house-prices
  - 02-titanic-survival
  - 04-spam-detector
code:
  - mlscratch/model_selection.py:train_test_split
  - mlscratch/model_selection.py:KFold
  - mlscratch/model_selection.py:StratifiedKFold
  - mlscratch/model_selection.py:cross_val_score
demo: demo.py
widgets:
  - cross-validation
workflow: |
  flowchart TD
    A[All data] --> B[Test set 15-20%: lock it away]
    A --> C[Development set]
    C --> D[k-fold CV: k models, k validation scores]
    D --> E[mean ± std → choose model]
    E --> F[Refit on all development data]
    F --> G[Evaluate ONCE on test]
---

A model's score on the rows it was fitted to measures memory, not prediction. A 1-nearest-neighbour classifier scores 100% on its own training set by construction, because every row is its own nearest neighbour, and it may score far lower on new rows. Every comparison between models, every tuning decision and every decision to ship needs an estimate of error on rows the model has never seen. How you split the data decides whether that estimate can be trusted.

## Hold-out split

A **hold-out split** shuffles the rows once and cuts them into parts with different jobs. The **training set** is what `fit` sees. The **validation set** is what you use to choose between models and settings. The **test set** is used once, at the end, to produce the number you report. Three jobs need three sets because every choice made by looking at a score fits that score a little. After fifty rounds of "change something, check validation", the validation score is the best of fifty noisy numbers and is biased upward. The test set stays honest only while no decision depends on it.

Common proportions are 60/20/20, or 80/20 with cross-validation inside the 80. `train_test_split` in this repository defaults to `test_size=0.25` and shuffles before cutting. For classification, pass `stratify=y`. **Stratification** splits each class separately, so every part keeps the class proportions of the whole. Without it, a class that makes up 5% of 200 rows has 10 rows in total, and a random 40-row test set may receive anywhere from none to five of them.

The weakness of a single split is noise. Accuracy measured on $m$ test rows has a standard error of about $\sqrt{p(1-p)/m}$, where $p$ is the true accuracy. With $p = 0.96$ and $m = 30$ that is $\sqrt{0.96 \times 0.04 / 30} \approx 0.036$. Two models that differ by 3 points on such a split cannot be told apart.

## k-fold cross-validation

**k-fold cross-validation** removes the dependence on one cut. Split the development data into $k$ equal parts called **folds**. For each fold in turn, fit a fresh copy of the model on the other $k-1$ folds and score it on the fold that was left out. Every row is used for validation exactly once and for training $k-1$ times. The estimate is the mean of the $k$ scores:

$$
\text{CV}_k = \frac{1}{k}\sum_{i=1}^k \text{score}(\text{model trained without fold } i,\ \text{fold } i)
$$

Report the standard deviation of the $k$ scores next to the mean. A model at $0.91 \pm 0.01$ and one at $0.92 \pm 0.04$ are not distinguishable, and the second is the less stable of the two.

The choice of $k$ trades three things against each other. Each model trains on a fraction $(k-1)/k$ of the data, 80% at $k = 5$ and 90% at $k = 10$, and a model trained on less data is usually a little worse, so a small $k$ makes the estimate pessimistic. Cost grows linearly, at $k$ fits per candidate. **Leave-one-out** cross-validation sets $k = n$: it trains on nearly everything, but needs $n$ fits and scores each model on a single row. Use $k = 5$ or $10$ unless you have a reason not to; Hastie, Tibshirani and Friedman make the same recommendation in *The Elements of Statistical Learning* (section 7.10).

In this repository, `cross_val_score(model, X, y, cv=5)` calls `model.clone()` for every fold, so no fitted state survives from one fold to the next. An integer `cv` builds a shuffled `KFold` with a fixed seed, which is not stratified. For classification, pass `cv=StratifiedKFold(5, random_state=0)` yourself.

## Special splits

Plain k-fold assumes the rows are exchangeable: any row could equally have landed in training or in validation. When the data has structure, a random split lets information cross from training to validation that will not be available in production, and the score comes out too high. The fix is always the same: make the split imitate the way the model will meet new data.

Three structures cover most cases. With a rare class, a random fold may contain one positive or none, so recall on that fold is undefined or takes only the values 0 and 1. With time-ordered data, the deployed model predicts the future from the past, while a random split trains on Friday to predict Thursday; **forward chaining** trains on the first $t$ blocks and validates on block $t+1$, then grows the window. With several rows per entity (visits per patient, sessions per user), rows from one entity are near-duplicates, and a model can score well by recognising the entity instead of learning the signal; a **group** split keeps all rows of an entity in the same fold.

| Data | Split | Why |
|------|-------|-----|
| imbalanced classes | **stratified** k-fold | every fold has positives |
| time series | **forward-chaining** (expanding window) | never train on the future |
| repeated entities (patients, users) | **group** k-fold | the same person can't be in train and validation |
| small data + tuning | **nested** CV | inner loop tunes, outer loop evaluates the tuning procedure |

## Leakage through preprocessing

**Leakage** means information from validation or test rows reaches the training step. A correct split does not prevent it if a step before the split has already read every row. Any step that learns from data is part of the model: the scaler's mean and standard deviation, the imputer's median, the list of selected features, the target-encoding table. Each must be fitted on the training fold only and then applied, unchanged, to the validation fold.

The size of the damage depends on how much the step learns. A leaked scaler mean shifts scores slightly. Leaked feature selection can invent a result from nothing. The demo builds 100 rows with 2,000 columns of pure noise and random labels, so the true accuracy of any classifier is 50%. Selecting the 20 columns with the highest F-statistic on all 100 rows and then cross-validating a logistic regression reports 0.840. Putting the same selection inside a `Pipeline` reports 0.500. Among 2,000 noise columns, some correlate with the labels by chance on these particular rows, and the selection step read the labels of the validation rows when it picked them. *The Elements of Statistical Learning* (section 7.10.2) documents this mistake in published studies.

`Pipeline` with `cross_val_score` prevents it mechanically: the whole pipeline is cloned and refitted per fold, so the selector and scaler only ever see training rows.

## Worked example

The demo's last experiment cross-validates a pipeline of `StandardScaler` and 7-nearest-neighbours on 500 rows with `StratifiedKFold(5)`. Each fold validates on 100 rows and trains on 400. The five scores are 0.98, 0.99, 0.99, 0.97 and 0.99, which is 98, 99, 99, 97 and 99 correct out of 100. The mean is $4.92 / 5 = 0.984$. The deviations from the mean are $-0.004$, $0.006$, $0.006$, $-0.014$ and $0.006$; their squares sum to $0.00032$, so the standard deviation is $\sqrt{0.00032 / 5} = 0.008$. You report $0.984 \pm 0.008$.

The first experiment shows why the extra fits are worth it. On Iris (150 rows), thirty different random 80/20 splits of the same 5-nearest-neighbour model give accuracies between 0.90 and 1.00, with mean 0.964 and standard deviation 0.032, close to the 0.036 predicted by the formula above. Thirty repetitions of 5-fold cross-validation give $0.965 \pm 0.007$. The model and the data did not change. A single split moves by 10 points with the seed; the 5-fold mean moves by under 1.

The second experiment shows stratification on 200 rows with 12 positives. `KFold` puts 2, 4, 1, 2 and 3 positives in the five validation folds. `StratifiedKFold` puts 3, 3, 2, 2 and 2.

## What it costs and where it breaks

Cross-validation multiplies training cost by $k$, and a search over 50 candidates with 5 folds is 250 fits. When data is plentiful the multiplication buys nothing: with 100,000 validation rows, the standard error of an accuracy near 0.96 is $\sqrt{0.96 \times 0.04 / 100{,}000} \approx 0.0006$, so one split already resolves differences of a fifth of a point. Use k-fold when rows are scarce, and a single large validation set when fits are slow and rows are cheap.

Cross-validation estimates performance on new rows drawn from the same distribution as the development data. It says nothing about a distribution that moves after deployment, and no splitting scheme can.

Three mistakes are common on a first project. Comparing two models on different fold assignments adds split noise to the comparison; give both the same splitter object with a fixed `random_state`. Checking the test set after each change turns it into a second validation set. Treating one of the $k$ fold models as the final model wastes data; cross-validation scores a procedure, and the model you ship is that procedure refitted on all development rows.

## In production

scikit-learn's `cross_val_score` shows how much the default matters. Its documentation states that an integer `cv` uses `StratifiedKFold` when the estimator is a classifier and `KFold` otherwise, and that both are created with `shuffle=False`. For a regression table sorted by date or by region, the folds are therefore contiguous blocks, and each model is validated on a block unlike anything it trained on. The library also ships `TimeSeriesSplit` and `GroupKFold` for the structured cases above, but it cannot know which one your data needs. Always pass an explicit splitter object with a fixed `random_state`, chosen to match how rows arrive in production, and put every fitted preprocessing step inside the `Pipeline` you hand to it.

## Exercises

1. In the widget, switch between schemes and count how often each sample is used for validation.
2. Run the demo: compare the spread of hold-out estimates vs 5-fold CV estimates over many random seeds.
3. Show that feature selection before CV inflates the score on pure-noise data.
