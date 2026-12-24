---
title: Classification Metrics
order: 3
summary: Confusion matrix, accuracy, precision, recall, F1, ROC curve and AUC, precision-recall curve, log-loss, calibration, and multi-class averaging.
level: beginner
minutes: 45
why: "\"95% accurate\" means nothing if 95% of emails are not spam. The confusion matrix and the metrics built on it tell you what kinds of mistakes a model makes - and the threshold lets you choose which mistakes you can afford."
background: Precision and recall come from information retrieval (1950s-60s). ROC analysis was developed for radar signal detection in WWII and adopted by medicine and then ML.
use_cases:
  - Spam, fraud and disease detection (rare positives)
  - Ranking problems (AUC measures ranking quality)
  - Choosing an operating threshold from business costs
where_used:
  - 02-titanic-survival
  - 04-spam-detector
  - 05-digit-recognizer
code:
  - mlscratch/metrics.py:confusion_matrix
  - mlscratch/metrics.py:precision_score
  - mlscratch/metrics.py:roc_curve
  - mlscratch/metrics.py:roc_auc_score
  - mlscratch/metrics.py:log_loss
demo: demo.py
widgets:
  - roc
workflow: |
  flowchart LR
    A[Model scores / probabilities] --> B[Choose threshold t]
    B --> C[Confusion matrix TP FP FN TN]
    C --> D[precision, recall, F1, accuracy]
    A --> E[Sweep all thresholds]
    E --> F[ROC curve + AUC, PR curve]
    D & F --> G[Pick t from the cost of FP vs FN]
---

A classifier that never flags anything is 90.6% accurate on a dataset where 9.4% of rows are positive. Accuracy counts both kinds of mistake as one and hides which kind the model makes. The confusion matrix separates them, the metrics built on it each answer one question about them, and the decision threshold lets you trade one kind of mistake for the other.

## The confusion matrix

A binary classifier's predictions fall into four cells. A **true positive** (TP) is a positive row predicted positive. A **false negative** (FN) is a positive row the model missed. A **false positive** (FP) is a negative row flagged by mistake, and a **true negative** (TN) is a negative row left alone. The **confusion matrix** is the table of these four counts, and every threshold-based metric is a ratio of its cells.

The metrics differ in their denominator, which is the population they describe. **Precision** divides TP by everything the model flagged, so it describes the flagged rows. **Recall** divides TP by everything that was really positive, so it describes the positives. Neither uses TN, which is why both stay informative when negatives outnumber positives a thousand to one and accuracy does not. **F1** is the harmonic mean of the two. A harmonic mean is pulled toward the smaller value: precision 1.0 with recall 0.1 gives an arithmetic mean of 0.55 and an F1 of $0.2 / 1.1 = 0.18$.

| | predicted + | predicted − |
|-|-------------|-------------|
| **actual +** | TP (hit) | FN (miss) |
| **actual −** | FP (false alarm) | TN |

| Metric | Formula | Question it answers |
|--------|---------|--------------------|
| Accuracy | $\frac{TP+TN}{n}$ | how often are we right? (misleading when imbalanced) |
| **Precision** | $\frac{TP}{TP+FP}$ | when we say "positive", how often is it true? |
| **Recall** (sensitivity, TPR) | $\frac{TP}{TP+FN}$ | what fraction of real positives do we catch? |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | what fraction of negatives do we leave alone? |
| FPR | $\frac{FP}{FP+TN}$ | false-alarm rate |
| **F1** | $\frac{2PR}{P+R}$ | balance of P and R (harmonic mean punishes a low one) |
| $F_\beta$ | $\frac{(1+\beta^2)PR}{\beta^2P+R}$ | β > 1 favours recall |

Which metric leads depends on which error costs more. In cancer screening a missed case (FN) is far worse than a follow-up test, so recall leads. In a spam filter a deleted real email (FP) is worse than a spam message in the inbox, so precision leads.

## Worked example

The demo trains a logistic regression and scores 1,600 test rows, 150 of them positive. At a threshold of 0.5 the matrix is TN 1,434, FP 16, FN 31, TP 119. Accuracy is $(1{,}434 + 119) / 1{,}600 = 0.971$. Precision is $119 / (119 + 16) = 0.881$: of 135 flagged rows, 119 were right. Recall is $119 / 150 = 0.793$: the model missed 31 of 150 positives. F1 is $2 \times 0.881 \times 0.793 / (0.881 + 0.793) = 0.835$. The false-positive rate is $16 / 1{,}450 = 0.011$.

Compare with the model that always predicts negative: accuracy $1{,}450 / 1{,}600 = 0.906$, recall 0, precision undefined. Accuracy separates the two models by 6.5 points. Recall separates them by 79.

## Thresholds, ROC and AUC

Most classifiers output a score, and a **threshold** $t$ turns it into a label: positive when the score is at least $t$. Lowering $t$ flags more rows, so recall rises and precision usually falls. No single matrix describes the model; it describes the model at one threshold. The **ROC curve** shows all thresholds at once by plotting the true-positive rate (recall) against the false-positive rate as $t$ sweeps from high to low. The area under it, **AUC**, has an exact meaning:

$$
\text{AUC} = P(\text{score of a random positive} > \text{score of a random negative})
$$

Check it by hand. Three positives score 0.9, 0.7 and 0.4; three negatives score 0.8, 0.3 and 0.2. There are 9 positive-negative pairs. The positive at 0.9 beats all three negatives, the one at 0.7 beats two, the one at 0.4 beats two: 7 of 9 pairs are ordered correctly, so AUC is 0.778. A value of 0.5 is a random ranking and 1.0 is a perfect one. The demo confirms the identity on real scores: the trapezoid area and the fraction of correctly ordered pairs are both 0.9877.

AUC uses only within-class rates, so it does not change with class balance. That is also its weakness with rare positives. Take 1,000 positives among a million rows and an operating point with recall 0.80 and FPR 0.01, which looks excellent on a ROC plot. It yields 800 true positives and $0.01 \times 999{,}000 = 9{,}990$ false positives, a precision of 7.4%. When positives are rare, read the **precision-recall curve** and its area, average precision, instead.

## Log-loss and calibration

Thresholded metrics ignore how confident the model was. **Log-loss** scores the probabilities themselves:

$$
\text{log-loss} = -\frac1n\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big]
$$

where $p_i$ is the predicted probability of the positive class. Each row contributes minus the log of the probability given to the true class. A correct prediction at 0.6 costs $-\ln 0.6 = 0.51$, a wrong one at 0.6 costs $-\ln 0.4 = 0.92$, and a wrong one at 0.99 costs $-\ln 0.01 = 4.61$. A prediction of exactly 0 for the true class would cost infinity, so `log_loss` in this repository clips probabilities to $[10^{-15}, 1 - 10^{-15}]$, capping one row's cost at 34.5. Judge the value against the model that predicts the base rate for every row: at 9.4% positives that baseline scores 0.312, and the demo's model scores 0.080.

A model is **calibrated** if, among rows where it predicts about 0.8, about 80% are positive. Calibration and ranking are separate properties. Squaring every score leaves AUC unchanged, because the order is unchanged, and ruins calibration. Check calibration with a reliability plot, which bins the predictions and plots the observed positive rate per bin against the bin's mean prediction.

## Multi-class averaging

With $K$ classes you compute precision, recall and F1 once per class, treating that class as positive and the rest as negative, and then must combine $K$ numbers into one. The way you combine them decides whether small classes are visible in the result.

Take three classes with 90, 8 and 2 test rows and recalls of 1.0, 0.5 and 0.0. The **macro** average weights every class equally: $(1.0 + 0.5 + 0.0) / 3 = 0.50$. The **weighted** average weights each class by its row count: $(90 \times 1.0 + 8 \times 0.5 + 2 \times 0.0) / 100 = 0.94$. The **micro** average pools the counts of all classes before dividing, which for single-label problems equals accuracy, also 0.94 here. Macro says the model fails on two of three classes; weighted and micro say it is fine. Use macro when every class matters regardless of size. The functions in this repository accept `average="macro"` and `average="weighted"`.

## Choosing the threshold from costs

The default threshold of 0.5 is correct only when both errors cost the same. Let a false negative cost $c_{FN}$ and a false positive cost $c_{FP}$. For a row with calibrated probability $p$, predicting negative has an expected cost of $p\,c_{FN}$ and predicting positive has an expected cost of $(1-p)\,c_{FP}$. Predict positive when the first is larger, which rearranges to $p > t^*$ with

$$
t^* = \frac{c_{FP}}{c_{FP} + c_{FN}}
$$

When a miss costs 20 times a false alarm, $t^* = 1/21 = 0.048$. The demo applies these costs to its test scores. At 0.5 the cost is $20 \times 31 + 16 = 636$. Sweeping the threshold finds a minimum of 220 at $t = 0.10$, a 65% reduction from the same model. The empirical optimum differs from 0.048 because the model's probabilities are not perfectly calibrated, so sweep on validation data and use the formula as a sanity check. Choosing the threshold on the test set is a form of tuning on it; the reported cost is then optimistic.

## In production

scikit-learn's classifiers apply a fixed cut in `predict`: 0.5 on `predict_proba`, or 0 on `decision_function`. For years the library offered no supported way to change it, and teams wrapped models by hand. Version 1.5 (2024) added `TunedThresholdClassifierCV`, which chooses the threshold by cross-validation to optimise a metric you name, and `FixedThresholdClassifier` for a threshold you supply. The library treats the threshold as something to fit because the trained model and the operating point are separate decisions: retraining changes the ranking, and moving the threshold changes which errors you accept. Record the threshold with the model version, set it from error costs on validation data, and revisit it when the base rate of positives in production moves.

## Exercises

1. In the widget, lower the positive rate to 2% and see accuracy vs F1 diverge.
2. Run the demo and verify that AUC equals the fraction of correctly ordered (positive, negative) pairs.
3. Find the cost-optimal threshold when a missed fraud costs 50× a false alarm.
