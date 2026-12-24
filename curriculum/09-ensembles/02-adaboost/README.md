---
title: AdaBoost
order: 2
summary: Adaptive boosting - re-weight misclassified samples, weight each weak learner by its accuracy, and why it minimises exponential loss. SAMME for multi-class.
level: intermediate
minutes: 40
why: AdaBoost was the first practical boosting algorithm and the clearest illustration of the boosting idea - a sequence of weak learners, each fixing the mistakes of the previous ones, combined into a strong learner.
background: Freund and Schapire introduced AdaBoost in 1995 (Gödel Prize 2003), answering a theoretical question of whether "weak" learners can be boosted into strong ones. Friedman, Hastie and Tibshirani (2000) showed it is stagewise additive modelling with exponential loss. Viola-Jones face detection (2001) used it in every digital camera.
use_cases:
  - Face detection (Viola-Jones cascades)
  - Classification with simple, fast weak learners
  - Teaching boosting before gradient boosting
where_used:
  - 02-titanic-survival
prerequisites:
  - 08-classification/06-decision-trees
code:
  - mlscratch/ensemble.py:AdaBoostClassifier
demo: demo.py
cons:
  - Sensitive to noisy labels and outliers (they get exponentially large weights)
  - Sequential - can't be parallelised across rounds
workflow: |
  flowchart LR
    A[equal weights wᵢ = 1/n] --> B[fit stump on weighted data]
    B --> C[weighted error errₘ]
    C --> D[αₘ = log 1−err / err + log K−1]
    D --> E[up-weight misclassified: wᵢ ← wᵢ e^αₘ]
    E --> B
    D --> F[final: weighted vote Σ αₘ hₘ x]
---

Bagging improves strong, unstable models by averaging them. Boosting starts from the opposite end: a model so simple it is barely better than guessing, such as a one-split tree that scores 0.800 in the demo. AdaBoost trains a sequence of these, each one concentrating on the rows the earlier ones got wrong, and combines them by a weighted vote. Two hundred one-split trees reach 0.972. The method reduces bias, where bagging reduces variance, and it comes with a guarantee on training error and a known sensitivity to mislabelled data.

## The algorithm

AdaBoost (Freund and Schapire, 1997) maintains a weight $w_i$ for every training row, which says how much that row matters to the next learner. All weights start at $1/n$. Each round fits a **weak learner**, a model required only to beat chance, to the weighted data; the standard choice is a depth-1 tree called a **stump**. The learner's weighted error determines its say in the final vote, and the rows it misclassified have their weights multiplied up, so the next learner is fitted to a dataset in which the current mistakes dominate.

The version below is SAMME (Zhu, Zou, Rosset and Hastie, 2009), which handles $K$ classes; with $K = 2$ the $\log(K-1)$ term vanishes and it is classic AdaBoost. The final prediction is the class with the largest total of learner weights, $H(x) = \arg\max_k \sum_m \alpha_m\,[h_m(x) = k]$. A learner must beat random guessing, $\text{err}_m < 1 - 1/K$; otherwise its $\alpha_m$ is zero or negative and boosting stops. For rounds $m = 1, \dots, M$:

1. Fit a weak learner $h_m$ to the data with the current weights.
2. Compute its weighted error, $\text{err}_m = \frac{\sum_i w_i\,[h_m(x_i)\ne y_i]}{\sum_i w_i}$.
3. Set its vote weight, $\alpha_m = \log\frac{1-\text{err}_m}{\text{err}_m} + \log(K-1)$. A more accurate learner gets a larger say.
4. Multiply the weight of each misclassified row by $e^{\alpha_m}$, then rescale all weights to sum to 1.

## Worked example

Ten rows, two classes, each with weight 0.1. The first stump misclassifies 3 of them, so $\text{err}_1 = 0.3$ and $\alpha_1 = \ln(0.7/0.3) = 0.847$. The three misclassified rows have their weights multiplied by $e^{0.847} = 2.333$, becoming 0.2333; the seven correct rows stay at 0.1. The total is $0.7 + 0.7 = 1.4$, and after rescaling each misclassified row weighs 0.1667 and each correct row 0.0714.

Add up the two groups: the three misclassified rows now hold $3 \times 0.1667 = 0.5$ of the weight and the seven correct rows hold the other 0.5. This is not a coincidence of the numbers. Multiplying a mass of $\text{err}$ by $(1 - \text{err})/\text{err}$ always gives $1 - \text{err}$, so after every update the learner that was fitted has a weighted error of exactly one half on the new weights. Repeating it would contribute nothing, and the next learner is forced to find a different split.

The demo prints the same quantities on a two-moons dataset of 600 points. Round 1 has a weighted error of 0.188 and $\alpha = 1.462$. By round 10 the heaviest row carries 18.2 times the uniform weight and the weighted error of the new stump is 0.390: the reweighted problems get harder, so later learners are weaker and receive smaller votes. The ensemble's training error falls from 0.188 after one round to 0.048 after ten.

## Why it works: exponential loss

The reweighting rule looks like a heuristic and is the solution of an optimisation problem. Take two classes with labels $y \in \{-1, 1\}$ and write the ensemble's score as $F(x) = \sum_m \alpha_m h_m(x)$, with the prediction given by its sign. AdaBoost is **forward stagewise** minimisation, adding one term at a time without revising earlier ones, of the **exponential loss**

$$
L = \sum_i e^{-y_iF(x_i)}
$$

Suppose $F$ is fixed and you add $\alpha h$. Each term becomes $e^{-y_iF(x_i)}\,e^{-\alpha y_i h(x_i)}$. The first factor does not depend on the new learner; call it $w_i$. That is where the row weights come from: a row's weight is its current exponential loss. The second factor is $e^{-\alpha}$ if $h$ is right on row $i$ and $e^{\alpha}$ if it is wrong. With weights normalised to sum to 1, the loss is $e^{-\alpha}(1 - \text{err}) + e^{\alpha}\,\text{err}$. For any positive $\alpha$ this is smallest when err is smallest, so the best $h$ minimises weighted error. Setting the derivative with respect to $\alpha$ to zero gives $e^{2\alpha} = (1-\text{err})/\text{err}$, so $\alpha = \tfrac12\log\frac{1-\text{err}}{\text{err}}$. SAMME's $\alpha$ is twice that, which scales every vote equally and changes no prediction.

The same loss explains the weakness. The quantity $y_iF(x_i)$ is the margin of row $i$. A mislabelled row that the ensemble confidently and correctly contradicts has a large negative margin and a weight that grows exponentially with it. Round after round, more of the total weight sits on rows that cannot be fitted, and the learners are spent on them.

## Training error bound

The derivation gives a guarantee. Substituting the optimal $\alpha$ back, each round multiplies the exponential loss by $2\sqrt{\text{err}_m(1-\text{err}_m)}$, which is below 1 whenever the learner beats chance. The exponential loss is an upper bound on the number of training errors, since $e^{-yF} \ge 1$ whenever the sign is wrong. If every learner has an **edge** $\gamma$ over chance, meaning $\text{err}_m \le \tfrac12 - \gamma$, the training error after $M$ rounds is at most

$$
\prod_{m=1}^M 2\sqrt{\text{err}_m(1-\text{err}_m)} \;\le\; e^{-2\gamma^2M}
$$

It falls exponentially in the number of rounds. With a modest edge of $\gamma = 0.1$, each round multiplies the bound by $\sqrt{0.96} = 0.98$. After 100 rounds the bound is 0.130. For 1,000 training rows, zero training error is guaranteed once the bound drops below $1/1{,}000$, which takes $\ln(1{,}000)/0.02 \approx 345$ rounds.

The bound is about training error. In practice the edge shrinks as the rounds proceed, as the demo's rising weighted error shows, and test error is what matters. AdaBoost's test error often keeps improving after training error reaches zero, because further rounds keep enlarging the margins of rows that are already correct.

## What it costs and where it breaks

Training is sequential: round $m$ needs the weights produced by round $m - 1$, so the rounds cannot run in parallel as a forest's trees can. Each round with stumps is cheap, one sorted pass per feature, and prediction evaluates $M$ stumps.

Label noise and outliers are the real limit, for the reason given above. Dietterich (2000) compared bagging, randomisation and AdaBoost on trees and found that AdaBoost was the best of the three on clean data and lost its advantage, falling behind bagging, when label noise was added. The effect is not automatic at every noise level: in the demo, with 15% of training labels flipped, AdaBoost on depth-2 trees still scores 0.906 against a random forest's 0.889. Check it on your own data by watching the largest row weights; a handful of rows holding most of the weight are the ones to inspect. The first-time mistakes are using a strong base learner, which leaves nothing to boost and overfits in a few rounds, and choosing the number of rounds from training error, which keeps falling.

## In production

The best-known deployment is the Viola-Jones face detector (Viola and Jones, 2001, "Rapid Object Detection using a Boosted Cascade of Simple Features"), which made real-time face detection practical on the hardware of its day and is still distributed with OpenCV as the Haar cascade classifier. Each weak learner was a threshold on one rectangular image feature, drawn from a pool of more than 100,000 candidates, so every boosting round selected one feature. AdaBoost was the feature selector as well as the classifier: a few thousand features were kept across the whole detector and the rest never computed. The stages were arranged in a cascade so that most image windows were rejected by the first few cheap tests. Use AdaBoost with stumps when you need a small additive model that is fast to evaluate and whose components can be read one at a time. For general tabular accuracy use gradient boosting, the next lesson, which keeps the stagewise idea and lets you choose a loss that does not explode on bad labels.

## Exercises

1. Run the demo: watch the weights of hard examples grow and the training error fall round by round.
2. Flip 10% of the labels (noise) and compare AdaBoost with a random forest.
3. Change the weak learner to depth-2 trees. How many rounds do you need now?
