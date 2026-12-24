---
title: Decision Trees (CART)
order: 6
summary: Recursive binary splitting - Gini impurity, entropy and information gain, regression trees with MSE, the O(n log n) split search, stopping rules, pruning, and feature importance.
level: intermediate
minutes: 60
why: Trees mirror human decision rules, handle mixed feature types without scaling, capture interactions automatically, and are the building block of random forests and gradient boosting - the most successful algorithms on tabular data.
background: CART (Breiman, Friedman, Olshen & Stone, 1984) and ID3/C4.5 (Quinlan, 1986/1993) are the classic tree algorithms. Our implementation follows CART - binary splits, Gini or entropy, MSE for regression.
use_cases:
  - Credit and insurance rules that must be explained
  - Medical triage and diagnostic flowcharts
  - Base learners for random forests and boosting
  - Quick insight into which features matter
where_used:
  - 02-titanic-survival
  - 01-house-prices
prerequisites:
  - 00-math-foundations/03-probability-statistics
code:
  - mlscratch/tree.py:gini_from_counts
  - mlscratch/tree.py:DecisionTreeClassifier._best_split
  - mlscratch/tree.py:DecisionTreeRegressor._best_split
  - mlscratch/tree.py:_BaseTree._grow
  - cpp/include/mlcpp/decision_tree.hpp
demo: demo.py
widgets:
  - tree-split
  - decision-tree
pros:
  - Interpretable, no scaling needed, handles non-linearity and interactions
  - Fast prediction (depth comparisons)
cons:
  - High variance - small data changes give different trees
  - Greedy, axis-aligned splits; overfits without depth / leaf limits
workflow: |
  flowchart TD
    A[node with samples] --> B{stop? depth, min samples, pure}
    B -->|yes| L[leaf: majority class / mean]
    B -->|no| C[for each feature: sort, sweep thresholds]
    C --> D[gain = I parent − weighted I children]
    D --> E[best feature + threshold]
    E --> F[left child x ≤ t] --> A
    E --> G[right child x > t] --> A
---

A decision tree classifies by asking a sequence of yes/no questions about single features, such as "is petal width at most 0.8?", and following the answers down to a leaf that holds a prediction. The result can be printed and read by someone who has never seen a formula, needs no feature scaling, and handles interactions between features without being told about them. Left unconstrained, it also memorises its training set. Trees matter twice: as an interpretable model, and as the building block of random forests and gradient boosting.

## Impurity: how mixed is a node?

A tree is built by splitting the training rows into groups that are each as close to a single class as possible, so it needs a number that says how mixed a group is. That number is the **impurity** of a node, computed from the class proportions $p_k$ of the rows that reach it. It is 0 when all rows share one class and largest when the classes are equally represented.

Two measures are in common use. **Gini impurity**, $1 - \sum_k p_k^2$, is the probability that two rows drawn at random from the node have different labels. **Entropy**, $-\sum_k p_k \log_2 p_k$, is the average number of bits needed to encode the label of a row from the node. They rank candidate splits almost identically, and Gini avoids computing a logarithm. The obvious third candidate, the misclassification rate $1 - \max_k p_k$, is a poor splitting criterion. Take a node with 400 rows of each class and two candidate splits: one produces children with class counts (300, 100) and (100, 300), the other (200, 400) and (200, 0). Both leave 200 rows misclassified, a rate of 0.25. Gini scores the first at 0.375 and the second at 0.333, preferring the split that creates a pure node, which needs no further work.

| Criterion | Formula | Pure node | 50/50 binary node |
|-----------|---------|-----------|-------------------|
| **Gini** | $1 - \sum_k p_k^2$ | 0 | 0.5 |
| **Entropy** | $-\sum_k p_k\log_2 p_k$ | 0 | 1 |
| Misclassification | $1 - \max_k p_k$ | 0 | 0.5 |
| **MSE** (regression) | $\frac1n\sum(y_i - \bar y)^2$ | 0 | - |

## The best split

A split sends the rows of a parent node $P$ to a left child $L$, where feature $f$ is at most a threshold $t$, and a right child $R$. Its quality is the impurity of the parent minus the size-weighted impurity of the children:

$$
\Delta I = I(P) - \frac{n_L}{n_P}I(L) - \frac{n_R}{n_P}I(R)
$$

With entropy as the impurity, $\Delta I$ is called the **information gain**. The weights matter: a split that peels off one pure row and leaves the rest unchanged has one perfect child and almost no gain, because that child holds almost none of the data.

The tree is grown greedily. At each node it evaluates every feature and every threshold, takes the pair with the largest $\Delta I$, and never revisits the choice. Greedy growth is a heuristic, not an optimum: a split with little immediate gain may enable an excellent split one level down, and the algorithm will not find it. Finding the smallest tree consistent with the data is NP-complete (Hyafil and Rivest, 1976), so every practical tree learner accepts this.

## Worked example

A node holds 10 rows, 5 of class A and 5 of class B. Its Gini impurity is $1 - 0.5^2 - 0.5^2 = 0.5$. Candidate split 1 sends 4 rows left, all of class A, and 6 rows right, 1 of class A and 5 of class B. The left child is pure, with Gini 0. The right child has Gini $1 - (1/6)^2 - (5/6)^2 = 10/36 = 0.278$. The weighted child impurity is $0.4 \times 0 + 0.6 \times 0.278 = 0.167$, so $\Delta I = 0.5 - 0.167 = 0.333$.

Candidate split 2 sends 5 rows each way, with counts (3, 2) and (2, 3). Each child has Gini $1 - 0.36 - 0.16 = 0.48$, so $\Delta I = 0.5 - 0.48 = 0.02$. The tree takes split 1. With entropy the parent has 1 bit, the right child of split 1 has 0.650 bits, and the information gain is $1 - 0.6 \times 0.650 = 0.610$ against 0.029 for split 2: the same ranking.

## Finding it in O(n log n) per feature

A node with $n$ rows has up to $n - 1$ distinct thresholds per feature. Recounting the classes on each side for every threshold costs $O(n)$ per threshold and $O(n^2)$ per feature. The counts do not need recomputing, though: moving the threshold past one row moves exactly one row from the right side to the left.

`_best_split` uses this. After sorting, the class counts on the left of every candidate position are a cumulative sum, and the counts on the right are the node totals minus the left. The sort dominates at $O(n \log n)$ and the sweep itself is $O(n)$. For regression the same sweep keeps running sums of $y$ and $y^2$, because the sum of squared errors of a group is $\sum y^2 - (\sum y)^2/n$.

1. Sort the node's rows by the feature $x_f$.
2. Sweep left to right keeping running class counts (cumulative sums of one-hot labels) for the left side.
3. Evaluate the gain at all $n - 1$ candidate positions in one vectorised step, skipping positions where adjacent values are equal.
4. Report the threshold as the midpoint between the two neighbouring values.

## Growing, stopping and pruning

Growth recurses on each child until a stopping rule fires: the node is pure, `max_depth` is reached, the node has fewer than `min_samples_split` rows, a child would have fewer than `min_samples_leaf`, or the best gain is below `min_impurity_decrease`. A leaf predicts its majority class and reports its class frequencies as probabilities; a regression leaf predicts the mean of its targets. With no limits, growth continues until every leaf is pure, which means every training row is classified correctly and the tree has learned the noise.

The demo shows the cost on 500 points of a noisy two-moons dataset:

| `max_depth` | Leaves | Train accuracy | Test accuracy |
|------------:|-------:|---------------:|--------------:|
| 1 | 2 | 0.829 | 0.807 |
| 3 | 7 | 0.894 | 0.860 |
| 6 | 19 | 0.966 | 0.893 |
| 12 | 34 | 1.000 | 0.853 |

Test accuracy peaks at depth 6 and falls by 4 points as the tree grows to fit the last training rows. Limiting growth with the stopping rules is **pre-pruning**; tune `max_depth` or `min_samples_leaf` by cross-validation. The alternative is to grow the full tree and cut it back by **cost-complexity pruning**, which removes the subtrees whose error reduction is smaller than a penalty $\alpha$ per leaf, minimising $\text{error} + \alpha\cdot|\text{leaves}|$.

## Feature importance and its limits

A tree gives a ranking of features as a by-product. Each split's impurity decrease $\Delta I$, multiplied by the number of rows at that node, is credited to the feature it splits on; the totals are normalised to sum to 1. On Iris the depth-3 tree assigns 0.946 to petal width, 0.054 to petal length and nothing to the two sepal measurements, which it never uses. The repository's values match scikit-learn's exactly, which the tests check.

This importance is biased. A continuous feature or a categorical one with many levels offers many candidate thresholds, so it has more chances to find a split that looks good by accident, and it is credited more than a binary feature of equal real value. It is also computed on training data, so a feature the tree overfitted to appears important. The other structural limits come from the splits themselves: every boundary is parallel to an axis, so a diagonal boundary needs a staircase of many splits, predictions are piecewise constant, and a small change in the training rows can change the top split and with it the entire tree.

## In production

The scikit-learn documentation states that its trees use an optimised version of CART (Breiman, Friedman, Olshen and Stone, 1984) and that the implementation does not support categorical variables, so categories must be encoded as numbers first. Its defaults, `max_depth=None` and `min_samples_leaf=1`, grow the tree until the leaves are pure, the overfitted row of the table above. The same documentation warns that impurity-based importances can be misleading for high-cardinality features and recommends `permutation_importance`, which measures the drop in a held-out score when one feature's values are shuffled. Never ship a tree with default settings. Set `max_depth` or `min_samples_leaf`, or prune with `ccp_alpha`, by cross-validation, and report permutation importance on held-out data.

## Exercises

1. In the split explorer, find the best split by hand, then press "Jump to best split".
2. Run the demo; compare train/test accuracy as max_depth grows. Where does it start to overfit?
3. Print the tree with `export_text` and translate the top three levels into plain-English rules.
