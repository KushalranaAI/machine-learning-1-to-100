---
title: k-Nearest Neighbours
order: 3
summary: Classify by majority vote of the k closest training points - distance metrics, choosing k, weighting, the curse of dimensionality and fast neighbour search.
level: beginner
minutes: 40
why: kNN makes almost no assumptions about the shape of the boundary - "similar inputs have similar outputs" - so it's the simplest non-linear classifier, a great baseline, and the core of recommendation and similarity search.
background: Fix and Hodges introduced nearest-neighbour rules in 1951; Cover and Hart (1967) proved that with infinite data the 1-NN error is at most twice the optimal (Bayes) error.
use_cases:
  - Recommendation ("customers similar to you bought…")
  - Similarity search over embeddings (images, documents)
  - Imputation (KNNImputer) and anomaly detection
  - Quick non-linear baseline
where_used:
  - 05-digit-recognizer
  - 03-customer-segmentation
prerequisites:
  - 04-feature-engineering/01-feature-scaling
code:
  - mlscratch/neighbors.py:pairwise_distances
  - mlscratch/neighbors.py:KNeighborsClassifier
  - cpp/include/mlcpp/knn.hpp
demo: demo.py
widgets:
  - knn
pros:
  - No training, any boundary shape, naturally multi-class
  - Easy to update - just add data
cons:
  - Prediction is slow (compare with every training point) and memory-hungry
  - Needs feature scaling; suffers in high dimensions
workflow: |
  flowchart LR
    A[store X_train, y_train] --> B[new point x]
    B --> C[distances to all training points]
    C --> D[take k smallest]
    D --> E[majority / weighted vote]
    E --> F[class + vote share as probability]
---

Most classifiers compress the training data into parameters and then discard it. k-nearest neighbours keeps every row and predicts by lookup: find the stored rows most similar to the query and report what their labels say. There is no training step and no assumption about the shape of the decision boundary. The costs are paid elsewhere: every prediction searches the whole training set, the result depends entirely on what "similar" means, and in high dimensions similarity stops discriminating.

## The algorithm

To classify a query $x$, compute the distance $d(x, x_i)$ to every training point, take the set $N_k(x)$ of the $k$ nearest, and let them vote:

$$
\hat y = \arg\max_c \sum_{i\in N_k(x)} w_i\,[y_i = c], \qquad w_i = 1 \text{ (uniform) or } \frac{1}{d(x, x_i)} \text{ (distance-weighted)}
$$

The bracket $[y_i = c]$ is 1 when neighbour $i$ has class $c$ and 0 otherwise, so with uniform weights the prediction is the majority class among the neighbours. The share of the vote each class receives serves as its probability, which makes those probabilities coarse: with $k = 5$ they can only be 0, 0.2, 0.4, 0.6, 0.8 or 1. Distance weighting gives closer neighbours more say and makes the result less sensitive to $k$. For regression, replace the vote by the average of the neighbours' targets.

`fit` stores the training arrays and does nothing else; all the work happens in `predict`. A model of this kind is called **instance-based** or lazy. Adding new labelled rows needs no retraining, and memory and prediction time both grow with the size of the training set.

## Distance metrics

The metric defines the model. Two rows are neighbours because the metric says so, and a different metric gives different neighbours and different predictions. Euclidean distance sums squared differences over features, so a feature measured on a large scale dominates the sum. With age in years (range about 50) and income in dollars (range about 100,000), two people 40 years apart with equal incomes are closer than two people of the same age whose incomes differ by 100 dollars. Standardise the features before computing distances; for kNN this is a requirement, not a refinement.

The right metric depends on what a difference means in the data. Manhattan distance sums absolute differences and is less dominated by one large coordinate. Cosine distance compares directions and ignores length, which suits text counts and learned embeddings, where a long document and a short one about the same subject should be close. `pairwise_distances` computes all Euclidean distances between two sets at once through the identity $\|a-b\|^2 = \|a\|^2 + \|b\|^2 - 2a^\top b$, which replaces a double loop with one matrix product.

| Metric | Formula | Notes |
|--------|---------|-------|
| Euclidean | $\sqrt{\sum_j (a_j-b_j)^2}$ | default; scale features first |
| Manhattan | $\sum_j \lvert a_j-b_j\rvert$ | more robust to single large differences |
| Minkowski | $(\sum_j \lvert a_j-b_j\rvert^p)^{1/p}$ | p=1 Manhattan, p=2 Euclidean |
| Cosine | $1 - \frac{a^\top b}{\|a\|\|b\|}$ | direction only - text, embeddings |

## Worked example

Five training points: $A = (1, 1)$, class 0; $B = (2, 3)$, class 1; $C = (3, 2)$, class 1; $D = (5, 5)$, class 0; $E = (1.4, 2)$, class 0. The query is $q = (2, 2)$. The Euclidean distances are $E$: 0.6, $B$: 1.0, $C$: 1.0, $A$: $\sqrt 2 = 1.414$, $D$: $\sqrt{18} = 4.243$.

With $k = 1$ the nearest point is $E$ and the prediction is class 0. With $k = 3$ the neighbours are $E$, $B$ and $C$; class 1 has two votes against one and wins. With $k = 5$ all points vote, three for class 0 and two for class 1, so the prediction returns to class 0. The same query receives three different answers from three values of $k$. Distance weighting changes the $k = 3$ count to $1/0.6 = 1.67$ for class 0 against $1 + 1 = 2$ for class 1, still class 1, and the $k = 5$ count to $1.67 + 0.71 + 0.24 = 2.61$ against 2.

## Choosing k

$k$ is the bias-variance control. At $k = 1$ each training point owns the region closest to it, so the boundary bends around every individual point, including mislabelled ones. Training accuracy is 100% by construction and the model has high variance. As $k$ grows the vote averages over a wider region, the boundary smooths, and fine structure is lost. At $k = n$ every query gets the same answer, the majority class of the training set.

The demo cross-validates $k$ on 400 points of a noisy two-moons dataset. Accuracy is 0.868 at $k = 1$, rises to 0.903 at $k = 5$, stays within one point of that up to $k = 25$, and falls to 0.868 at $k = 101$ and 0.775 at $k = 201$. Distance weighting flattens the right side of the curve, holding 0.872 at $k = 201$, because the distant neighbours that swamp the uniform vote now carry little weight. Choose $k$ by cross-validation, and use an odd $k$ in binary problems so that an unweighted vote cannot tie.

## The curse of dimensionality

kNN assumes that near points have similar labels, which requires that near points exist. In high dimensions they do not. Suppose the data is spread uniformly in a unit cube of $d$ dimensions and you want a cubical neighbourhood that holds a fraction $r$ of it. Its side must be $r^{1/d}$. To capture 1% of the data the side is 0.10 in 2 dimensions, 0.63 in 10, and 0.955 in 100. A neighbourhood that spans 95% of the range of every feature is not local, and the labels found in it say little about the query.

Distances also lose contrast. The demo draws 500 uniform points and compares the distance from a query to its nearest and farthest neighbour. The ratio of farthest to nearest is 67 in 2 dimensions, 3.3 in 10, 1.36 in 100 and 1.11 in 1,000. When every point is about equally far away, the ranking that picks the nearest $k$ is determined mostly by noise. Real data usually lies near a lower-dimensional surface, which is why kNN still reaches 0.986 on 64-pixel digit images, but the remedy when it fails is to reduce the dimension first: select features, project with PCA, or use a learned embedding in which distance reflects the label.

## Making it fast

Brute-force search compares the query with all $n$ stored points at $O(nd)$ per query. A million points in 100 dimensions is $10^8$ multiply-adds for one prediction. Space-partitioning indexes such as **KD-trees** and **ball trees** organise the points so that whole regions can be ruled out without visiting them, cutting the cost toward $O(\log n)$ per query when $d$ is small. Their pruning stops working as $d$ grows, for the reason above: if all points are roughly equidistant, no region can be excluded.

Beyond a few tens of dimensions the practical answer is **approximate nearest-neighbour** search, which returns most of the true neighbours in a small fraction of the time. Locality-sensitive hashing buckets points so that near points tend to collide, and graph methods such as HNSW link each point to some of its neighbours and walk the graph toward the query. The first mistakes with kNN are consistent: unscaled features, a $k$ chosen on the training set (which always selects 1), and a model shipped without measuring prediction latency at the full training-set size.

## In production

Nearest-neighbour search over embeddings is the retrieval step of semantic search and of retrieval-augmented generation, at sizes where brute force is impossible. Malkov and Yashunin (2018, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs") describe the HNSW index used by many vector databases, and Johnson, Douze and Jégou ("Billion-scale similarity search with GPUs") describe FAISS, Meta's library for the same task. The scikit-learn user guide states the limit of exact indexes: KD-trees are very fast below about 20 dimensions and become inefficient as the dimension grows. Use exact kNN while the data is small and low-dimensional. For embeddings, use an approximate index, and measure its recall against brute force on a sample of queries, because an approximate index returns wrong neighbours without raising any error.

## Exercises

1. In the widget (moons), move k from 1 to 51; when does the boundary become too smooth?
2. Run the demo and look at the distance-concentration table - why does kNN struggle in high dimensions?
3. Add weights="distance" and compare cross-validated accuracy on the digits.
