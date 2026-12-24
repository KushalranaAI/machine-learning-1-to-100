---
title: k-Means Clustering
order: 1
summary: Lloyd's algorithm, the inertia objective and why each step decreases it, k-means++ initialisation, choosing k (elbow, silhouette) and limitations.
level: beginner
minutes: 45
why: k-means is the most widely used clustering algorithm - fast, simple and surprisingly effective for customer segmentation, image compression and as a building block for other methods.
background: Lloyd devised the algorithm at Bell Labs in 1957 (published 1982); MacQueen named it k-means in 1967. Arthur and Vassilvitskii's k-means++ (2007) fixed its sensitivity to initialisation with a provable guarantee.
use_cases:
  - Customer segmentation (Project 3)
  - Colour quantisation / image compression
  - Vector quantisation, document grouping
  - Initialising Gaussian mixtures
where_used:
  - 03-customer-segmentation
prerequisites:
  - 04-feature-engineering/01-feature-scaling
code:
  - mlscratch/cluster.py:KMeans
  - cpp/include/mlcpp/kmeans.hpp
demo: demo.py
widgets:
  - kmeans
pros:
  - Fast - O(n·k·d) per iteration; scales to millions of points
  - Simple and interpretable centroids
cons:
  - Must choose k; finds only convex, similarly sized, roughly spherical clusters
  - Sensitive to initialisation, outliers and feature scale
workflow: |
  flowchart LR
    A[scale features] --> B[init k centroids: k-means++]
    B --> C[assign each point to nearest centroid]
    C --> D[move centroid to mean of its points]
    D --> E{assignments changed?}
    E -->|yes| C
    E -->|no| F[clusters + inertia]
    F --> G[repeat with n_init seeds, keep lowest inertia]
---

Clustering groups rows without labels to learn from, so there is no error to minimise until you define one. k-means defines it as the total squared distance from each point to the centre of its group and then minimises that quantity by alternating two steps, each of which has a one-line solution. The algorithm is fast, runs on millions of rows, and is the default first attempt at clustering. It also returns exactly $k$ groups whether or not the data contains $k$ groups, and it can only draw straight boundaries.

## The objective

k-means partitions $n$ points into $k$ clusters $C_1, \dots, C_k$, each represented by a **centroid** $\mu_j$, a point in feature space that stands for the cluster. The quantity it minimises is the **inertia**, also called the within-cluster sum of squares:

$$
J = \sum_{j=1}^k\sum_{x\in C_j}\|x - \mu_j\|^2
$$

Inertia is small when every point lies close to the centroid of its own cluster. It is measured in squared feature units, so it depends on the scale of each feature: a feature with a range of 10,000 contributes a million times more to $J$ than one with a range of 10 and decides the clustering alone. Standardise the features first.

Two unknowns are tangled together in $J$: which cluster each point belongs to, and where each centroid sits. Minimising over both at once is NP-hard in general. Each is trivial when the other is fixed, and that observation is the whole algorithm.

## Lloyd's algorithm

Given the centroids, the best assignment sends each point to its nearest centroid, because any other choice makes that point's term larger. Given the assignment, the best centroid for a cluster is the mean of its points, which is where the name comes from. **Lloyd's algorithm** alternates the two until nothing changes.

One iteration computes the distance from every point to every centroid, which costs $O(nkd)$ for $n$ points in $d$ dimensions, and the number of iterations needed is usually in the tens. `KMeans` in this repository stops when the centroids move less than `tol` between iterations, with a cap of `max_iter=300`, and by default keeps the best of `n_init=10` runs.

1. **Initialise** $k$ centroids.
2. **Assign** each point to its nearest centroid, $c(i) = \arg\min_j\|x_i - \mu_j\|^2$.
3. **Update** each centroid to the mean of its points, $\mu_j = \frac{1}{|C_j|}\sum_{x\in C_j}x$.
4. Repeat steps 2 and 3 until the assignments stop changing.

## Worked example

Six points on a line, $1, 2, 3, 8, 9, 10$, with $k = 2$ and a deliberately poor start: centroids at 1 and 2. The first assignment gives point 1 to the first centroid and everything else to the second, since even 10 is closer to 2 than to 1. The inertia is $0 + (0 + 1 + 36 + 49 + 64) = 150$.

Update: the first centroid stays at 1 and the second moves to the mean of $2, 3, 8, 9, 10$, which is 6.4. The inertia falls to 53.2. Assign again: point 2 is at distance 1 from the first centroid and 4.4 from the second, so it switches, and so does point 3 (2 against 3.4). The inertia is now 27.28. Update: the centroids move to 2 and 9, and the inertia is $(1 + 0 + 1) + (1 + 0 + 1) = 4$. The next assignment changes nothing, so the algorithm stops after two full iterations, having gone $150 \to 53.2 \to 27.28 \to 4$ without ever increasing.

## Why it converges

Each step can only lower $J$ or leave it unchanged. In the assignment step every point either stays or moves to a strictly closer centroid, so no term grows. In the update step, for a fixed set of points the sum $\sum\|x - \mu\|^2$ has derivative $-2\sum(x - \mu)$ with respect to $\mu$, which is zero when $\mu$ is the mean, so moving the centroid to the mean cannot increase that cluster's term. The demo prints the inertia after each iteration: 4102.6, 2203.0, 2200.3, 2198.0, 2196.8, 2196.7, 2196.5, 2196.5.

A non-increasing sequence bounded below by zero must settle, and since there are finitely many ways to partition $n$ points, the algorithm halts. What it halts at is a **local** minimum: a configuration that neither step can improve, which may be far from the best one. That demo run stopped at 2196.5 on data whose best five-cluster inertia is 753.0. The fix is to run from several starting points and keep the lowest inertia, which is what `n_init` does.

## k-means++ initialisation

A bad start is usually two centroids inside one true cluster and none in another, and Lloyd's algorithm cannot move a centroid across the gap between clusters. Choosing starting centroids uniformly at random makes this likely. In the demo, with five well-separated blobs, 26 of 30 runs from random starts end in a worse local minimum, and the mean inertia is 2554.0.

**k-means++** (Arthur and Vassilvitskii, 2007) spreads the starting points out. Pick the first centroid uniformly at random from the data. Pick each later one from the data with probability proportional to $D(x)^2$, the squared distance from $x$ to the nearest centroid already chosen. A point far from all current centroids is likely to be picked, and a point next to one is not. The authors proved that the expected inertia of this seeding alone is within a factor $O(\log k)$ of the optimum. In the demo it cuts the failures to 6 of 30 and the mean inertia to 1083.1. It does not remove them, so restarts are still worthwhile.

## Choosing k

The algorithm needs $k$ as an input and cannot choose it by its own objective: inertia always falls as $k$ grows and reaches zero at $k = n$, where every point is its own cluster. Two heuristics help, and neither replaces knowing what the clusters are for. If a team can act on four customer segments, four is the right number even if the data would support six.

The demo's blobs were generated with five centres. Inertia falls from 2253.5 at $k = 4$ to 753.0 at $k = 5$, then only to 688.4 at $k = 6$; the silhouette peaks at 0.746 for $k = 5$. On real data the bend is rarely this sharp.

- **Elbow**: plot inertia against $k$ and look for the value after which adding a cluster stops reducing it much.
- **Silhouette**: for each point, $s = \frac{b - a}{\max(a, b)}$, where $a$ is its mean distance to the other points of its own cluster and $b$ is its mean distance to the points of the nearest other cluster. A point with $a = 1$ and $b = 4$ scores 0.75. An average near 1 means compact, separated clusters, and near 0 means overlapping ones. It costs $O(n^2)$ distances, so compute it on a sample.

## Limitations

The assignment rule gives each centroid the region of space closer to it than to any other, and the border between two such regions is the flat surface midway between the two centroids. k-means therefore assumes clusters are roughly spherical, of similar size, and separable by straight boundaries. It splits two interleaved half-moons down the middle, cuts a ring in pieces, and divides one elongated cluster in two before it separates two round ones.

The mean is also not robust. A single point far from everything pulls its centroid toward it, or captures a centroid for itself. Remove outliers first, or use k-medoids, which restricts centres to actual data points. The common first mistakes are clustering unscaled features, reading meaning into clusters without checking that a different random seed reproduces them, and treating the cluster labels as stable identifiers: the same data clustered twice can return the same groups numbered differently.

## In production

scikit-learn's `KMeans` uses k-means++ seeding by default, and since version 1.4 its `n_init="auto"` setting runs once from a k-means++ start, where earlier versions ran ten times and kept the best; code that relied on the old default now gets one run. For data too large for full passes the library provides `MiniBatchKMeans`, which implements Sculley's method (2010, "Web-Scale K-Means Clustering"): each step updates the centroids from a small random batch with a per-centroid learning rate, at a small cost in inertia. The same algorithm also sits inside vector search: FAISS trains k-means centroids to partition a collection of embeddings into cells, so that a query scans only the nearest few. Set `n_init` explicitly, to 10 for small data, fix `random_state`, and compare the inertia and cluster sizes across seeds before you trust a clustering.

## Exercises

1. In the widget, re-initialise random init several times until you find a bad local minimum; then try k-means++.
2. Run the demo; which k do the elbow and silhouette methods suggest?
3. Compress an image to 8 colours with k-means on its RGB pixels.
