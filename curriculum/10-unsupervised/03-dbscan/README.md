---
title: DBSCAN
order: 3
summary: Density-based clustering - core, border and noise points, ε-neighbourhoods, density-reachability, choosing ε with the k-distance plot.
level: intermediate
minutes: 35
why: Real clusters are often irregular and data contains noise. DBSCAN finds clusters of any shape, labels outliers as noise, and doesn't need the number of clusters.
background: Ester, Kriegel, Sander and Xu introduced DBSCAN in 1996 (KDD test-of-time award 2014). OPTICS (1999) and HDBSCAN (2013) extend it to varying densities.
use_cases:
  - Geographic clustering (GPS points, crime hot-spots)
  - Anomaly detection (noise points)
  - Clusters with irregular shapes in feature space
where_used:
  - 03-customer-segmentation
code:
  - mlscratch/cluster.py:DBSCAN
demo: demo.py
widgets:
  - dbscan
pros:
  - Arbitrary cluster shapes, automatic number of clusters
  - Built-in noise detection
cons:
  - One global ε - struggles when clusters have very different densities
  - Sensitive to ε and minPts; needs scaled features
workflow: |
  flowchart LR
    A[scaled X] --> B[ε-neighbourhood of every point]
    B --> C[core points: ≥ minPts neighbours]
    C --> D[connect core points within ε → clusters]
    D --> E[attach border points]
    E --> F[everything else = noise −1]
---

k-means and Ward linkage define a cluster as a set of points near a common centre, which forces clusters to be roughly round and forces every point, including stray ones, into some cluster. DBSCAN uses a different definition: a cluster is a region where points are densely packed, separated from other clusters by regions where they are sparse. Under that definition a cluster can have any shape, the number of clusters is discovered and not specified, and points in sparse regions are labelled as noise.

## Definitions

DBSCAN (Ester, Kriegel, Sander and Xu, 1996) turns "densely packed" into a test with two parameters. A radius $\varepsilon$ fixes the size of the region examined around each point, and a count `minPts` fixes how many points must fall inside it for the location to count as dense. Every point is then classified by that test, and clusters are built by linking dense points that are close to each other.

The linking is what allows arbitrary shapes. Two points belong to the same cluster not because they are near each other but because a chain of dense points, each within $\varepsilon$ of the next, connects them. A crescent 3 units long is one cluster as long as it is densely populated along its length, although its two ends are far apart. A cluster is a maximal set of points connected in this way.

- **ε-neighbourhood** of $p$: all points within distance $\varepsilon$ of $p$, including $p$ itself.
- **Core point**: a point with at least `minPts` points in its ε-neighbourhood. Core points are the interior of a cluster.
- **Border point**: not a core point, but inside the ε-neighbourhood of one. Border points are the edge of a cluster.
- **Noise**: a point that is neither. It belongs to no cluster.
- $q$ is **density-reachable** from $p$ if there is a chain of core points $p = p_1, \dots, p_m$ with each within $\varepsilon$ of the next and $q$ within $\varepsilon$ of $p_m$.

## Algorithm

The algorithm is a graph search. Compute every point's ε-neighbourhood and mark the core points. Take an unvisited core point, give it a new cluster label, and expand outward: every point in its neighbourhood receives the label, and each of those that is itself a core point has its neighbourhood added to the list still to be processed. When the list is empty the cluster is complete, and the search moves to the next unlabelled core point. Points that no search reaches keep the label $-1$, the convention for noise.

A border point does not expand the search, because its neighbourhood is not dense, so clusters cannot leak through thin sparse bridges the way single linkage chains through them. One consequence is that a border point within reach of two clusters is given to whichever cluster the search reaches first, so its label can depend on the order of the data; core points and noise do not have this ambiguity. `DBSCAN.fit` in this repository computes the full distance matrix, which is $O(n^2)$ in time and memory. With a spatial index for the neighbourhood queries the time falls to about $O(n \log n)$ in low dimensions.

## Worked example

Seven points on a line: $1, 2, 3, 4, 10, 11, 20$, with $\varepsilon = 1.5$ and `minPts` $= 3$. Count each neighbourhood, the point itself included. Point 1 has $\{1, 2\}$, two points, not core. Point 2 has $\{1, 2, 3\}$, core. Point 3 has $\{2, 3, 4\}$, core. Point 4 has $\{3, 4\}$, not core. Points 10 and 11 have only each other, two points each, not core. Point 20 is alone.

Start a cluster at point 2. Its neighbours 1 and 3 join. Point 3 is core, so its neighbour 4 joins. Points 1 and 4 are border points and expand nothing. The result is one cluster $\{1, 2, 3, 4\}$ and three noise points: 10, 11 and 20. Now lower `minPts` to 2. Points 10 and 11 each have two points in their neighbourhood and become core, forming a second cluster, while 20 stays noise. Whether a pair of nearby points is a cluster or noise is decided entirely by the parameters, and the algorithm offers no opinion on which answer is right.

## Choosing parameters

The two parameters together define a density threshold: `minPts` points inside a ball of radius $\varepsilon$. Set `minPts` first, from the dimension and the amount of noise, since the results are less sensitive to it. Values of 4 to 10 are common, with at least the dimension plus one, and larger values give smoother clusters and more noise points. Then choose $\varepsilon$ for that `minPts` from the data.

The tool for $\varepsilon$ is the **k-distance plot**. For every point compute the distance to its $k$-th nearest neighbour, with $k$ equal to `minPts`, sort those distances and plot them. Points inside clusters have small, similar values, and noise points have large ones, so the curve is flat and then turns sharply upward. The distance at the bend separates the two populations and is a good $\varepsilon$. The demo finds the bend automatically by rescaling both axes to $[0, 1]$ and taking the point farthest below the straight line from the first to the last point, and gets $\varepsilon \approx 0.160$ on two half-moons with 20 uniform noise points added. The effect of $\varepsilon$ on that data, with `minPts` $= 5$:

| $\varepsilon$ | Clusters | Noise points |
|--------------:|---------:|-------------:|
| 0.05 | 7 | 277 |
| 0.15 | 2 | 18 |
| 0.30 | 2 | 13 |
| 0.60 | 1 | 8 |

Too small a radius and almost nothing is dense: 277 of 320 points are noise. Too large and the two moons are within reach of each other and merge. Between 0.15 and 0.30 the answer is stable at two clusters, which is the sign of a real structure.

## What it costs and where it breaks

One global density threshold is the main limitation. If one cluster is tightly packed and another is diffuse, an $\varepsilon$ small enough to keep the tight one separate from its surroundings marks the diffuse one as noise, and an $\varepsilon$ large enough to capture the diffuse one merges the tight one with its neighbours. No single setting works, and the k-distance plot shows two bends instead of one. HDBSCAN (Campello, Moulavi and Sander, 2013) addresses this by building the hierarchy over all values of $\varepsilon$ and extracting the clusters that persist longest.

High dimensions are the second problem. As the k-nearest-neighbours lesson showed, distances between points become nearly equal as the dimension grows, so the k-distance plot flattens and no radius separates dense from sparse. Reduce the dimension first. The first-time mistakes are running with default parameters on unscaled features, where an $\varepsilon$ of 0.5 means nothing in particular, treating the noise label $-1$ as one more cluster in later analysis, and expecting `predict` for new points: DBSCAN labels the data it was given and defines no rule for new rows.

## In production

The original authors revisited the algorithm two decades later in "DBSCAN Revisited, Revisited: Why and How You Should (Still) Use DBSCAN" (Schubert, Sander, Ester, Kriegel and Xu, 2017). They report that with an index and a sensible $\varepsilon$ it remains competitive in running time, that a badly chosen $\varepsilon$ is the usual cause of slow runs, and they repeat the heuristic of setting `minPts` to twice the dimension, raising it for large or noisy data. scikit-learn's `DBSCAN` defaults to `eps=0.5` and `min_samples=5`, and the library added an `HDBSCAN` estimator in version 1.3. Standardise the features, draw the k-distance plot, and check that the number of clusters is stable over a range of $\varepsilon$. If the plot shows several bends, or the clusters you expect differ in density, use HDBSCAN.

## Exercises

1. In the widget, find ε and minPts that separate the two moons with few noise points.
2. Run the demo; read ε off the k-distance plot and compare with the clustering result.
3. Create two blobs with very different densities. Can any single ε handle both?
