---
title: Hierarchical Clustering
order: 2
summary: Agglomerative clustering - linkage criteria (single, complete, average, Ward), the Lance-Williams update, dendrograms and cutting the tree.
level: intermediate
minutes: 40
why: Hierarchical clustering doesn't need k up front and produces a full tree (dendrogram) of nested groups - perfect when structure exists at several scales, like taxonomies, product categories or gene families.
background: Agglomerative methods date to numerical taxonomy in the 1950s-60s (Sokal & Sneath). Ward's minimum-variance method (1963) and the Lance-Williams recurrence (1967) remain the standard.
use_cases:
  - Taxonomies and phylogenetic trees
  - Gene expression analysis
  - Grouping documents or products at several granularities
  - Small/medium datasets where a dendrogram aids interpretation
where_used:
  - 03-customer-segmentation
code:
  - mlscratch/cluster.py:AgglomerativeClustering
demo: demo.py
pros:
  - No need to fix k in advance; dendrogram shows every level
  - Works with any distance / linkage
cons:
  - O(n²) memory and O(n²)-O(n³) time - limited to ~10k points
  - Greedy merges can't be undone
workflow: |
  flowchart LR
    A[n singleton clusters] --> B[distance matrix]
    B --> C[merge the closest pair]
    C --> D[update distances with the linkage rule]
    D --> E{one cluster left?}
    E -->|no| C
    E -->|yes| F[dendrogram → cut at k or a height]
---

k-means demands the number of clusters in advance and returns one flat partition. Often the honest answer to "how many groups are there?" is "it depends how closely you look": species sit inside genera, products inside categories, and one cut through that structure throws the rest away. Hierarchical clustering computes the whole nested structure in one run, as a tree of merges, and lets you choose the level of detail afterwards. The price is a pairwise distance matrix, which limits it to tens of thousands of points.

## Agglomerative algorithm

The **agglomerative** (bottom-up) method starts from the finest possible clustering, every point alone, and repeatedly merges the two clusters that are closest. After $n - 1$ merges a single cluster remains. The record of which clusters merged, and at what distance, is the output. Drawn as a tree with the merge distance on the vertical axis, it is called a **dendrogram**.

A flat clustering is obtained afterwards by cutting the tree: stop at $k$ clusters, or cut at a height $h$ and keep every merge below it. Different cuts of the same tree give nested clusterings, so moving from 3 clusters to 4 splits one cluster and leaves the other two untouched. That consistency is something k-means does not give you; run it with $k = 3$ and $k = 4$ and all the boundaries can move. The algorithm is also deterministic: no initialisation, no random seed, the same tree every time.

1. Start with every point as its own cluster.
2. Find the two closest clusters and merge them; record the distance at which they merged.
3. Update the distances from the new cluster to all the others.
4. Repeat until one cluster remains.

## Linkage: what "closest clusters" means

The distance between two points is given by the metric. The distance between two clusters is a design decision called the **linkage**, and it changes the result more than any other choice. Single linkage uses the closest pair of points across the two clusters, so two clusters merge as soon as any one point of each is near the other. It can follow long, thin, curved shapes, and for the same reason a few stray points between two groups act as a bridge and join them, an effect called chaining. Complete linkage uses the farthest pair, so a merge happens only when every point of one cluster is near every point of the other; it produces compact clusters of similar diameter and cannot follow elongated ones.

**Ward** linkage merges the pair whose union increases the total within-cluster sum of squares the least, which is the k-means objective applied greedily. For clusters $A$ and $B$ with centroids $\mu_A$ and $\mu_B$ the increase is $\Delta(A, B) = \frac{|A||B|}{|A|+|B|}\|\mu_A - \mu_B\|^2$. The demo measures how well each linkage recovers known groups. On two interleaved half-moons, single linkage has a purity of 1.000 and Ward 0.860. On three overlapping blobs the ranking reverses: complete, average and Ward reach 0.995 and single linkage 0.695.

| Linkage | $d(A, B)$ | Behaviour |
|---------|-----------|-----------|
| single | $\min_{a,b}d(a,b)$ | chains along thin structures; sensitive to noise |
| complete | $\max_{a,b}d(a,b)$ | compact, similar-diameter clusters |
| average | mean of all pairwise distances | in between |
| **Ward** | increase in total within-cluster SSE caused by the merge | compact, k-means-like clusters |

## Worked example

Five points on a line: $1, 2, 5, 6, 12$. Under single linkage the first two merges are $\{1, 2\}$ and $\{5, 6\}$, both at distance 1. Three clusters remain. The closest pair across $\{1, 2\}$ and $\{5, 6\}$ is 2 and 5, at distance 3; across $\{5, 6\}$ and $\{12\}$ it is 6. So the third merge joins $\{1, 2\}$ with $\{5, 6\}$ at height 3, and the last adds 12 at height 6. The merge heights are $1, 1, 3, 6$.

Under complete linkage the first two merges are the same. Then the farthest pair across $\{1, 2\}$ and $\{5, 6\}$ is 1 and 6, at distance 5, and across $\{5, 6\}$ and $\{12\}$ it is 7, so the third merge is again $\{1, 2\}$ with $\{5, 6\}$, now at height 5, and the last is at height 11, the distance from 1 to 12. The tree has the same shape and different heights: $1, 1, 5, 11$. Under Ward, merging $\{1, 2\}$ and $\{5, 6\}$ costs $\frac{2 \times 2}{4}(5.5 - 1.5)^2 = 16$, and merging $\{5, 6\}$ with $\{12\}$ costs $\frac{2 \times 1}{3}(12 - 5.5)^2 = 28.2$, so the same merge wins.

## Lance-Williams update

Step 3 of the algorithm looks expensive: after a merge, the distance from the new cluster to every other cluster seems to need all the points again. For the standard linkages it does not. The **Lance-Williams** formula computes the new distance from three numbers already in the distance matrix. After merging clusters $i$ and $j$, the distance to any other cluster $k$ is

$$
d(i\cup j, k) = \alpha_i d(i,k) + \alpha_j d(j,k) + \beta\,d(i,j) + \gamma\,|d(i,k) - d(j,k)|
$$

and each linkage is a choice of coefficients. Check it on the example. After merging 5 and 6 under single linkage, the distance to 12 is $\tfrac12(7) + \tfrac12(6) - \tfrac12|7 - 6| = 6$, the minimum of the two old distances. With $\gamma = +\tfrac12$ the same expression gives 7, the maximum. The update costs $O(n)$ per merge, one new row of the matrix, so the whole algorithm works on the distance matrix alone and never returns to the coordinates. `AgglomerativeClustering.fit` implements these updates, and the tests confirm that it produces the same clusterings as scikit-learn for all four linkages.

- Single: $\alpha_i = \alpha_j = \tfrac12$, $\gamma = -\tfrac12$, which gives the minimum.
- Complete: $\alpha_i = \alpha_j = \tfrac12$, $\gamma = +\tfrac12$, which gives the maximum.
- Average: $\alpha_i = \frac{n_i}{n_i+n_j}$ and $\alpha_j = \frac{n_j}{n_i+n_j}$, a size-weighted mean.
- Ward (on squared distances): $\alpha_i = \frac{n_i+n_k}{n_i+n_j+n_k}$, $\alpha_j = \frac{n_j+n_k}{n_i+n_j+n_k}$, $\beta = \frac{-n_k}{n_i+n_j+n_k}$.

## Reading a dendrogram

Each horizontal bar in a dendrogram is a merge, drawn at the height at which it happened; the vertical lines below it lead to the two clusters that were joined. A long vertical line means a cluster existed unchanged over a wide range of distances, so it is well separated from everything else. A sensible number of clusters is found by cutting through the longest vertical gaps, because that is where the next merge would have to join groups that are far apart.

In the worked example with single linkage, the heights $1, 1, 3, 6$ leave a gap between 3 and 6: cutting there gives two clusters, $\{1, 2, 5, 6\}$ and $\{12\}$. Cutting between 1 and 3 gives three. The demo's 25 points have final merge heights of 2.54, 2.75, 17.83 and 30.93. The jump from 2.75 to 17.83 says that the data separates cleanly into three groups and that every merge after that joins unrelated clusters. Heights are comparable only within one linkage; a Ward height is an increase in squared error, not a distance.

## What it costs and where it breaks

The distance matrix has $n(n-1)/2$ entries. At $n = 100{,}000$ that is $5 \times 10^9$ distances, about 40 GB in 64-bit floats, before any clustering is done. The straightforward algorithm also searches the matrix for the minimum at each of $n - 1$ merges, which is $O(n^3)$ time, and the better implementations are $O(n^2)$ or $O(n^2 \log n)$. Hierarchical clustering is a method for thousands to low tens of thousands of points; beyond that, cluster a sample or first reduce the data to a few thousand k-means centroids and build the tree on those.

Merges are greedy and final. An early merge made because of two noisy points is never undone, and everything above it inherits the error. The usual first mistakes are choosing single linkage on noisy data and getting one giant cluster plus singletons, using Ward with a non-Euclidean metric, for which its formula has no meaning, and forgetting to scale the features, which matters here for the same reason as in k-means.

## In production

Hierarchical clustering is the standard display for gene-expression data: Eisen, Spellman, Brown and Botstein (1998, "Cluster analysis and display of genome-wide expression patterns") reordered the rows of an expression matrix by the leaf order of a dendrogram and drew it as a heat map beside the tree, a figure format still used in genomics papers. The usual implementation is `scipy.cluster.hierarchy.linkage`, which returns the merge record as an $(n-1) \times 4$ array of the two cluster ids, the merge distance and the new cluster's size; `dendrogram` draws it and `fcluster` cuts it. Its documentation notes that the centroid, median and Ward methods are correctly defined only for Euclidean distances. Compute the linkage once, inspect the dendrogram before choosing a cut, and try at least two linkages: a structure that appears under only one of them is a property of the linkage.

## Exercises

1. Run the demo; compare single and Ward linkage on the moons.
2. Draw the dendrogram for 30 points and pick k by the largest gap.
3. Why does single linkage handle the moons but fail when you add a few noise points between them?
