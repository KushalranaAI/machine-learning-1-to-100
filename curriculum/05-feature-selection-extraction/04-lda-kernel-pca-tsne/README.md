---
title: LDA, Kernel PCA & t-SNE
order: 4
summary: Supervised projection with Fisher's LDA, non-linear PCA with kernels, and t-SNE for visualising clusters - what each optimises and when to use it.
level: advanced
minutes: 50
why: PCA only finds linear directions of high variance. LDA uses the labels to find the directions that best separate classes; kernel PCA and t-SNE unfold curved structure that linear methods cannot.
background: Fisher introduced linear discriminants in 1936 on the iris data. Kernel PCA (Schölkopf, Smola & Müller, 1998) brought the kernel trick to PCA. t-SNE (van der Maaten & Hinton, 2008) became the standard tool for visualising embeddings.
use_cases:
  - LDA - dimensionality reduction before classification, face recognition (Fisherfaces)
  - Kernel PCA - non-linear denoising and feature extraction
  - t-SNE - visualising word embeddings, single-cell data, neural-network features
where_used:
  - 05-digit-recognizer
  - 03-customer-segmentation
code:
  - mlscratch/decomposition.py:LinearDiscriminantAnalysis
  - mlscratch/decomposition.py:KernelPCA
  - mlscratch/decomposition.py:TSNE
demo: demo.py
cons:
  - LDA assumes Gaussian classes with a shared covariance; at most K-1 components
  - Kernel PCA needs an n×n kernel matrix (memory O(n²))
  - t-SNE is for visualisation only - distances between clusters and cluster sizes are not meaningful
workflow: |
  flowchart TD
    A{What do you need?} -->|labels available, separate classes| L[LDA: max S_B / S_W]
    A -->|non-linear structure, features for a model| K[Kernel PCA: eigenvectors of centred K]
    A -->|2-D picture of clusters| T[t-SNE: match neighbour probabilities]
---

PCA has two blind spots: it ignores the labels, and it only finds straight directions. Each of the three methods here removes one limit and pays for it. **Linear discriminant analysis** (LDA) uses the labels to find the directions that separate classes. **Kernel PCA** finds curved structure by running PCA in a transformed space. **t-SNE** produces a 2D picture that preserves which points are neighbours. LDA and kernel PCA produce features a model can use, and t-SNE produces a picture for a person to look at.

## Fisher's Linear Discriminant Analysis

PCA maximises variance without knowing which class a point belongs to. LDA asks for the direction $w$ along which the class means are far apart and each class is tightly packed, and it writes that as a ratio:

$$
J(w) = \frac{w^\top S_B w}{w^\top S_W w}, \qquad S_W = \sum_k\sum_{i\in k}(x_i-\mu_k)(x_i-\mu_k)^\top,\quad S_B = \sum_k n_k(\mu_k-\mu)(\mu_k-\mu)^\top
$$

$S_W$ is the **within-class scatter**: the spread of points around their own class mean $\mu_k$, summed over the $K$ classes. $S_B$ is the **between-class scatter**: the spread of the class means around the overall mean $\mu$, weighted by class size $n_k$. Setting the derivative of $J$ to zero gives the generalised eigenproblem $S_W^{-1}S_B\,w = \lambda w$, and the eigenvalue $\lambda$ is the value of $J$ that direction achieves.

Two consequences follow from the structure of $S_B$. It is built from $K$ vectors $\mu_k - \mu$ whose weighted sum is zero, so its rank is at most $K - 1$, and LDA returns at most $K - 1$ useful directions: 2 for the three iris species, 1 for any binary problem, however many features there are. And LDA is also a classifier. Assume each class is Gaussian with its own mean and one shared covariance $\Sigma$, and the most probable class is the one with the largest linear score $\delta_k(x) = x^\top\Sigma^{-1}\mu_k - \tfrac12\mu_k^\top\Sigma^{-1}\mu_k + \log\pi_k$, where $\pi_k$ is the class's share of the data. On iris the demo's LDA projection scores a silhouette of 0.584 by species against 0.401 for PCA, and the classifier reaches 0.980 training accuracy.

## Worked example: where PCA and LDA disagree

Put four points of class 0 at $(\pm 2, 0.5)$ and $(\pm 2, 1.5)$, and four points of class 1 at $(\pm 2, -0.5)$ and $(\pm 2, -1.5)$. The class means are $(0, 1)$ and $(0, -1)$ and the overall mean is the origin. The data is wide in $x$ and the classes differ only in $y$. Over all eight points the variance is $32/7 = 4.57$ along $x$ and $10/7 = 1.43$ along $y$, with zero covariance, so PC1 is the $x$ axis. Projected onto it, both classes have the values $-2, 2, -2, 2$ and are indistinguishable.

Now compute LDA. Inside each class the $x$ deviations are $\pm 2$ and the $y$ deviations $\pm 0.5$, so each class contributes $16$ and $1$, and $S_W = \begin{bmatrix} 32 & 0 \\ 0 & 2 \end{bmatrix}$. The means sit at $y = \pm 1$, so $S_B = 4 \cdot 1 + 4 \cdot 1 = 8$ in the $y$ entry and zero elsewhere. Then $S_W^{-1}S_B = \begin{bmatrix} 0 & 0 \\ 0 & 4 \end{bmatrix}$, whose only nonzero eigenvalue is 4, with eigenvector $(0, 1)$. LDA picks the $y$ axis, where $J = 8/2 = 4$; on the $x$ axis $J = 0/32 = 0$. Projected onto $y$, class 0 has the values 0.5 and 1.5 and class 1 has $-0.5$ and $-1.5$, separated at zero. The direction with 76% of the variance carried none of the class information.

## Kernel PCA

Concentric rings cannot be separated by any straight line, and in the demo a linear classifier on the two linear principal components of such data scores 0.502. Kernel PCA maps each point through a nonlinear feature map $\phi(x)$ into a higher-dimensional space and runs PCA there. The map is never computed. PCA can be written entirely in terms of dot products between samples, and a **kernel** $k(x_i, x_j) = \phi(x_i)^\top\phi(x_j)$ returns those dot products directly, which is the **kernel trick**. The RBF kernel $k(x, x') = e^{-\gamma\|x-x'\|^2}$ corresponds to an infinite-dimensional $\phi$ and measures similarity that decays with distance: with $\gamma = 2$, two points 0.1 apart have similarity 0.98 and two points 1 apart have 0.135.

The algorithm has three steps. Build the $n \times n$ kernel matrix $K$ and centre it, $\tilde K = K - \mathbf{1}_nK - K\mathbf{1}_n + \mathbf{1}_nK\mathbf{1}_n$, where $\mathbf{1}_n$ is the $n \times n$ matrix with every entry $1/n$; this is the kernel version of subtracting the mean. Eigen-decompose $\tilde K = A\Lambda A^\top$. Project the training points with $z = \tilde K\,\alpha_k/\sqrt{\lambda_k}$, where $\alpha_k$ is the $k$-th eigenvector. On the rings, the result holds a warning. A linear classifier scores 0.497 on kernel component 1 alone, 0.502 on component 2 and 1.000 on component 3. The first two components form a sine and cosine pair that encodes the angle around the ring, which has the most variance in feature space, and the third encodes the radius, which is what separates the classes. Largest eigenvalue means most variance, as in linear PCA, and says nothing about usefulness for the task.

## t-SNE

t-SNE builds a 2D map in which points that were close neighbours in the original space stay close. In the original space it converts distances into neighbour probabilities with a Gaussian, $p_{j|i} \propto e^{-\|x_i-x_j\|^2/2\sigma_i^2}$, and tunes each width $\sigma_i$ by binary search so that every point has the same effective number of neighbours, the **perplexity** (30 in the demo). Dense regions get a small $\sigma_i$ and sparse regions a large one. The conditional probabilities are symmetrised into $p_{ij}$. In the map it defines $q_{ij} \propto (1+\|y_i-y_j\|^2)^{-1}$, a Student-t kernel, and moves the map points $y_i$ by gradient descent to minimise the Kullback-Leibler divergence $\mathrm{KL}(P\|Q) = \sum p_{ij}\log(p_{ij}/q_{ij})$:

$$
\frac{\partial\,\mathrm{KL}}{\partial y_i} = 4\sum_j (p_{ij}-q_{ij})(y_i-y_j)(1+\|y_i-y_j\|^2)^{-1}
$$

Each term is a spring: pairs that are closer neighbours in the data than in the map ($p_{ij} > q_{ij}$) attract, and the rest repel. The heavy tail of the Student-t solves the **crowding problem**. A point in 64 dimensions can have dozens of neighbours at similar distances, and 2D has no room to place them all equally near. At a map distance of 3 the Student-t kernel is 0.1 where a Gaussian is 0.011, and at 10 it is 0.0099 where a Gaussian is $2 \times 10^{-22}$, so moderately similar points can sit far apart in the map at little cost, which leaves room for true neighbours to stay together. The objective barely penalises placing dissimilar points at the wrong distance, and that is why only local structure in the picture can be trusted. On 500 digit images the demo's t-SNE map has a silhouette of 0.215 by digit against 0.101 for a PCA projection.

## What it costs and where it breaks

LDA needs $S_W^{-1}$, so it fails when $S_W$ is singular, which happens whenever there are more features than samples minus classes; the code here falls back to a pseudo-inverse. Kernel PCA stores and decomposes an $n \times n$ matrix: 1.28 MB for the demo's 400 points, 80 GB for 100,000, with $O(n^3)$ time, and projecting one new point requires its kernel with every training point. It also adds a hyperparameter with no unsupervised way to choose it: at very large $\gamma$ every point is similar only to itself and $K$ approaches the identity, which has no structure to find.

t-SNE as implemented here is exact and costs $O(n^2)$ time and memory per iteration, for hundreds of iterations. It learns positions for the given points and no function, so new data cannot be projected without rerunning it.

## What engineers get wrong first

The most common error is reading a t-SNE plot as a map with a scale. Cluster sizes in the plot reflect the per-point $\sigma_i$, not the true spread, so a tight class and a diffuse class come out the same size. Gaps between clusters do not measure how different the groups are. A related error is clustering the t-SNE coordinates or feeding them to a classifier; use the original features, or PCA, for that.

For LDA the mistake is fitting it on all data before the split. It is supervised, so with many features and few samples it finds directions that separate the training labels by chance, and the projected training data looks cleanly separated when the test data is not.

## In production

Wattenberg, Viégas and Johnson, "How to Use t-SNE Effectively" (Distill, 2016), ran t-SNE on synthetic data with known structure and showed each failure in turn: two clusters with very different spreads drawn at the same size, distances between well-separated clusters that change with perplexity, and apparent clusters in pure Gaussian noise at low perplexity. scikit-learn's `TSNE` reflects the method's limits in its interface. It has `fit_transform` and no `transform`, because there is no learned mapping to apply to new points, and it defaults to the Barnes-Hut approximation (van der Maaten, 2014), which reduces the cost to $O(n \log n)$. When you publish a t-SNE figure, run several perplexities and seeds and report only what survives all of them, state the perplexity, and back any claim about cluster separation with a metric computed in the original feature space.

## Exercises

1. Run the demo and compare the PCA and LDA projections of iris. Which separates versicolor and virginica better, and why can LDA return at most 2 components here?
2. Try kernel PCA with $\gamma = 0.1$, $1$ and $10$ on the circles. Predict what happens for very large $\gamma$ before you run it, and check which component separates the rings each time.
3. Run t-SNE with perplexity 5 and 50 on the digits. How do the pictures differ, and which features of the plot are stable across both?
