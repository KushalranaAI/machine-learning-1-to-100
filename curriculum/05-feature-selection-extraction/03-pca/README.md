---
title: Principal Component Analysis (PCA)
order: 3
summary: Find the orthogonal directions of maximum variance via the covariance eigen-decomposition / SVD - derivation, explained variance, reconstruction, whitening and pitfalls.
level: intermediate
minutes: 50
why: PCA compresses correlated features into a few uncorrelated components, speeds up models, removes noise, and lets you visualise high-dimensional data in 2-D. It is also the clearest example of how linear algebra turns into an ML algorithm.
background: Karl Pearson (1901) and Harold Hotelling (1933) invented PCA. It is the same mathematics as the SVD and the Karhunen-Loève transform in signal processing.
use_cases:
  - Visualising high-dimensional data (digits, customers, genes) in 2-D
  - Compressing images or sensor data
  - Removing multicollinearity before regression (principal component regression)
  - Denoising (keep top components, drop the rest)
where_used:
  - 03-customer-segmentation
  - 05-digit-recognizer
prerequisites:
  - 00-math-foundations/01-linear-algebra
  - 04-feature-engineering/01-feature-scaling
code:
  - mlscratch/decomposition.py:PCA
  - cpp/include/mlcpp/pca.hpp
demo: demo.py
widgets:
  - pca
pros:
  - Fast, deterministic, no hyper-parameters except k
  - Components are uncorrelated
cons:
  - Linear only - curved structure needs kernel PCA / t-SNE
  - Sensitive to feature scale - standardise first
  - Maximises variance, not class separation (that's LDA)
workflow: |
  flowchart LR
    A[X n×d] --> B[standardise]
    B --> C[centre: X - μ]
    C --> D[SVD: X = U S Vᵀ]
    D --> E[components = rows of Vᵀ]
    D --> F[explained variance = S²/n-1]
    E --> G[Z = X Vₖ  n×k]
    G --> H[reconstruct X̂ = Z Vₖᵀ + μ]
---

Real features overlap. The 64 pixels of a digit image, or the 40 columns of a customer table, move together, so the data occupies far fewer dimensions than it has columns. **Principal component analysis** (PCA) finds new axes, each a weighted sum of the original features, ordered by how much of the data's variance they carry, and lets you keep the first few. In the demo, 29 components keep 95% of the variance of 64-pixel digit images. The method is exact linear algebra with no tuning, and it is blind to the target: it keeps what varies most, which is not always what predicts.

## Derivation: maximum variance

Let $X_c$ be the data with each column's mean subtracted. Projecting every sample onto a unit vector $v$ gives one number per sample, $z = X_c v$. PCA asks for the $v$ that makes those numbers as spread out as possible, because a direction along which the samples barely differ carries little information about which sample is which. The variance of the projection is

$$
\frac{1}{n-1}\|X_c v\|^2 = v^\top \underbrace{\frac{X_c^\top X_c}{n-1}}_{\Sigma}\, v
$$

where $\Sigma$ is the **covariance matrix** of the features. The constraint $v^\top v = 1$ is necessary: without it, doubling $v$ would quadruple the variance and there would be no maximum. Adding the constraint with a Lagrange multiplier $\lambda$ and setting the gradient to zero gives

$$
\mathcal{L} = v^\top\Sigma v - \lambda(v^\top v - 1) \;\Rightarrow\; \nabla_v\mathcal L = 2\Sigma v - 2\lambda v = 0 \;\Rightarrow\; \Sigma v = \lambda v
$$

So every candidate $v$ is an eigenvector of $\Sigma$, and the variance it captures is $v^\top\Sigma v = \lambda v^\top v = \lambda$, its eigenvalue. The best direction is the eigenvector with the largest eigenvalue, called the first **principal component** (PC1). The second is the best direction orthogonal to the first, which is the eigenvector with the second-largest eigenvalue, and so on. Because $\Sigma$ is symmetric its eigenvectors are orthogonal, so the new coordinates are uncorrelated with each other.

## Computing it with the SVD

The implementation never forms $\Sigma$. It takes the singular value decomposition of the centred data, $X_c = U S V^\top$, and substitutes:

$$
\Sigma = \frac{X_c^\top X_c}{n-1} = V\,\frac{S^2}{n-1}\,V^\top
$$

This has the form of an eigen-decomposition, so the principal axes are the columns of $V$ (the rows of $V^\top$) and the variance along axis $i$ is $s_i^2/(n-1)$. `PCA.fit` in `mlscratch/decomposition.py` is a few lines of this: subtract `mean_`, call `np.linalg.svd`, store the first $k$ rows of $V^\top$ as `components_` and $s_i^2/(n-1)$ as `explained_variance_`.

The SVD route is preferred for a numerical reason from the linear algebra lesson: forming $X_c^\top X_c$ squares the condition number, so small variances are computed with fewer correct digits. One detail of any implementation is the sign. If $v$ is an eigenvector then so is $-v$, and the SVD may return either. The code here flips each component so that its largest loading is positive; another library may return the mirror image, and both are correct.

## Worked example: four points

Take four centred points in 2D: $(2, 1)$, $(1, 2)$, $(-2, -1)$ and $(-1, -2)$. The sums of squares are $x^\top x = 10$, $y^\top y = 10$ and $x^\top y = 8$, so with $n - 1 = 3$ the covariance matrix is $\Sigma = \begin{bmatrix} 3.33 & 2.67 \\ 2.67 & 3.33 \end{bmatrix}$. For a matrix of the form $\begin{bmatrix} a & b \\ b & a \end{bmatrix}$ the eigenvectors are $(1, 1)/\sqrt 2$ and $(1, -1)/\sqrt 2$ with eigenvalues $a + b$ and $a - b$: here $\lambda_1 = 6$ and $\lambda_2 = 0.667$. PC1 is the diagonal, and it carries $6/6.667 = 90\%$ of the total variance.

Project onto PC1: $(2 + 1)/\sqrt 2 = 2.121$ for the first two points and $-2.121$ for the last two. The variance of those four scores is $4 \times 2.121^2/3 = 6$, which is $\lambda_1$, as the derivation promised. Now compress to one number per point and reconstruct: $2.121 \times (0.707, 0.707) = (1.5, 1.5)$. The first point was $(2, 1)$, so the error is $(0.5, -0.5)$ with squared length 0.5. Over four points the squared error is 2, which equals $(n-1)\lambda_2 = 3 \times 0.667$. Dropping a component loses exactly the variance that component held.

## Choosing k

The **explained variance ratio** of component $i$ is $\lambda_i / \sum_j \lambda_j$, its share of the total variance. Summing the ratios of the first $k$ components says how much of the data's variance survives the reduction. For the digits, 2 components keep 28.5%, 10 keep 73.8%, 20 keep 89.4% and 30 keep 95.9%. Passing a fraction, `PCA(0.95)`, keeps the smallest $k$ that reaches it, which is 29 here.

Three rules are in use and they answer different questions. A variance target of 90 to 99% suits compression, where the goal is to lose little. The "elbow" of the scree plot, the point where the eigenvalues stop falling quickly, suits exploration, although many real spectra decay smoothly and have no elbow. When PCA feeds a model, neither is right: treat $k$ as a hyperparameter and choose it by cross-validating the downstream model, because the number of components that preserves variance is not the number that preserves predictive signal. For a 2D plot $k = 2$ is forced, and the 28.5% figure tells you how much the picture hides.

## Reconstruction and whitening

A reduced point $z$ maps back to the original space by $\hat x = z V_k^\top + \mu$, which `inverse_transform` implements. The result lies in the $k$-dimensional plane spanned by the kept components, and the total squared reconstruction error is $(n-1)\sum_{i>k}\lambda_i$, the variance in the dropped components. The Eckart-Young theorem states that no other rank-$k$ linear projection has a smaller squared error, so PCA is the optimal linear compressor for that loss. The same property gives denoising: if the signal lives in the leading components and noise is spread evenly over all of them, dropping the tail removes mostly noise.

**Whitening** divides each component's scores by $\sqrt{\lambda_i}$, so every component has variance 1 and the transformed data has the identity as its covariance matrix. The risk is in the small components: one with $\lambda = 10^{-6}$ is multiplied by 1,000, which turns rounding error and sensor noise into a feature as large as the main signal. Whiten only the components you have decided to keep.

## What it costs and where it breaks

A full SVD of an $n \times d$ matrix costs $O(\min(nd^2, n^2d))$ time and needs the whole centred matrix in memory. Centring also destroys sparsity, so PCA on a sparse text matrix is replaced by truncated SVD without centring (`TruncatedSVD` in this repository), also known as latent semantic analysis.

The statistical limits matter more. PCA is linear, so data lying on a curved surface, such as a spiral, needs many components to cover a shape that has one true degree of freedom. It is unsupervised, so it can discard the direction that separates the classes if that direction has low variance; the next lesson's LDA exists for that case. Variance depends on units, so on unscaled data the feature with the largest numbers becomes PC1: with one feature of standard deviation 1,000 and another of 1, the first holds 99.9999% of the variance. The demo does not standardise because all 64 pixels share one unit, intensity from 0 to 16. And components are mixtures of all the original features, so interpretability is lost: PC1 of the digits has its largest loadings on pixels 34, 42 and 26, which describes a stroke pattern, not a named quantity.

## What engineers get wrong first

The first mistake is skipping standardisation on features with different units, then reading PC1 as a discovery when it is only the column with the largest numbers. The second is fitting PCA on all rows before the train/test split; the mean and the axes are learned from data and belong inside the training fold, in the pipeline. The third is forgetting that test data must be centred with the training mean, which `transform` does and a hand-rolled projection often does not.

The fourth is treating explained variance as a measure of usefulness and dropping low-variance components before a classifier without checking the score. The fifth is comparing components across runs or libraries element by element and concluding they differ, when they differ only in sign, or, if two eigenvalues are nearly equal, by a rotation within the plane those two components span.

## In production

scikit-learn's `PCA` centres the data, never scales it, and picks its algorithm from the data's shape. With `svd_solver="auto"`, its documentation says that data with fewer than 1,000 features and more than 10 times as many samples goes to `covariance_eigh`, which does form the covariance matrix and eigen-decomposes it, because that is fastest for tall data; the same documentation notes that this is less numerically stable than the full SVD. Larger inputs with few requested components go to `randomized`, the method of Halko et al. (2011), which approximates only the top components without a full decomposition. For data that does not fit in memory, `IncrementalPCA` fits in batches. The practical points: put `StandardScaler` before `PCA` in the pipeline when units differ, set `svd_solver="full"` if you need the smallest eigenvalues accurately, and fix `random_state` when the randomized solver is in play so that results repeat.

## Exercises

1. In the interactive visual, make both spreads equal. Why does PC1 become arbitrary, and what does that say about comparing components when two eigenvalues are close?
2. Run the demo. How many components keep 95% of the digit images' variance? Look at the reconstructions at $k = 2, 8, 20$ and say which digits become unreadable first.
3. Fit PCA without scaling on the house data with prices in dollars. Predict what PC1 becomes and its explained variance ratio, then check.
