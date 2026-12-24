---
title: Linear Algebra for ML
order: 1
summary: Vectors, matrices, dot products, norms, matrix multiplication, inverses, eigenvalues and the SVD - the language every dataset and model is written in.
level: beginner
minutes: 50
why: A dataset is a matrix, a linear model is a matrix-vector product, PCA is an eigen-decomposition and a neural network is a stack of matrix multiplications. If you can read $Xw$, $X^\top X$ and $U\Sigma V^\top$, you can read almost every ML paper.
background: Matrices were formalised by Cayley and Sylvester in the 1850s. Least squares (Gauss, Legendre, ~1805) was the first great application to data; modern ML runs on the same operations, now accelerated by GPUs.
use_cases:
  - Representing tabular data (rows = samples, columns = features)
  - Solving linear regression in closed form
  - Dimensionality reduction (PCA, SVD, LSA for text)
  - Recommendation systems (matrix factorisation)
  - Every layer of a neural network
where_used:
  - 01-house-prices
  - 03-customer-segmentation
  - 05-digit-recognizer
code:
  - mlscratch/linear_model.py:LinearRegression
  - mlscratch/decomposition.py:PCA
  - mlscratch/neighbors.py:pairwise_distances
demo: demo.py
widgets:
  - matrix-transform
workflow: |
  flowchart LR
    A[Raw table] --> B[Matrix X n×d]
    B --> C[Linear map Xw]
    B --> D[Covariance XᵀX/n]
    D --> E[Eigenvectors → PCA]
    C --> F[Predictions ŷ]
---

Every algorithm in this course takes a table of numbers and applies a small set of operations to it: products, norms, solves and decompositions. If you cannot read $Xw$, $X^\top X$ and $U\Sigma V^\top$, a model stays a black box, and a failure such as a singular-matrix warning or a regression weight of $10^{12}$ has no explanation. This lesson defines each operation, says what it does to data, and computes one of each by hand.

## Vectors: one sample, one point

A **vector** $x \in \mathbb{R}^d$ is an ordered list of $d$ numbers. In ML it holds one sample: a house is $x = [\text{size}, \text{rooms}, \text{age}]$, and $d = 3$ is the number of features. As a point in $d$-dimensional space, a sample has a distance to every other sample and a side of any boundary. A dataset of $n$ samples stacks them as rows of the **design matrix**:

$$
X = \begin{bmatrix} x_1^\top \\ \vdots \\ x_n^\top \end{bmatrix} \in \mathbb{R}^{n \times d}
$$

Rows are samples and columns are features, in this course and in scikit-learn. A transposed matrix is the most common shape bug: shape $(3, 100)$ where $(100, 3)$ was meant is 3 samples with 100 features.

### Dot product, length and angle

The **dot product** multiplies two vectors entry by entry and adds the results:

$$
a \cdot b = a^\top b = \sum_i a_i b_i = \|a\|\,\|b\|\cos\theta
$$

where $\theta$ is the angle between them. Three quantities come out of it. The **Euclidean norm** $\|a\|_2 = \sqrt{a^\top a}$ is the length of $a$; the **Manhattan norm** $\|a\|_1 = \sum_i |a_i|$ adds absolute values instead. Two vectors with $a^\top b = 0$ are **orthogonal**: they meet at 90 degrees and share no direction. **Cosine similarity** $\frac{a^\top b}{\|a\|\,\|b\|}$ divides out the lengths and keeps only $\cos\theta$, which makes it the standard comparison for text vectors and embeddings, where length mostly reflects document size.

With $a = (3, 4)$ and $b = (4, 3)$: $a^\top b = 12 + 12 = 24$, both norms are $\sqrt{25} = 5$, and the cosine similarity is $24/25 = 0.96$, an angle of about 16 degrees. The same two norms return later as **regularisers**: Ridge penalises $\|w\|_2^2$ and Lasso penalises $\|w\|_1$.

## Matrices: transformations

A matrix $A \in \mathbb{R}^{m \times d}$ is a function: it takes a vector $x \in \mathbb{R}^d$ and returns $Ax \in \mathbb{R}^m$. The function is **linear**, meaning $A(x + y) = Ax + Ay$ and $A(cx) = c\,Ax$, so it can rotate, stretch, shear or project space but cannot bend it. The columns of $A$ are the places where the basis vectors $e_1, e_2, \dots$ land, which gives a way to read any matrix. $\begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}$ sends $e_1$ to $(2, 0)$ and leaves $e_2$ at $(0, 1)$, so it doubles every x-coordinate and keeps every y-coordinate.

The **matrix product** $(AB)_{ij} = \sum_k A_{ik}B_{kj}$ composes two transformations: $ABx$ applies $B$ first, then $A$. The inner dimensions must match, an $m \times k$ matrix times a $k \times d$ matrix. Two facts prevent most algebra mistakes: $(AB)^\top = B^\top A^\top$, and in general $AB \ne BA$. A linear model is one such product: $\hat y = Xw + b$ computes all $n$ predictions at once, with $w \in \mathbb{R}^d$ holding one weight per feature and $b$ the intercept.

## Determinant, inverse, rank

Three quantities say whether a transformation loses information. The **determinant** $\det(A)$ of a square matrix is the factor by which $A$ scales area in 2D, or volume in higher dimensions; for $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$ it is $ad - bc$. When $\det(A) = 0$ the matrix squashes space onto a line or a point, different inputs map to the same output, and nothing can undo it. Otherwise the **inverse** $A^{-1}$ exists and satisfies $A^{-1}A = I$, where $I$ is the identity matrix.

The **rank** of a matrix is the number of linearly independent columns, that is, columns that cannot be written as a weighted sum of the others. A dataset with price in USD and price in EUR has two columns that carry one column of information: the second is a constant times the first. Then $X^\top X$ is singular (its determinant is 0) and the weights are not unique, because moving weight from one column to the other leaves every prediction unchanged. The demo builds this case, a column and twice that column, and reports rank 1 of 2 and a condition number for $X^\top X$ near $10^{16}$. The **condition number** is the ratio of the largest to the smallest singular value (defined below); it bounds how much a relative error in the input is amplified in the solution.

## Solving linear systems and least squares

Linear regression asks for the weights $w$ that minimise the squared error $\|Xw - y\|^2$. With more samples than features there is usually no $w$ that fits every row exactly, so "solve $Xw = y$" becomes "get as close as possible". Setting the gradient to zero gives the **normal equation**:

$$
\nabla_w \|Xw-y\|^2 = 2X^\top(Xw - y) = 0 \;\Rightarrow\; X^\top X\, w = X^\top y
$$

This is a square $d \times d$ system with one solution whenever $X$ has rank $d$. Geometrically, the vectors $Xw$ for all possible $w$ form the column space of $X$, and $X\hat w$ is the **orthogonal projection** of $y$ onto it: the closest point the model can reach. Closest means the **residual** $y - X\hat w$ is perpendicular to every feature column, which is the normal equation read as $X^\top(y - X\hat w) = 0$.

## Worked example: a line through three points

Fit $\hat y = w_0 + w_1 t$ through the points $(1, 1)$, $(2, 2)$ and $(3, 2)$. No line passes through all three, so this is a least-squares problem. The first column of $X$ is all ones, which turns $w_0$ into the intercept:

$$
X = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix},\quad
y = \begin{bmatrix} 1 \\ 2 \\ 2 \end{bmatrix},\quad
X^\top X = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix},\quad
X^\top y = \begin{bmatrix} 5 \\ 11 \end{bmatrix}
$$

The determinant of $X^\top X$ is $3 \cdot 14 - 6 \cdot 6 = 6$, not zero, so there is one solution. The system is $3w_0 + 6w_1 = 5$ and $6w_0 + 14w_1 = 11$. Subtract twice the first equation from the second: $2w_1 = 1$, so $w_1 = 0.5$, and then $w_0 = (5 - 3)/3 = 2/3$. The fitted line is $\hat y = 0.667 + 0.5\,t$.

Now check the geometry. The predictions are $(1.167, 1.667, 2.167)$ and the residuals $y - \hat y$ are $(-0.167, 0.333, -0.167)$. Their dot product with the ones column is $-0.167 + 0.333 - 0.167 = 0$, and with the $t$ column it is $-0.167 + 0.667 - 0.5 = 0$. The residual is orthogonal to both columns, as the projection argument requires. The demo runs the same check on 100 samples and prints zeros to 10 decimals.

## Eigenvalues and eigenvectors

An **eigenvector** of a square matrix $A$ is a nonzero vector $v$ whose direction $A$ does not change:

$$
A v = \lambda v
$$

The scalar $\lambda$ is its **eigenvalue**, the factor by which $v$ is stretched. Most vectors are turned by a matrix; eigenvectors are the axes along which the transformation is pure scaling. For $A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$, $A(1, 1)^\top = (3, 3)^\top$ and $A(1, -1)^\top = (1, -1)^\top$, so the eigenvalues are 3 and 1, with eigenvectors along $(1, 1)$ and $(1, -1)$.

That matrix is symmetric ($A = A^\top$), and symmetric matrices are the case ML meets most, because every covariance matrix is symmetric. For them all eigenvalues are real, eigenvectors of different eigenvalues are orthogonal (here $(1,1)\cdot(1,-1) = 0$), and the matrix factors as $A = Q \Lambda Q^\top$ with unit eigenvectors in the columns of $Q$ and eigenvalues on the diagonal of $\Lambda$. This is the **spectral decomposition**. **PCA** (Part 5) applies it to the covariance matrix $\Sigma = \frac{1}{n-1}X_c^\top X_c$, where $X_c$ is $X$ with each column's mean subtracted: the eigenvectors are the directions of greatest variance and each eigenvalue is the variance along its direction. The demo's three eigenvalues are 0.89, 1.05 and 1.20, as expected for three independent standard-normal features.

## Singular value decomposition (SVD)

Eigen-decomposition needs a square matrix, and a dataset is rarely square. The **singular value decomposition** factors a matrix of any shape:

$$
X = U \Sigma V^\top
$$

$U$ and $V$ have orthonormal columns, and $\Sigma$ is diagonal with non-negative **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$. Read from right to left, it says every linear map is a rotation ($V^\top$), a scaling along the axes ($\Sigma$) and another rotation ($U$). The number of nonzero singular values is the rank, and $\sigma_1/\sigma_d$ is the condition number.

Three uses in this course follow from one identity, $X^\top X = V\Sigma^2 V^\top$, which you get by substituting the factorisation and using $U^\top U = I$. First, the columns of $V$ are the eigenvectors of $X^\top X$, so PCA can be computed from the SVD of the centred data, with variances $\sigma_i^2/(n-1)$, without forming the covariance matrix. Second, least squares has the solution $\hat w = X^+ y$ with the **pseudo-inverse** $X^+ = V\Sigma^{+}U^\top$, where $\Sigma^+$ inverts the nonzero singular values and leaves the zeros alone; it still returns an answer, the one with the smallest norm, when columns are collinear. Third, keeping only the $k$ largest singular values gives the best rank-$k$ approximation of $X$ in squared error (the Eckart-Young theorem), which is what truncated SVD does for text (LSA), compression and recommender systems. The price is $O(nd^2)$ time for an $n \times d$ matrix with $n \ge d$, so very large problems switch to randomized or iterative solvers.

## Vectorisation: think in matrices

A Python loop over samples runs the interpreter once per element. A matrix operation hands the whole array to compiled BLAS routines that use SIMD instructions and several cores. The standard example is in `mlscratch/neighbors.py`: all distances between the rows of $A$ and the rows of $B$ from one matrix product, using the identity

$$
\|a-b\|^2 = \|a\|^2 + \|b\|^2 - 2\,a^\top b
$$

```python
sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
return np.sqrt(np.maximum(sq, 0))
```

In the demo, 500 by 400 points in 20 dimensions take seconds with nested loops and tens of milliseconds vectorised, a ratio of order 100; it prints the ratio measured on your machine.

The speed has two costs. The result is an $n \times m$ matrix held in memory at once: 200,000 distances are 1.6 MB of 64-bit floats, but 100,000 by 100,000 points are 80 GB, so large jobs compute the matrix in chunks of rows. And the identity subtracts two nearly equal numbers when $a \approx b$, so rounding can produce a small negative squared distance. Hence `np.maximum(sq, 0)`: without it the square root returns `nan` for some near-identical points.

## What engineers get wrong first

The first mistake is writing the textbook formula `inv(X.T @ X) @ X.T @ y`. Forming $X^\top X$ squares the condition number: $\kappa(X^\top X) = \kappa(X)^2$. Double precision carries about 16 significant digits, so a design matrix with $\kappa(X) = 10^8$, which a near-duplicate column or two features on scales of $10^{-4}$ and $10^{4}$ can reach, has no correct digits left in the normal-equation solution. Solvers based on QR or the SVD work on $X$ directly and, when the model fits well, keep the error proportional to $\kappa(X)$.

The second is silent broadcasting. Subtracting predictions of shape $(n, 1)$ from targets of shape $(n,)$ does not fail in NumPy; it returns an $n \times n$ matrix of all pairwise differences, and the mean of its square is a plausible-looking loss that trains a wrong model. Assert shapes at function boundaries.

## In production

`np.linalg.lstsq` does not solve the normal equation. It calls the LAPACK routine `gelsd`, which takes an SVD of $X$ and treats every singular value below `rcond` times the largest as zero, so a collinear column produces the minimum-norm solution instead of a division by nearly zero. scikit-learn's `LinearRegression` passes dense data to `scipy.linalg.lstsq` for the same reason, and exposes the result as the fitted attributes `rank_` and `singular_`. The demo shows what these routines protect against: the collinear matrix has a condition number of about $10^{16}$ for $X^\top X$, the same order as the reciprocal of float64 machine epsilon ($2.2 \times 10^{-16}$), which means the normal-equation answer has no reliable digits. In your own code, call `np.linalg.lstsq` or `np.linalg.solve`, never `inv`. When a linear model returns weights of absurd size, print `np.linalg.matrix_rank(X)` and `np.linalg.cond(X)` before you touch the model.

## Exercises

1. In the interactive visual, find a matrix with determinant 0. What happens to the circle, and what does that say about the inverse?
2. Show that if $Av = \lambda v$ then $A^2 v = \lambda^2 v$. What does that mean for a transformation applied many times when $|\lambda| > 1$, and when $|\lambda| < 1$?
3. Run the demo and verify that the residual of least squares is orthogonal to every column of $X$. Then repeat the worked example with the point $(3, 2)$ changed to $(3, 3)$ and predict the residuals before you compute them.
