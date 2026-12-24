---
title: Support Vector Machines
order: 5
summary: The maximum-margin classifier - geometric margin, hard and soft margins, hinge loss, the Lagrangian dual, the kernel trick, and the SMO algorithm that solves it.
level: advanced
minutes: 70
why: SVMs give strong, well-regularised classifiers from a clean optimisation principle - maximise the margin - and the kernel trick lets a linear method learn non-linear boundaries. They dominated ML before deep learning and remain excellent on small and medium datasets.
background: Vapnik and Chervonenkis developed the theory (1960s-70s); Boser, Guyon and Vapnik introduced kernels (1992); Cortes and Vapnik added the soft margin (1995); Platt's SMO (1998) made training practical.
use_cases:
  - Text and image classification on small/medium data
  - Bioinformatics (protein classification)
  - Handwriting recognition (historically)
  - Any problem where a clean margin-based model with kernels fits
where_used:
  - 05-digit-recognizer
prerequisites:
  - 08-classification/01-logistic-regression
  - 00-math-foundations/02-calculus-gradients
code:
  - mlscratch/svm.py:LinearSVC
  - mlscratch/svm.py:kernel_matrix
  - mlscratch/svm.py:SVC._smo
demo: demo.py
widgets:
  - svm
pros:
  - Maximum margin → good generalisation, convex problem with a unique solution
  - Kernels give non-linear boundaries; only support vectors matter
cons:
  - Kernel SVM training is O(n²)-O(n³) - slow beyond ~50k samples
  - Needs feature scaling and tuning of C and γ; no native probabilities
workflow: |
  flowchart LR
    A[scaled X, y ∈ {-1,+1}] --> B{linear?}
    B -->|yes| C[primal: hinge loss + ½w² by subgradient descent]
    B -->|no| D[kernel K xᵢ,xⱼ]
    D --> E[dual QP solved by SMO]
    E --> F[support vectors αᵢ > 0]
    C & F --> G[f x = Σαᵢyᵢk xᵢ,x + b]
    G --> H[sign f x]
---

When two classes can be separated by a line, infinitely many lines do it, and logistic regression's choice among them depends on every point in the dataset. A support vector machine picks the separator that stays as far as possible from the nearest points of both classes, on the argument that a boundary with room on either side is the one least likely to be crossed by new data. The solution turns out to depend on only a few training points, and to use the data only through dot products, which allows curved boundaries at no extra algorithmic cost.

## The margin

Label the classes $y_i \in \{-1, +1\}$ and write the separating hyperplane as $w^\top x + b = 0$. The distance from a point $x_i$ to the plane is $|w^\top x_i + b| / \|w\|$. Multiplying $w$ and $b$ by a constant leaves the plane where it is, so the scale is free; fix it by requiring that the closest points on each side satisfy $y_i(w^\top x_i + b) = 1$. Those points then lie at distance $1/\|w\|$ from the plane, and the empty band between the classes, the **margin**, has width $2/\|w\|$. Making the margin wide is the same as making $\|w\|$ small.

For data that can be separated, this gives the **hard-margin** problem: find the shortest $w$ that puts every point on its correct side with a functional margin of at least 1.

$$
\min_{w,b}\ \tfrac12\|w\|^2 \quad\text{s.t.}\quad y_i(w^\top x_i + b) \ge 1\ \ \forall i
$$

The objective is quadratic and the constraints are linear, so the problem is convex and has a unique solution. It has no solution at all when the classes overlap, and with a single mislabelled point between the classes it returns a very narrow margin. Real data needs a version that tolerates violations.

## Soft margin and the hinge loss

The **soft-margin** SVM gives every point a slack variable $\xi_i \ge 0$ that measures by how much it falls short of the margin, and charges $C$ per unit of slack:

$$
\min_{w,b,\xi}\ \tfrac12\|w\|^2 + C\sum_i \xi_i \quad\text{s.t.}\quad y_i(w^\top x_i + b) \ge 1 - \xi_i
$$

At the optimum each slack is as small as its constraint allows, $\xi_i = \max(0, 1 - y_if(x_i))$ with $f(x) = w^\top x + b$. Substituting removes the constraints and leaves a loss function, the **hinge loss**:

$$
\min_w\ \tfrac12\|w\|^2 + C\sum_i \max\big(0,\ 1 - y_i(w^\top x_i + b)\big)
$$

A point classified correctly with margin at least 1 contributes exactly zero and has no influence on the solution. A point inside the margin or on the wrong side contributes linearly. Compare the logistic loss $\log(1 + e^{-m})$ as a function of the margin $m = y f(x)$: it is never zero, so every point pulls on a logistic boundary, while the SVM ignores points that are safely classified. The parameter $C$ sets the exchange rate. In the demo, $C = 0.01$ gives a margin of width 3.97 with 56 of 120 points inside it, $C = 1$ gives 1.35 with 5 inside, and $C = 100$ gives 0.65 with none. Small $C$ means a wide, tolerant margin and higher bias; large $C$ means a narrow margin fitted to individual points. `LinearSVC` minimises the hinge form by subgradient descent: each violating point adds $-C\,y_ix_i$ to the gradient of $w$.

## Worked example

Two points: $x_1 = (2, 2)$ with label $+1$ and $x_2 = (0, 0)$ with label $-1$. By symmetry the best plane is perpendicular to the segment joining them and passes through its midpoint $(1, 1)$, so $w = (a, a)$. The constraints are tight at both points: $4a + b = 1$ and $b = -1$, which gives $a = 0.5$. So $w = (0.5, 0.5)$, $b = -1$, $\|w\| = 0.707$ and the margin is $2 / 0.707 = 2.83$, which is the distance between the two points.

Add a third point $(3, 3)$ with label $+1$. Its score is $1.5 + 1.5 - 1 = 2$, beyond the margin, so its constraint is inactive and the solution does not move. Remove it again and nothing changes. Now score a new point $(1, 0.5)$: $f = 0.5 + 0.25 - 1 = -0.25$. If its true label is $+1$ the hinge loss is $1 - (-0.25) = 1.25$. If its label is $-1$ the margin is $0.25$ and the loss is $0.75$: the point is on the correct side and still penalised, because it is inside the band.

## The dual and support vectors

The same optimisation can be written in terms of one multiplier $\alpha_i \ge 0$ per training point. Form the Lagrangian, set its derivatives with respect to $w$ and $b$ to zero, which gives $w = \sum_i \alpha_i y_i x_i$ and $\sum_i\alpha_iy_i = 0$, and substitute back to obtain the **dual** problem:

$$
\max_\alpha\ \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,x_i^\top x_j \quad\text{s.t.}\quad 0\le\alpha_i\le C,\ \ \sum_i\alpha_iy_i = 0
$$

The optimality (KKT) conditions sort the points into three groups: $\alpha_i = 0$ for points beyond the margin, $0 < \alpha_i < C$ for points exactly on it, and $\alpha_i = C$ for points inside it or misclassified. The points with $\alpha_i > 0$ are the **support vectors**, and they alone define the classifier, $f(x) = \sum_i\alpha_iy_i\,x_i^\top x + b$. In the worked example both points are support vectors with $\alpha = 0.25$, since $w = 0.25(2,2) - 0.25(0,0) = (0.5, 0.5)$, and the third point has $\alpha = 0$.

The dual matters for a structural reason: the training points appear only inside dot products $x_i^\top x_j$, both in the objective and in the prediction. Nothing in the algorithm needs the coordinates themselves.

## The kernel trick

A linear boundary in a richer feature space is a curved boundary in the original one. Mapping $x = (x_1, x_2)$ to $\phi(x) = (x_1^2, \sqrt2\,x_1x_2, x_2^2)$ makes circles and ellipses linearly separable. Since the dual uses only dot products, you never need $\phi$ itself, only $\phi(x)^\top\phi(x')$, and for this map that equals $(x^\top x')^2$. Check with $x = (1, 2)$ and $x' = (3, 1)$: $x^\top x' = 5$, squared is 25; $\phi(x) = (1, 2\sqrt2, 4)$ and $\phi(x') = (9, 3\sqrt2, 1)$, with dot product $9 + 12 + 4 = 25$. A **kernel** $k(x, x')$ is any function that computes such an inner product directly. Replacing $x_i^\top x_j$ by $k(x_i, x_j)$ everywhere is the **kernel trick**.

The RBF kernel corresponds to an infinite-dimensional feature space and is the usual default. Its parameter $\gamma$ sets the reach of each support vector: the kernel value falls to $e^{-1} = 0.37$ at distance $1/\sqrt\gamma$. On the demo's two-moons data with $C = 1$, $\gamma = 0.1$ is too smooth (accuracy 0.840), $\gamma = 1$ fits well (0.970 with 48 support vectors), and $\gamma = 100$ makes every point its own island (0.860, with 193 of 200 points as support vectors). On concentric circles a linear kernel scores 0.490 and the polynomial and RBF kernels score 1.000.

| Kernel | $k(x, x')$ | Feature space |
|--------|------------|---------------|
| linear | $x^\top x'$ | original |
| polynomial | $(\gamma x^\top x' + r)^d$ | all monomials up to degree d |
| **RBF / Gaussian** | $\exp(-\gamma\|x - x'\|^2)$ | infinite-dimensional |

## SMO: solving the dual two variables at a time

The dual is a quadratic programme in $n$ variables, and a general solver works on the full $n \times n$ kernel matrix at once. Platt's **sequential minimal optimisation** (SMO, 1998) avoids that by changing the smallest possible number of multipliers per step. One multiplier cannot move alone, because $\sum_i\alpha_iy_i = 0$ must keep holding, so the smallest step changes two. With all others fixed, the problem in two variables restricted to a line has a closed-form solution.

Each iteration picks a pair $(\alpha_i, \alpha_j)$ that violates the KKT conditions and solves for it exactly. The algorithm stops when no pair can be improved beyond a tolerance. `SVC._smo` implements the three steps below in about 40 lines, and handles more than two classes one-vs-rest.

1. Compute the errors $E_k = f(x_k) - y_k$ and the curvature $\eta = 2K_{ij} - K_{ii} - K_{jj}$ along the line.
2. Move to the unconstrained optimum $\alpha_j^{new} = \alpha_j - y_j(E_i - E_j)/\eta$, clipped to the interval $[L, H]$ implied by $0\le\alpha\le C$ and the equality constraint.
3. Set $\alpha_i^{new} = \alpha_i + y_iy_j(\alpha_j - \alpha_j^{new})$ and update the bias $b$ from whichever multiplier lies strictly inside $(0, C)$.

## In production

scikit-learn's `SVC` wraps LIBSVM (Chang and Lin, 2011), an SMO-type solver, and its documentation is blunt about the cost: fit time scales at least quadratically with the number of samples and may be impractical beyond tens of thousands of samples. A full kernel matrix for 100,000 points would be $10^{10}$ entries, 80 GB in 64-bit floats, so LIBSVM keeps only a cache of recently used rows and recomputes the rest. Prediction costs one kernel evaluation per support vector. The same documentation points to `LinearSVC`, built on LIBLINEAR, for large datasets, optionally after a kernel approximation such as `Nystroem`. Two habits follow. Standardise features first, because both the margin and the RBF distance depend on feature scale, and an unscaled feature dominates them. And choose by size: a kernel SVM tuned over $C$ and $\gamma$ on a log grid for up to tens of thousands of rows, a linear SVM or gradient-boosted trees beyond that.

## Exercises

1. In the widget (degree 1), vary C on overlapping blobs and watch the boundary tilt.
2. Run the demo; how many support vectors does the RBF SVM use, and how does that change with C and γ?
3. Verify the KKT conditions on the trained model: $\alpha_i = 0 \Rightarrow y_if(x_i) \ge 1$.
