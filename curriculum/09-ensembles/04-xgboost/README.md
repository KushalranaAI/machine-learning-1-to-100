---
title: "XGBoost: Second-Order Boosting"
order: 4
summary: The regularised objective, the second-order Taylor expansion, optimal leaf weights w* = −G/(H+λ), the split-gain formula with γ, and the engineering that makes XGBoost/LightGBM fast.
level: advanced
minutes: 50
why: XGBoost (and its cousins LightGBM and CatBoost) are the go-to tools for tabular ML in industry and competitions. Their core is one elegant derivation that you can implement in ~80 lines.
background: Tianqi Chen and Carlos Guestrin released XGBoost in 2014 (paper 2016); it dominated Kaggle for years. LightGBM (Microsoft, 2017) and CatBoost (Yandex, 2017) followed with histogram-based splits and ordered target statistics.
use_cases:
  - Most tabular competition-winning solutions
  - Credit risk, fraud, click-through rate, ranking in production
where_used:
  - 02-titanic-survival
  - 01-house-prices
prerequisites:
  - 09-ensembles/03-gradient-boosting
  - 00-math-foundations/02-calculus-gradients
code:
  - mlscratch/ensemble.py:XGBoostLike
demo: demo.py
pros:
  - Principled regularisation of tree structure (λ, γ)
  - Any twice-differentiable loss with the same split code
cons:
  - Many hyper-parameters; exact split search is slow on huge data (real libraries use histograms)
workflow: |
  flowchart LR
    A[current F] --> B[per-sample gradient gᵢ and Hessian hᵢ]
    B --> C[grow tree: split gain from G, H sums]
    C --> D[leaf weight w* = −G / H + λ]
    D --> E[F ← F + η·tree]
    E --> A
---

Plain gradient boosting grows each tree to fit pseudo-residuals by squared error and only afterwards asks what value each leaf should hold for the real loss. The tree's shape and its purpose are decided by two different criteria, and regularisation is bolted on through depth limits and shrinkage. XGBoost (Chen and Guestrin, 2016) derives everything from one objective: a second-order approximation of the loss plus an explicit penalty on the tree. Out of it come a formula for the best leaf value, a score for any tree structure, and a split criterion with pruning built in.

## The regularised objective

Boosting builds the prediction as a sum of trees. At round $t$ the first $t - 1$ trees are fixed, giving a prediction $\hat y_i^{(t-1)}$ for each row, and the task is to choose the next tree $f_t$. XGBoost states that task as minimising the loss after adding the tree, plus a penalty $\Omega$ on the tree's complexity:

$$
\mathcal{L}^{(t)} = \sum_i l\big(y_i,\ \hat y_i^{(t-1)} + f_t(x_i)\big) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \tfrac{\lambda}{2}\sum_{j=1}^T w_j^2
$$

Here $T$ is the number of leaves in the tree and $w_j$ is the value, called the **leaf weight**, that leaf $j$ adds to the prediction of every row it contains. The two penalty terms do different jobs. $\gamma$ is a fixed charge per leaf, so a split must improve the loss by more than $\gamma$ to pay for the leaf it creates. $\lambda$ is an L2 penalty on the leaf weights, the same shrinkage as in ridge regression, which pulls every leaf's contribution toward zero and pulls hardest on leaves supported by few rows.

## Second-order Taylor expansion

The objective cannot be minimised directly for a general loss $l$, so XGBoost approximates the loss around the current prediction with a quadratic. For each row define the first and second derivatives of the loss with respect to the prediction, evaluated at $\hat y^{(t-1)}$: the gradient $g_i = \partial_{\hat y} l(y_i, \hat y^{(t-1)})$ and the Hessian $h_i = \partial^2_{\hat y} l(y_i, \hat y^{(t-1)})$. A second-order Taylor expansion gives

$$
\mathcal{L}^{(t)} \approx \sum_i\Big[g_if_t(x_i) + \tfrac12 h_if_t(x_i)^2\Big] + \gamma T + \tfrac\lambda2\sum_j w_j^2 + \text{const}
$$

After this step the loss function has disappeared from the algorithm. Everything that follows uses only the two numbers $g_i$ and $h_i$ per row, so supporting a new loss means supplying its first and second derivative.

A tree gives the same weight $w_j$ to every row in leaf $j$, so the sum over rows can be regrouped as a sum over leaves. Write $I_j$ for the set of rows in leaf $j$, and let $G_j = \sum_{i\in I_j}g_i$ and $H_j = \sum_{i\in I_j}h_i$:

$$
\mathcal{L}^{(t)} \approx \sum_{j=1}^T\Big[G_jw_j + \tfrac12(H_j + \lambda)w_j^2\Big] + \gamma T
$$

| Objective | $g_i$ | $h_i$ |
|-----------|-------|-------|
| squared error | $\hat y_i - y_i$ | 1 |
| logistic | $p_i - y_i$ | $p_i(1-p_i)$ |

## Optimal leaf weights and structure score

The leaves no longer interact: each bracket contains one $w_j$ and is a quadratic in it. Setting the derivative $G_j + (H_j + \lambda)w_j$ to zero gives the best weight, and substituting it back gives the best achievable objective for a tree with this structure:

$$
\boxed{w_j^* = -\frac{G_j}{H_j + \lambda}}, \qquad \mathcal{L}^* = -\frac12\sum_j\frac{G_j^2}{H_j + \lambda} + \gamma T
$$

The weight is a Newton step, gradient over curvature, damped by $\lambda$. With squared error, $h_i = 1$, so $H_j$ is the number of rows in the leaf and $-G_j$ is the sum of their residuals: at $\lambda = 0$ the weight is the mean residual, and plain gradient boosting is a special case. The demo confirms it by printing leaf weights next to mean residuals, which agree to four decimals. With $\lambda > 0$ the denominator is the row count plus $\lambda$, so a leaf with 2 rows and $\lambda = 1$ is shrunk by a third and a leaf with 200 rows by half a percent.

$\mathcal{L}^*$ is the **structure score**. It rates a tree shape without reference to leaf values, since the best values are already folded in, and lower is better. It plays the role that impurity plays in an ordinary decision tree, and unlike impurity it is derived from the loss being optimised.

## The split gain

Growing the tree means deciding whether to split a leaf. Splitting replaces one term of the structure score by two and adds a leaf, so the improvement is

$$
\text{Gain} = \frac12\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

where $L$ and $R$ are the proposed children. The tree splits only when the gain is positive, so $\gamma$ is a pruning threshold inside the growth rule. Finding the best threshold for a feature uses the sorted cumulative-sum sweep from the decision-tree lesson, applied to $g$ and $h$ instead of class counts.

A second guard, `min_child_weight`, requires $H$ to reach a minimum in each child. For squared error that is a minimum row count. For logistic loss $h_i = p_i(1-p_i)$, which is near zero for rows the model already predicts confidently, so the rule stops the tree from splitting regions where it is already certain and there is little curvature left to estimate a weight from.

## Worked example

A leaf holds four rows with squared-error loss. Their residuals $y - \hat y$ are $-2, -1, 3, 4$, so the gradients $g = \hat y - y$ are $2, 1, -3, -4$ and every $h$ is 1. Take $\lambda = 1$. Unsplit, $G = -4$ and $H = 4$: the leaf weight is $4/5 = 0.8$ and its score term is $G^2/(H + \lambda) = 16/5 = 3.2$.

Propose splitting the first two rows from the last two. The left child has $G_L = 3$, $H_L = 2$, weight $-3/3 = -1$ and score term $9/3 = 3$. The right child has $G_R = -7$, $H_R = 2$, weight $7/3 = 2.33$ and score term $49/3 = 16.33$. The gain is $\tfrac12(3 + 16.33 - 3.2) - \gamma = 8.07 - \gamma$. With $\gamma = 0$ the split is made. With $\gamma = 10$ the gain is negative and the leaf stays whole. Note the shrinkage: the mean residuals of the two children are $-1.5$ and $3.5$, and $\lambda = 1$ reduced the weights to $-1$ and $2.33$.

The demo shows both penalties on one depth-6 tree. With $\lambda = 0$ and $\gamma = 0$ it has 59 leaves and a largest weight of 3.30. Raising $\lambda$ to 10 leaves 21 leaves and a largest weight of 1.50. Raising $\gamma$ to 2 leaves 12 leaves, and $\gamma = 10$ leaves 6.

## What the real libraries add

The objective is a modest part of why XGBoost and its successors displaced earlier boosting code. On the demo's 2,000-row classification task the from-scratch second-order model and plain gradient boosting are indistinguishable: accuracy 0.897 against 0.902, AUC 0.968 for both, log-loss 0.238 against 0.240. The difference in practice is engineering that makes the same mathematics run on hundreds of millions of rows.

The exact split search sorts every feature and scans every row at every node. Production libraries replace it and add handling for the data real tables contain. Each item below removes a cost or a preprocessing step that the textbook algorithm leaves to the user, and the first is also what makes GPU training practical, since building histograms parallelises well.

- **Histogram split finding** buckets each feature into about 256 bins once, then scans bins instead of rows at each node, and builds a child's histogram by subtracting its sibling's from the parent's.
- **Sparsity-aware splits** learn a default direction at every node for rows whose value is missing, by trying both sides and keeping the better gain, so missing values need no imputation.
- **Column and row subsampling** borrow the random forest's decorrelation; **leaf-wise growth** (LightGBM) splits whichever leaf has the highest gain instead of growing level by level; **ordered boosting** (CatBoost) handles categorical features without leaking the target.

## In production

Chen and Guestrin's paper reports that of 29 winning solutions published on Kaggle's blog in 2015, 17 used XGBoost, and the pattern has held for tabular data since: Grinsztajn, Oyallon and Varoquaux (2022) benchmarked tree ensembles against deep networks on medium-sized tabular datasets and found the boosted trees still ahead. The library's defaults are a learning rate of 0.3, a maximum depth of 6, $\lambda = 1$, $\gamma = 0$ and `min_child_weight` of 1, chosen to work without tuning and not to win. Lower the learning rate to about 0.05 to 0.1 and choose the number of rounds by early stopping on a validation set. Then tune depth and `min_child_weight` first, because they control how much each tree can fit, and row and column subsampling after that. Leave missing values as they are instead of imputing them, since the split finder learns which side to send them to.

## Exercises

1. Run the demo: confirm that with squared loss and λ=0 the leaf weights equal the mean residuals.
2. Increase γ and count how many leaves the trees keep.
3. Add the "missing value default direction" to `_build`: try sending NaNs left and right, keep the better gain.
