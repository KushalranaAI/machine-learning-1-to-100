---
title: Anomaly Detection
order: 5
summary: Statistical scores (z, IQR, Mahalanobis), density-based detection with Gaussian models, and Isolation Forest - with evaluation when labels are rare.
level: intermediate
minutes: 45
why: Fraud, intrusions, equipment failures and data errors are rare and often unlabelled. Anomaly detection finds them by modelling what "normal" looks like and flagging what doesn't fit.
background: Grubbs' test (1950) and Mahalanobis distance (1936) are classical. Isolation Forest (Liu, Ting & Zhou, 2008) introduced the idea that anomalies are easier to isolate than to describe.
use_cases:
  - Credit-card fraud and insurance claims
  - Network intrusion and bot detection
  - Predictive maintenance from sensor readings
  - Data-quality monitoring
where_used:
  - 03-customer-segmentation
code:
  - mlscratch/anomaly.py:mahalanobis
  - mlscratch/anomaly.py:IsolationForest
  - mlscratch/cluster.py:GaussianMixture
demo: demo.py
pros:
  - Works without labels
  - Isolation Forest scales well and needs no distance metric
cons:
  - "\"Anomalous\" ≠ \"interesting\" - many flags are just rare-but-normal"
  - Hard to evaluate without (some) labels; threshold choice is a business decision
workflow: |
  flowchart LR
    A[mostly normal data] --> B{method}
    B --> C[statistical: z, Mahalanobis]
    B --> D[density: Gaussian / GMM likelihood]
    B --> E[isolation: random trees, path length]
    C & D & E --> F[anomaly score]
    F --> G[threshold = expected contamination / alert budget]
    G --> H[review flags, feed confirmed cases back]
---

Fraudulent transactions, failing machines and intrusions share two properties that defeat ordinary classification: there are very few examples of them, and the next one may look like none of the previous ones. Anomaly detection reverses the problem. It models what normal data looks like, using the plentiful normal examples, and scores each new point by how badly it fits. The methods differ in what "fits" means, and the difference decides which anomalies each method can see.

## Three families

The first family measures **statistical distance** from the centre of the data. A z-score per feature, the number of standard deviations from the mean, is the simplest version, and it checks each feature alone. The **Mahalanobis distance** checks them jointly, using the mean $\mu$ and covariance matrix $\Sigma$ of the normal data:

$$
D_M(x) = \sqrt{(x-\mu)^\top\Sigma^{-1}(x-\mu)}
$$

Multiplying by $\Sigma^{-1}$ rescales and rotates the space so that the data cloud becomes a unit sphere, and $D_M$ is the ordinary distance in that space. A deviation along a direction in which the data naturally varies counts for little, and the same deviation across that direction counts for a lot. If the normal data is Gaussian in $d$ dimensions, $D_M^2$ follows a chi-squared distribution with $d$ degrees of freedom, which converts a distance into a tail probability and gives a principled threshold.

The second family estimates a **density** $p(x)$ from the normal data and flags points where it falls below a threshold $\varepsilon$. A single Gaussian gives the same ranking as the Mahalanobis distance. A Gaussian mixture or a kernel density estimate handles normal data with several modes, such as a machine with distinct operating regimes, where one ellipse would put its centre in the empty space between them and call that region normal. The threshold is set on a small labelled validation set, for example by maximising F1. The third family, isolation, does without distances and densities altogether and has its own section below.

## Worked example

Two features with mean $(0, 0)$, unit variances and a correlation of 0.9, so $\Sigma = \begin{pmatrix}1 & 0.9\\0.9 & 1\end{pmatrix}$ and $\Sigma^{-1} = \frac{1}{0.19}\begin{pmatrix}1 & -0.9\\-0.9 & 1\end{pmatrix}$. Take the point $a = (2, 2)$, which follows the correlation. Then $D_M^2 = (4 - 2 \times 0.9 \times 4 + 4)/0.19 = 0.8/0.19 = 4.21$ and $D_M = 2.05$. Now take $b = (1.5, -1.5)$, which goes against it: $D_M^2 = (2.25 + 2 \times 0.9 \times 2.25 + 2.25)/0.19 = 8.55/0.19 = 45$ and $D_M = 6.71$.

Per-feature z-scores rank these two the wrong way round. Point $a$ is 2 standard deviations out on both axes and $b$ only 1.5, so a z-score rule flags $a$ first. Jointly, with two degrees of freedom the chance of exceeding a given $D_M^2$ is $e^{-D_M^2/2}$: 12% for $a$, an unremarkable point, and about $2 \times 10^{-10}$ for $b$. A 99% threshold sits at $D_M^2 = 9.21$, or $D_M = 3.03$.

The demo plants 15 anomalies among 1,000 normal points drawn from two correlated clusters; 5 of the 15 break the correlation while staying in the normal range on each axis. Of the 15 highest-scoring points, the maximum z-score rule gets 40% right and finds none of those 5. The Mahalanobis distance and a two-component mixture density both get 100% and find all 5.

## Isolation forest

The **isolation forest** (Liu, Ting and Zhou, 2008) starts from a different observation: anomalies are few and different, so a small number of random cuts is enough to separate one from the rest. Pick a random feature and a random threshold between its minimum and maximum, split the data, and repeat on each side. A point in a dense region needs many cuts before it is alone, and a point far from everything is cut off after a few.

Each tree is built on a small random subsample, 256 points in the original paper, and the anomaly score of a point is derived from its average depth across the trees. The subsample is small on purpose. It keeps trees shallow and cheap, and it thins out clusters of anomalies that would otherwise shield each other. Training cost is linear in the number of trees and the subsample size and does not depend on the dataset size beyond the sampling; no distance is ever computed, which is why the method copes with many features.

1. Build each tree on a random subsample of size $\psi$: choose a random feature and a random threshold, recurse until every point is isolated or the depth reaches $\lceil\log_2\psi\rceil$.
2. For a point $x$, record the path length $h(x)$ from the root to its leaf, and average it over the trees.
3. Normalise by $c(\psi) = 2H(\psi-1) - \frac{2(\psi-1)}{\psi}$, the average path length of an unsuccessful search in a binary search tree of $\psi$ points, where $H(i) \approx \ln i + 0.5772$ is the harmonic number.

$$
s(x) = 2^{-\frac{\mathbb E[h(x)]}{c(\psi)}} \qquad (s\to 1: \text{anomaly},\ s \lesssim 0.5: \text{normal})
$$

For $\psi = 256$, $c = 10.24$. A point isolated after 4 cuts on average scores $2^{-4/10.24} = 0.76$, a point at the average depth scores exactly 0.5, and a point at depth 12 scores 0.44.

## Evaluating with few labels

Accuracy and ROC-AUC say little when anomalies are 1 in 1,000. The base rate alone makes most alerts false: a detector that catches 99% of anomalies with a 1% false-positive rate, applied where 0.1% of points are anomalous, produces alerts of which only 9% are real. What matters is the quality of the top of the ranking, because that is the part someone will act on.

**Precision@k** asks how many of the $k$ highest-scoring points are true anomalies, and the area under the precision-recall curve summarises all values of $k$. Tie $k$ to capacity: if a team can review 50 cases a day, the threshold is the 50th highest score of the day, and precision@50 is the fraction of their time that is well spent. The demo shows why the choice of metric matters. Its isolation forest has a ROC-AUC of 0.986, which looks excellent, and a precision@15 of 0.33.

## What it costs and where it breaks

Every method encodes an assumption about what anomalies look like, and it is blind to anomalies of another kind. The isolation forest cuts along one feature at a time, so a point that is ordinary on every axis and wrong only in combination is not isolated quickly; in the demo it finds none of the 5 correlation-breaking points that the Mahalanobis distance finds. The Mahalanobis distance assumes one elliptical cloud and needs a $d \times d$ covariance estimate that is unreliable when the number of features approaches the number of rows. Density models fail in high dimensions, where every point lies in a region of low density.

Contaminated training data is the common practical failure. Anomalies in the training set inflate the estimated spread and can mask themselves and others like them, so use a robust covariance estimate or clean the training window. The other first-time mistakes are choosing the threshold as a fixed score and never revisiting it while the data drifts, evaluating on a test set with a higher share of anomalies than production has, and treating a high score as a diagnosis; the score says a point is unusual, not that it is a problem.

## In production

scikit-learn's documentation separates two tasks that are often confused. In outlier detection the training data itself contains anomalies and the estimator must fit the dense regions and ignore them; in novelty detection the training data is clean and the question is whether a new point belongs. `IsolationForest` follows the original paper's settings, 100 trees and subsamples of at most 256 points, and `EllipticEnvelope` computes the Mahalanobis distance from a robust covariance estimate (the minimum covariance determinant) so that anomalies in the training data do not distort it. The `contamination` argument only moves the threshold on the scores; it does not change the ranking. Rank by score, set the threshold from review capacity, measure precision@k on whatever labels you have, and run two detectors from different families, because the cases only one of them flags show you what each cannot see.

## Exercises

1. Run the demo; which method finds the "correlation breaking" anomalies that look normal on each axis?
2. Change the contamination parameter and plot precision vs recall.
3. Use a GMM's log-density as the score on multi-modal normal data. Why does a single Gaussian fail there?
