---
title: Bias-Variance Trade-off & Regularisation
order: 4
summary: Decompose expected error into bias², variance and noise; recognise under- and over-fitting from learning and validation curves; control complexity with regularisation.
level: intermediate
minutes: 45
why: Every modelling decision - depth of a tree, k in kNN, degree of a polynomial, strength of regularisation - moves along the bias-variance trade-off. Understanding it tells you whether to add complexity, add data or add regularisation.
background: The decomposition was popularised for ML by Geman, Bienenstock and Doursat (1992). Regularisation goes back to Tikhonov (1943, ridge-like penalties). "Double descent" (2019) revisits the picture for very large models.
use_cases:
  - Diagnosing why a model performs badly
  - Choosing model complexity and regularisation strength
  - Deciding whether more data will help
where_used:
  - 01-house-prices
  - 02-titanic-survival
code:
  - mlscratch/model_selection.py:learning_curve
  - mlscratch/linear_model.py:Ridge
demo: demo.py
widgets:
  - bias-variance
workflow: |
  flowchart TD
    A[Compare train vs validation error] --> B{Pattern}
    B -->|both high, close together| C[High bias: underfit → more features, more complex model, less regularisation]
    B -->|train low, validation high| D[High variance: overfit → more data, regularise, simpler model, ensembles]
    B -->|both low| E[Good - check on test]
---

A model can be wrong for two different reasons, and the cures are opposite. It can be too rigid to follow the pattern, in which case more data does not help and more flexibility does. Or it can be flexible enough to follow the accidents of one particular training sample, in which case more flexibility makes it worse and more data helps. The bias-variance decomposition makes this distinction exact, and two plots tell you which case you are in.

## The decomposition

Assume the data is generated as $y = f(x) + \varepsilon$, where $f$ is the true function and $\varepsilon$ is noise with mean zero and variance $\sigma^2$. A learning algorithm receives a training set and returns a fitted function $\hat f$. The training set is a random draw, so $\hat f$ is random too: a different sample gives a different fit. Fix one input $x$ and ask for the expected squared error there, averaged over all training sets you could have drawn and over the noise in the new observation. It splits into three terms:

$$
\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}\big[(\hat f(x) - \mathbb{E}[\hat f(x)])^2\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible noise}}
$$

The derivation is one line of algebra. Write the error as $y - \hat f = (f - \mathbb{E}\hat f) + (\mathbb{E}\hat f - \hat f) + \varepsilon$ and square it. The three squared terms are the three parts above. The cross terms vanish in expectation because $\varepsilon$ is independent of the training set and has mean zero, and because $\hat f - \mathbb{E}\hat f$ has mean zero by definition.

**Bias** is the gap between the average fit and the truth: the error that remains even if you could average the model over infinitely many training sets. A straight line fitted to a sine wave has high bias. **Variance** is how far a single fit lands from that average: the error caused by having seen this sample and not another. A degree-10 polynomial through 25 points has high variance. The **noise** term $\sigma^2$ is a property of the data and no model removes it, so it is the floor for expected error.

## Worked example

The smallest example needs no model. Estimate an unknown mean $\mu = 1$ from $n = 4$ observations with noise $\sigma = 2$. The sample mean is unbiased and has variance $\sigma^2 / n = 4/4 = 1$, so its expected squared error is 1. Now use half the sample mean instead. Its expected value is 0.5, so the bias is $-0.5$ and bias² is 0.25. Halving a random variable quarters its variance, giving 0.25. The total is 0.5. The estimator that is wrong on average has half the error of the one that is right on average, because it traded 0.25 of bias² for 0.75 of variance.

The demo measures the same trade on a real fit. It draws 300 independent training sets of 25 points from $y = \sin(2\pi x) + \varepsilon$ with $\sigma = 0.3$, fits a polynomial of each degree to each set, and computes bias² and variance from the 300 predictions at each test point. The noise floor is $0.3^2 = 0.09$.

| Degree | Bias² | Variance | Noise | Total |
|-------:|------:|---------:|------:|------:|
| 1 | 0.1504 | 0.0213 | 0.090 | 0.2617 |
| 3 | 0.0034 | 0.0157 | 0.090 | 0.1091 |
| 5 | 0.0000 | 0.0280 | 0.090 | 0.1181 |
| 10 | 0.0008 | 0.6019 | 0.090 | 0.6927 |

At degree 1 the error is almost all bias: the line cannot bend. At degree 3 the curve can follow one period of the sine, bias² falls by a factor of 44, and the total is within 21% of the floor. From there each extra degree adds variance and removes nothing; at degree 10 variance alone is 0.60, more than six times the noise.

## Diagnosing with curves

You cannot compute bias and variance on real data, because you have one training set and do not know $f$. Two curves built from training and validation error give the same diagnosis indirectly. Both rely on one fact: training error measures how well the model fits the sample it saw, and the gap between training and validation error measures how much of that fit does not transfer.

A **validation curve** plots both errors against a complexity setting such as polynomial degree, tree depth or $1/\lambda$. Training error falls steadily as complexity grows. Validation error falls, reaches a minimum and rises again; left of the minimum the model underfits, right of it the model overfits. A **learning curve** plots both errors against the number of training rows. If the two curves converge to the same poor value, the model has high bias, and more rows will not move it. If a wide gap remains at the largest size, the model has high variance, and more rows will narrow it. The demo's `learning_curve` shows both cases on 400 points: a linear model ends at a training R² of 0.518 and a validation R² of 0.505, while an unpruned decision tree ends at 1.000 and 0.653.

## Regularisation: buying variance with bias

**Regularisation** is any change to training that restricts the model in exchange for stability. It repeats the shrunken-mean trade from the worked example in a full model. Ridge regression adds a penalty $\lambda\|w\|^2$ on the squared size of the weight vector $w$ to the squared-error loss, and the solution has a closed form:

$$
w = (X^\top X + \lambda I)^{-1}X^\top y
$$

With $\lambda = 0$ this is ordinary least squares. As $\lambda$ grows, the term $\lambda I$ dominates the matrix being inverted and every weight shrinks toward zero. Smaller weights mean the fitted function changes less when the training sample changes, so variance falls. The fit can no longer reach the least-squares solution, so bias rises. The total falls as long as the variance removed exceeds the bias² added, and the best $\lambda$ is the one where the two rates balance. You find it by cross-validation, never from training error, which always prefers $\lambda = 0$. In this repository the parameter is `Ridge(alpha=...)`, and the intercept is left unpenalised by centring the data first.

Other regularisers make the same trade through a different restriction: an L1 penalty sets some weights exactly to zero, early stopping limits how far gradient descent travels from its starting point, a maximum depth or minimum leaf size limits a tree, dropout perturbs a neural network during training, and bagging averages many high-variance models.

## Where the picture breaks

The decomposition is exact for squared error. For classification error there is no single agreed decomposition, and the terms do not add up in the same way, so use the idea there as a guide and not as arithmetic. The decomposition also describes an average over training sets; your one model on your one sample can be better or worse than the average.

The most common mistake is to read the diagnosis off one number. A validation error of 0.25 alone says nothing; you need the training error next to it to tell a rigid model from an unstable one. The second mistake is to respond to high variance by collecting more features, which adds flexibility, when the fix is more rows, a stronger penalty or a simpler model.

## In production

The U-shaped validation curve is not a law for every model class. Belkin, Hsu, Ma and Mandal (2019, PNAS) and Nakkiran et al. (2019, "Deep Double Descent") showed that for neural networks and some other models, test error rises as capacity approaches the point where the model can fit the training set exactly, then falls again as capacity grows well past it. Nakkiran et al. observed this when widening ResNets on CIFAR-10 and also along the number of training epochs. The reasoning in this lesson holds for the models in this course's early parts: polynomials, trees, k-nearest neighbours and penalised linear models. For large networks, do not stop a capacity sweep at the first rise in validation error, and do not assume a larger model needs a stronger penalty; measure the validation curve across the whole range you can afford.

## Exercises

1. In the widget, find the degree with the lowest test error for 15 points, then for 80 points.
2. Run the demo; where do bias² and variance cross?
3. Fit Ridge with degree-15 features and increase λ - watch the overfit curve smooth out.
