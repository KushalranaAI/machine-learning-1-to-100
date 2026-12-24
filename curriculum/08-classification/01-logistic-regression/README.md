---
title: Logistic Regression
order: 1
summary: Model the log-odds linearly, squash with the sigmoid, train by maximum likelihood (cross-entropy) with gradient descent; interpretation as odds ratios, regularisation and one-vs-rest.
level: beginner
minutes: 55
why: Logistic regression is the workhorse of binary classification - credit scoring, medicine, marketing - because it is fast, gives calibrated probabilities and interpretable coefficients. It is also a one-neuron neural network, so understanding it unlocks deep learning.
background: The logistic function was introduced by Verhulst (1838) for population growth. Berkson (1944) used it for dose-response modelling; Cox (1958) developed logistic regression as we know it.
use_cases:
  - Credit default and fraud risk scores
  - Disease risk from clinical measurements
  - Click-through and conversion prediction
  - Survival on the Titanic (Project 2)
where_used:
  - 02-titanic-survival
  - 04-spam-detector
prerequisites:
  - 00-math-foundations/02-calculus-gradients
  - 07-regression/01-linear-regression
code:
  - mlscratch/base.py:sigmoid
  - mlscratch/linear_model.py:LogisticRegression
  - cpp/include/mlcpp/logistic_regression.hpp
demo: demo.py
widgets:
  - logistic-regression
pros:
  - Probabilistic output, usually well calibrated
  - Convex loss → unique optimum, no local minima
  - Coefficients = log-odds ratios, easy to explain
cons:
  - Linear boundary unless you add features
  - Perfectly separable data → weights grow without bound (regularise!)
workflow: |
  flowchart LR
    A[x] --> B[z = wᵀx + b]
    B --> C[p = σ z]
    C --> D[loss: −y log p − 1−y log 1−p]
    D --> E[gradient Xᵀ p − y / n]
    E --> F[update w]
    F --> B
    C --> G[predict 1 if p ≥ threshold]
---

A classifier that outputs only a label cannot be thresholded, ranked or combined with costs. Logistic regression outputs a probability, obtained by passing a linear score through one fixed function, and it is trained by a loss that has a single minimum. It is the baseline for every binary classification problem, the last layer of most neural-network classifiers, and one of the few models whose weights you can read directly as effect sizes.

## From a line to a probability

A linear score $z = w^\top x + b$ can be any real number, and a probability must lie in $[0, 1]$. Fitting a line to 0/1 labels directly produces predictions below 0 and above 1. Logistic regression applies the linear model to a quantity that is unbounded: the **log-odds**. The **odds** of an event with probability $p$ are $p/(1-p)$, a number in $(0, \infty)$, and their logarithm covers the whole real line. Setting the log-odds equal to the score and solving for $p$ gives the **sigmoid** function $\sigma$:

$$
\log\frac{p}{1-p} = w^\top x + b \quad\Longleftrightarrow\quad p = \sigma(z) = \frac{1}{1+e^{-z}}
$$

The sigmoid maps 0 to 0.5, large positive scores toward 1 and large negative scores toward 0. Two identities are used repeatedly: $\sigma(-z) = 1 - \sigma(z)$ and $\sigma'(z) = \sigma(z)(1-\sigma(z))$. The model predicts class 1 when $p > 0.5$, which is when $z > 0$, so the decision boundary is the hyperplane $w^\top x + b = 0$. The boundary is linear even though the probability is not; the model can only separate classes that a flat surface can separate, unless you add transformed features. A direct implementation overflows when $z$ is very negative, since $e^{-z}$ exceeds the float range near $z = -710$. `mlscratch.base.sigmoid` uses $1/(1+e^{-z})$ for $z \ge 0$ and the equivalent $e^{z}/(1+e^{z})$ for $z < 0$, so the exponent is never positive.

## Maximum likelihood and cross-entropy

The weights are chosen to make the observed labels as probable as possible. Each label is one draw from a Bernoulli distribution with parameter $p_i$, so its probability is $p_i^{y_i}(1-p_i)^{1-y_i}$: $p_i$ if the label is 1 and $1 - p_i$ if it is 0. The rows are independent, the probabilities multiply, and taking minus the logarithm and dividing by $n$ turns the product into an average:

$$
L(w) = -\frac{1}{n}\sum_{i=1}^n \Big[y_i\log p_i + (1-y_i)\log(1-p_i)\Big]
$$

This is the **binary cross-entropy**, also called log-loss. Each row contributes minus the log of the probability the model gave to the correct label.

Squared error on the probabilities looks like a simpler choice and is a worse one for two reasons. Composed with the sigmoid it is not convex in $w$, so gradient descent can stall. And its gradient with respect to the score is $2(p - y)\,p(1-p)$, which vanishes when the model is confidently wrong: for a positive row scored at $z = -10$, $p = 4.5 \times 10^{-5}$ and the gradient is $-9 \times 10^{-5}$. The cross-entropy gradient for the same row is $p - y = -1$. Cross-entropy is convex in $w$, and the worse the mistake, the larger the correction.

## The gradient

The gradient follows from the chain rule through three steps: loss to probability, probability to score, score to weights. For one row with loss $\ell$ and $z = w^\top x$:

$$
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p}, \qquad \frac{\partial p}{\partial z} = p(1-p), \qquad \frac{\partial z}{\partial w} = x
$$

Multiplying them, the factor $p(1-p)$ cancels the denominators: $\left(-\frac{y}{p} + \frac{1-y}{1-p}\right)p(1-p) = -y(1-p) + (1-y)p = p - y$. So $\frac{\partial\ell}{\partial w} = (p - y)\,x$: the prediction error times the input, the same form as in linear regression. Averaged over the data, with an L2 penalty $\frac{\lambda}{2n}\|w\|^2$:

$$
\nabla_w L = \frac{1}{n}X^\top(p - y) + \frac{\lambda}{n}w, \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i(p_i - y_i)
$$

Setting this to zero has no closed-form solution, because $p$ depends on $w$ through the sigmoid, so the model is fitted iteratively. `LogisticRegression` uses gradient descent. Newton's method also uses the Hessian $\frac1n X^\top S X$ with $S = \mathrm{diag}(p_i(1-p_i))$ and converges in far fewer steps: in the demo, gradient descent needs 5,000 iterations and Newton's method 10 to reach the same weights. Each Newton step solves a $d \times d$ system, so it suits small $d$.

## Worked example

One row, one feature: $x = 3$, with current parameters $w = 1$ and $b = -2$. The score is $z = 3 - 2 = 1$ and $p = \sigma(1) = 0.731$. If the label is 1, the loss is $-\ln 0.731 = 0.313$, and the gradients are $(p - y)x = -0.269 \times 3 = -0.807$ for $w$ and $-0.269$ for $b$. A step with learning rate 0.1 gives $w = 1.081$ and $b = -1.973$. The new score is $1.269$, the new probability is $0.781$ and the loss has fallen to $0.248$. If the label had been 0, the loss would have been $-\ln 0.269 = 1.313$ and the gradient for $w$ would have been $0.731 \times 3 = 2.193$, nearly three times larger, in the opposite direction.

The demo generates 1,000 synthetic patients from a known model with weights 0.08 for age, 1.2 for smoker and 0.12 for BMI. The fit recovers 0.091, 1.261 and 0.096, with a test log-loss of 0.427 and an AUC of 0.822.

## Separable data and regularisation

If some hyperplane separates the two classes perfectly, the likelihood has no maximum. Multiplying $w$ and $b$ by 2 keeps the same boundary and pushes every probability closer to its correct label, so the loss falls, and it keeps falling as the weights grow without limit. Gradient descent on such data never converges; the weights drift outward more and more slowly. The demo shows $\|w\|$ at 2.64 after 100 iterations, 3.95 after 1,000 and 5.62 after 10,000.

An L2 penalty ends the drift, because growing the weights now has a cost that eventually exceeds the gain. With $C = 1$ the same data gives $\|w\| = 1.91$ and stays there. The argument `C` is the inverse of the penalty strength, $C = 1/\lambda$, so a smaller `C` means stronger regularisation. Perfect separation is common in practice whenever features outnumber rows or one feature is a near-copy of the label, and huge weights are its symptom.

## Interpreting coefficients

Because the model is linear in the log-odds, each weight has an exact meaning. Raising $x_j$ by one unit adds $w_j$ to the log-odds, which multiplies the odds by $e^{w_j}$. That factor is the **odds ratio**. In the demo the smoker weight of 1.261 gives $e^{1.261} = 3.53$: smoking multiplies the odds of the disease by 3.53 with age and BMI held fixed. One more year of age multiplies them by 1.095.

An odds ratio is not a ratio of probabilities, and reading it as one is the most common misstatement of a logistic model. A non-smoker with a probability of 0.20 has odds of 0.25. Multiplying by 3.53 gives odds of 0.88 and a probability of 0.47, which is 2.3 times the original, not 3.5. The effect on probability depends on where the row starts; the effect on odds does not. For more than two classes, `LogisticRegression` trains one binary model per class against the rest and predicts the class with the highest score; the next lesson covers the joint alternative.

## In production

Defaults differ between libraries in a way that changes the numbers you report. scikit-learn's `LogisticRegression` applies an L2 penalty with `C=1.0` unless told otherwise, so its coefficients are shrunk toward zero and are not maximum-likelihood estimates; its documentation states that regularisation is applied by default. statsmodels' `Logit` fits by unpenalised maximum likelihood, reports standard errors, and detects perfect separation, raising an error or a warning depending on the version. The same data therefore yields different odds ratios in the two libraries. Decide which question you are answering. For prediction, keep the penalty and choose `C` by cross-validation on standardised features. For reporting effect sizes, fit without a penalty and check the standard errors; a coefficient in the tens with an enormous standard error means the data is separable along that feature.

## Exercises

1. In the widget, train on "moons" with degree 1, then degree 3 - why does the polynomial version work?
2. Run the demo; compare our gradient-descent weights with a Newton-method fit.
3. Remove the regularisation on a separable dataset and watch $\|w\|$ grow every epoch.
