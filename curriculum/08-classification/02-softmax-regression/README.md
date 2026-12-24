---
title: Softmax (Multinomial) Regression
order: 2
summary: Generalise logistic regression to K classes with the softmax function and categorical cross-entropy - the output layer of every neural-network classifier.
level: intermediate
minutes: 35
why: Many problems have more than two classes (digits, species, product categories). Softmax regression handles them in one coherent probabilistic model, and its gradient is the same one that trains the last layer of every deep classifier.
background: The multinomial logit model was developed in econometrics (McFadden, 1974 - Nobel Prize 2000). The softmax name comes from it being a smooth version of argmax.
use_cases:
  - Multi-class classification (digits, species, categories)
  - The final layer of neural-network classifiers
  - Discrete choice modelling in economics
where_used:
  - 05-digit-recognizer
prerequisites:
  - 08-classification/01-logistic-regression
code:
  - mlscratch/base.py:softmax
  - mlscratch/linear_model.py:SoftmaxRegression
demo: demo.py
workflow: |
  flowchart LR
    A[x] --> B[K scores z = Wᵀx + b]
    B --> C[softmax → K probabilities]
    C --> D[cross-entropy with one-hot y]
    D --> E[gradient Xᵀ P − Y / n]
    E --> B
---

Logistic regression answers yes or no. Recognising a digit, routing a ticket or choosing the next token needs one answer out of $K$, with probabilities that sum to 1. Softmax regression is the direct generalisation: one linear score per class, one function that turns the scores into a distribution, and the same cross-entropy loss. Its output layer and loss are the ones at the end of nearly every neural-network classifier, so the details here carry over unchanged.

## The softmax function

The model keeps a weight vector $w_k$ and an intercept $b_k$ for each class and computes $K$ scores, called **logits**, for an input $x$. The **softmax** function exponentiates each logit and divides by the total:

$$
P(y = k\mid x) = \text{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad z_k = w_k^\top x + b_k
$$

The exponential makes every output positive, and the division makes them sum to 1. Softmax depends only on differences between logits: adding the same constant $c$ to every $z_k$ multiplies numerator and denominator by $e^c$ and changes nothing. Two consequences follow. With $K = 2$, dividing through by $e^{z_1}$ gives $P(y=1) = 1/(1 + e^{-(z_1 - z_0)})$, the sigmoid of the score difference, so logistic regression is the two-class case. And the parameters are redundant: adding one vector to every $w_k$ leaves all predictions unchanged, so only a penalty on the weights makes the solution unique.

The same invariance fixes a numerical problem. $e^{1000}$ overflows a 64-bit float, so the direct formula returns `nan` for logits of 1000, 1001 and 1002. Subtracting the largest logit from all of them first changes nothing mathematically and makes every exponent zero or negative. `mlscratch.base.softmax` does this, and the demo prints the result for those logits: 0.090, 0.245 and 0.665.

## Loss: categorical cross-entropy

Training maximises the probability the model assigns to the correct class of each row. Write the labels as **one-hot** vectors: row $i$ of the matrix $Y$ has a 1 in the column of its true class and 0 elsewhere. Minus the average log-probability of the true classes is the **categorical cross-entropy**:

$$
L = -\frac{1}{n}\sum_i\sum_k Y_{ik}\log P_{ik}
$$

The inner sum has one non-zero term, so each row contributes $-\log$ of the probability given to its true class. A row predicted with probability 0.9 costs 0.105, one at 0.5 costs 0.693, and one at 0.01 costs 4.6.

The loss has a reference value you should know before training. A model that predicts the uniform distribution scores $\ln K$ on every row: 0.693 for 2 classes, 2.303 for 10, 6.908 for 1,000. `SoftmaxRegression` starts with all weights at zero, so its first recorded loss on the 10-class digits data is 2.303. If a freshly initialised classifier reports a first loss far from $\ln K$, the initialisation or the loss wiring is wrong, and no amount of training will tell you so as quickly.

## Gradient

The gradient with respect to the logits is short because the logarithm undoes the exponential. For one row with true class $y$, the loss is $-\log P_y = -z_y + \log\sum_j e^{z_j}$. Differentiating with respect to $z_k$ gives $-1$ from the first term when $k = y$, and $e^{z_k} / \sum_j e^{z_j} = P_k$ from the second. So

$$
\frac{\partial L}{\partial z_k} = P_k - Y_k
$$

which is the predicted distribution minus the one-hot target, the multi-class form of the $p - y$ from logistic regression. The components sum to zero, because both distributions sum to 1: the gradient raises the true class's logit and lowers the others by the same total.

Since $z = XW + b$, the chain rule gives the parameter gradients over the dataset, with $W$ holding one column of weights per class:

$$
\nabla_W L = \frac{1}{n}X^\top(P - Y), \qquad \nabla_b L = \frac1n\sum_i (P_i - Y_i)
$$

`SoftmaxRegression.fit` is these two lines in a loop, with an optional L2 term `reg * W` added to the weight gradient. The loss is convex in $W$, so gradient descent reaches the global minimum.

## Worked example

Three classes with logits $z = (2, 1, 0.1)$. The exponentials are $7.389$, $2.718$ and $1.105$, which sum to $11.213$. The probabilities are $(0.659, 0.242, 0.099)$. If the true class is the second, the loss is $-\ln 0.242 = 1.417$, well above the $\ln 3 = 1.099$ of a uniform guess, because the model put most of its mass on the wrong class. The gradient with respect to the logits is $P - Y = (0.659, -0.758, 0.099)$. A gradient step lowers the first logit, raises the second and slightly lowers the third, and the three changes cancel.

On the digits data (10 classes, 64 pixel features) the demo's softmax model reaches a test accuracy of 0.961 and a test log-loss of 0.124. Its confusion matrix shows where the remaining errors are: 4 of the 52 test images of the digit 8 are predicted as 1, the largest off-diagonal entry.

## Softmax vs one-vs-rest

The alternative is **one-vs-rest**: train $K$ separate binary logistic models, each separating one class from all the others, and predict the class whose model gives the highest score. The $K$ models are fitted independently, so their probabilities do not sum to 1 and are normalised afterwards. Softmax fits all classes jointly, so its probabilities are consistent by construction and each weight vector is trained knowing about the competing classes.

In accuracy the two are usually close. On the digits data the demo gets 0.961 for softmax and 0.963 for one-vs-rest. The choice is decided by the structure of the labels. Softmax assumes exactly one class is true, so raising one probability must lower the others. If a row can belong to several classes at once, such as tags on an article, that coupling is wrong, and independent sigmoids are the correct model.

| | One-vs-rest logistic | Softmax |
|-|----------------------|---------|
| models | K independent binaries | one joint model |
| probabilities | don't sum to 1 (normalised afterwards) | sum to 1 by construction |
| when better | classes not mutually exclusive (multi-label) | exactly one class per sample |

## What it costs and where it breaks

The model stores $K(d + 1)$ parameters and each gradient step costs $O(ndK)$. That is negligible for 10 classes and dominant for a vocabulary of 50,000 tokens, where computing the normalising sum over all classes is the most expensive part of the output layer. The decision boundaries between classes are linear, as in logistic regression.

Softmax always returns a confident-looking distribution, including for inputs unlike anything in training; it has no way to say "none of these". Its sharpness is also arbitrary until calibrated. Dividing the logits by a **temperature** $T$ before the softmax leaves the ranking alone and changes the confidence: for logits $(2, 1, 0)$ the demo prints $(1, 0, 0)$ at $T = 0.1$, $(0.665, 0.245, 0.090)$ at $T = 1$ and $(0.367, 0.332, 0.301)$ at $T = 10$. Guo et al. (2017, "On Calibration of Modern Neural Networks") showed that modern networks are systematically over-confident and that fitting this single number on validation data corrects most of the miscalibration without changing accuracy.

## In production

PyTorch's `torch.nn.CrossEntropyLoss` takes raw logits, not probabilities. Its documentation states that the input is expected to contain unnormalised scores for each class, and internally it combines a log-softmax with the negative log-likelihood so that the logarithm of the normalising sum is computed stably, with the same subtract-the-maximum step as above. The resulting bug is common: a model that ends in a softmax layer and is then passed to this loss applies softmax twice. It still trains, since the ranking of classes is preserved, but the gradients are compressed and the loss cannot go below a floor well above zero. Output logits from the model, give them to the loss untouched, and apply softmax only where you need probabilities for reporting or thresholding.

## Exercises

1. Show that softmax with K = 2 equals a sigmoid of the score difference.
2. Run the demo: compare softmax with one-vs-rest on the digits data.
3. Add a "temperature" $T$ (softmax(z/T)); what happens to the probabilities as $T \to 0$ and $T \to \infty$?
