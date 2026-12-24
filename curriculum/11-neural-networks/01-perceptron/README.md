---
title: The Perceptron
order: 1
summary: Rosenblatt's neuron - weighted sum, step activation, the mistake-driven learning rule, the convergence theorem, and the XOR problem that motivated multi-layer networks.
level: beginner
minutes: 30
why: The perceptron is the ancestor of every neural network. Its learning rule, its convergence guarantee and its famous failure on XOR explain why we need hidden layers and smooth activations.
background: McCulloch and Pitts modelled a neuron in 1943; Rosenblatt built the perceptron (and the Mark I hardware) in 1958. Minsky and Papert's 1969 book showed its limits (XOR), contributing to the first "AI winter".
use_cases:
  - Historical foundation of neural networks
  - Online linear classification of streaming data
  - The building block (a neuron) of every MLP
where_used:
  - 05-digit-recognizer
prerequisites:
  - 08-classification/01-logistic-regression
code:
  - mlscratch/linear_model.py:Perceptron
demo: demo.py
cons:
  - Only linearly separable problems; no probabilities
  - Never converges (keeps oscillating) on non-separable data
workflow: |
  flowchart LR
    A[x] --> B[z = wᵀx + b]
    B --> C[ŷ = step z]
    C --> D{mistake?}
    D -->|yes| E[w ← w + η y x]
    D -->|no| F[next sample]
    E --> F
---

The perceptron is the smallest trainable classifier: one weighted sum and one threshold. It matters for three reasons that outlast its limited power. Its update rule is the ancestor of every gradient-based training loop. Its convergence proof is one of the few guarantees in machine learning that fits in five lines. And its failure on one four-point dataset is the reason neural networks have hidden layers.

## The model

A perceptron (Rosenblatt, 1958) takes an input vector $x$, computes a weighted sum with weights $w$ and a bias $b$, and outputs the sign of the result:

$$
\hat y = \text{sign}(w^\top x + b) \in \{-1, +1\}
$$

The set of points where $w^\top x + b = 0$ is a hyperplane, a line in two dimensions, and the model assigns one class to each side. The vector $w$ is perpendicular to that boundary and points toward the positive side; the bias shifts the boundary away from the origin. This is the same decision rule as logistic regression and the linear support vector machine. What differs is the output, a hard label with no probability and no notion of confidence, and the way the weights are found.

Labelling the classes $-1$ and $+1$ instead of 0 and 1 makes the algebra compact. The product $y_i(w^\top x_i + b)$ is positive exactly when example $i$ is classified correctly, whichever class it belongs to, so a single inequality tests for a mistake.

## The learning rule

Training visits the examples one at a time and changes the weights only when the current example is misclassified, meaning $y_i(w^\top x_i + b) \le 0$. The correction adds the example, signed by its label and scaled by a learning rate $\eta$, to the weights:

$$
w \leftarrow w + \eta\,y_ix_i, \qquad b \leftarrow b + \eta\,y_i
$$

To see that this helps, compute the quantity that was wrong after the update. $y_i(w^\top x_i + b)$ increases by $\eta\,y_i^2(\|x_i\|^2 + 1) = \eta(\|x_i\|^2 + 1)$, which is positive. The update moves the boundary toward putting $x_i$ on its correct side, though one step may not be enough to get it there and may disturb other examples.

The rule is stochastic subgradient descent on the **perceptron loss** $\max(0, -y\,f(x))$ with $f(x) = w^\top x + b$. That loss is zero for every correctly classified point, however close to the boundary. This explains the algorithm's main weakness on separable data: it stops at the first separating hyperplane it reaches, which may pass a hair's width from some training points. The hinge loss of the support vector machine, $\max(0, 1 - y f(x))$, differs by the constant 1, and that constant is what demands a margin.

## Worked example

Train on the logical AND of two inputs: $(0,0)$, $(0,1)$ and $(1,0)$ have label $-1$ and $(1,1)$ has label $+1$. Start from $w = (0, 0)$, $b = 0$ with $\eta = 1$, and visit the points in that order.

The first point, $(0,0)$, gives $y(w^\top x + b) = 0$, which counts as a mistake. The update adds $-1 \times (0, 0)$ to $w$ and $-1$ to $b$: now $w = (0, 0)$, $b = -1$. The points $(0,1)$ and $(1,0)$ score $-1$, the correct sign, and are left alone. The point $(1,1)$ scores $-1$ with label $+1$, a mistake, so $w = (1, 1)$ and $b = 0$. That ends the first pass with 2 mistakes. In the second pass, $(0,0)$ scores 0 again and $b$ returns to $-1$; then $(0,1)$ scores $1 - 1 = 0$, another mistake, giving $w = (1, 0)$, $b = -2$.

The weights keep being pushed back and forth like this for 18 updates in total. The ninth pass makes no mistakes, with $w = (3, 2)$ and $b = -4$. Check: $(1,1)$ scores $3 + 2 - 4 = 1$, and $(1,0)$, $(0,1)$ and $(0,0)$ score $-1$, $-2$ and $-4$.

## Convergence theorem (Novikoff, 1962)

The back-and-forth always ends when a separating hyperplane exists. Suppose the data is **linearly separable** with **margin** $\gamma$: some unit-length vector $w^*$ satisfies $y_i\,w^{*\top}x_i \ge \gamma$ for every example, with the bias folded into $w$ by appending a constant 1 to each input. Suppose also that every input has length at most $R$. Then, starting from zero weights with $\eta = 1$, the perceptron makes at most $(R/\gamma)^2$ mistakes, in any order of presentation.

The proof tracks two quantities over the mistakes. Each mistake adds $y_ix_i$ to $w$, so the projection $w^\top w^*$ grows by $y_i x_i^\top w^* \ge \gamma$: after $k$ mistakes it is at least $k\gamma$. The squared length grows by $2y_iw^\top x_i + \|x_i\|^2$, and the first term is at most zero because the point was misclassified, so $\|w\|^2 \le kR^2$. A projection onto a unit vector cannot exceed the length, so $k\gamma \le \|w\| \le \sqrt{k}R$, which gives $k \le R^2/\gamma^2$.

The bound depends on the geometry and not on the number of examples or dimensions. Widely separated classes are learned in a few mistakes, and nearly touching ones take many. In the demo, two separated blobs are learned with 1 mistake against a bound of $(5.44/0.989)^2 = 30$.

## The XOR problem

The theorem promises nothing when no separating hyperplane exists, and the simplest such case has four points. XOR assigns one class to $(0,1)$ and $(1,0)$ and the other to $(0,0)$ and $(1,1)$. For a perceptron to compute it, the weights would need $b \le 0$ for the first negative point, $w_1 + b > 0$ and $w_2 + b > 0$ for the positives, and $w_1 + w_2 + b \le 0$ for the last. Adding the two middle inequalities gives $w_1 + w_2 + 2b > 0$, so $w_1 + w_2 + b > -b \ge 0$, which contradicts the fourth. No weights exist. The demo runs 1,000 passes and the accuracy stays at 0.50. Minsky and Papert's book *Perceptrons* (1969) made this limitation widely known.

Two layers solve it. XOR is the AND of an OR and a NAND, and each of those three is linearly separable. With 0/1 outputs: OR is $w = (1, 1)$, $b = -0.5$; NAND is $w = (-1, -1)$, $b = 1.5$; AND is $w = (1, 1)$, $b = -1.5$. For input $(1, 0)$, OR and NAND both output 1 and the AND of them is 1. For $(1, 1)$, NAND outputs 0 and the result is 0. The two hidden units compute new features in which the four points become separable. Those weights were chosen by hand; the perceptron rule cannot learn them, because the step function has zero gradient everywhere and gives no signal for adjusting a hidden unit. Replacing the step with a differentiable activation leads to backpropagation, the next lesson.

## What it costs and where it breaks

One pass costs $O(nd)$ and the model is $d + 1$ numbers, so the perceptron is as cheap as a classifier gets and can be trained online, one example at a time, without storing the data. Its limits follow from the sections above. On data that is not separable it never converges: the demo's noisy dataset shows 41, 43, 49, 43 and 44 mistakes in consecutive passes, with no trend, and the weights you get depend on when you stop. On separable data the solution depends on the order of the examples and has no margin.

People new to it tend to expect the mistake count to fall steadily, as a loss curve does, and to treat the final weights as the best ones. Two standard repairs exist. The **averaged perceptron** returns the average of the weight vectors over all steps instead of the last one, which is far more stable. Or change the loss: logistic regression and the linear SVM keep the same linear model and converge on non-separable data.

## In production

The averaged variant had a long working life in natural-language processing. Collins (2002, "Discriminative Training Methods for Hidden Markov Models") trained part-of-speech taggers and chunkers with the averaged perceptron and reported results better than the maximum-entropy models then standard, with a far simpler training procedure. NLTK's default English part-of-speech tagger, `averaged_perceptron_tagger`, is that algorithm. scikit-learn's `Perceptron` class is documented as equivalent to `SGDClassifier` with `loss="perceptron"`, a constant learning rate of 1 and no penalty, which shows where the model sits today: one loss option of a general stochastic-gradient trainer. If you use it, shuffle the data each pass and average the weights. If you need probabilities or a stable solution on overlapping classes, use the logistic or hinge loss in the same trainer.

## Exercises

1. Run the demo; compare the number of mistakes with the $(R/\gamma)^2$ bound.
2. Hand-pick weights for the three-perceptron XOR network and verify them.
3. Run the perceptron on non-separable data and plot errors per epoch - does it settle?
