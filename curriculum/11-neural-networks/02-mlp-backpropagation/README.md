---
title: Multi-Layer Perceptrons & Backpropagation
order: 2
summary: Dense layers, activation functions, the forward pass, backpropagation derived layer by layer, softmax + cross-entropy, gradient checking, and the universal approximation theorem.
level: advanced
minutes: 70
why: Backpropagation is the algorithm that trains every neural network, from a 2-layer MLP to a large language model. Deriving it once - and checking it numerically - removes the magic from deep learning.
background: Backprop was discovered several times (Linnainmaa 1970 as reverse-mode autodiff, Werbos 1974) and popularised for neural nets by Rumelhart, Hinton and Williams (1986). Cybenko (1989) and Hornik (1991) proved the universal approximation theorem.
use_cases:
  - Classification and regression on tabular, image, audio and text data
  - The core of every deep learning model
where_used:
  - 05-digit-recognizer
prerequisites:
  - 11-neural-networks/01-perceptron
  - 00-math-foundations/02-calculus-gradients
  - 08-classification/02-softmax-regression
code:
  - mlscratch/neural_network.py:Dense
  - mlscratch/neural_network.py:ReLU
  - mlscratch/neural_network.py:softmax_cross_entropy
  - mlscratch/neural_network.py:Sequential
  - mlscratch/neural_network.py:gradient_check
  - mlscratch/neural_network.py:MLPClassifier
  - cpp/include/mlcpp/neural_network.hpp
demo: demo.py
widgets:
  - neural-network
pros:
  - Learns its own features; approximates any continuous function
  - Same training algorithm for any architecture
cons:
  - Many hyper-parameters, non-convex loss, needs more data
  - Less interpretable than linear models or trees
workflow: |
  flowchart LR
    A[mini-batch X] --> B[forward: zˡ = aˡ⁻¹Wˡ + bˡ, aˡ = φ zˡ]
    B --> C[loss L]
    C --> D[δᴸ = ∂L/∂zᴸ = P − Y / n]
    D --> E[backward each layer: ∂L/∂W = aᵀδ, δ ← δWᵀ ⊙ φ′]
    E --> F[optimizer step on every W, b]
    F --> A
---

A multi-layer perceptron stacks layers of units so that the early layers compute features and the last layer classifies them, which is what the hand-built XOR network did. The open question from that lesson was how to find the weights of the hidden layers, since no target value exists for a hidden unit. Backpropagation answers it: apply the chain rule from the loss backwards through the layers, reusing each layer's result for the one before it, and obtain the gradient of the loss with respect to every weight at roughly the cost of one extra forward pass.

## Layers

A **dense** (fully connected) layer connects every input to every output. For a batch of $m$ examples, layer $l$ takes the previous layer's activations $A^{(l-1)}$, an $m \times n_{l-1}$ matrix, and computes

$$
Z^{(l)} = A^{(l-1)}W^{(l)} + b^{(l)}, \qquad A^{(l)} = \varphi(Z^{(l)})
$$

where $W^{(l)}$ is an $n_{l-1} \times n_l$ weight matrix, $b^{(l)}$ a bias vector, and $\varphi$ an **activation function** applied to each entry. The pre-activations $Z$ are a linear function of the inputs; the activation makes the layer non-linear.

The non-linearity is not optional. Two linear layers compose into $xW_1W_2$, which is one linear layer with weights $W_1W_2$, so a network of any depth without activations can represent only what logistic regression can. The choice of $\varphi$ affects training more than it affects what the network can express, through its derivative, which every gradient must pass through. The sigmoid's derivative never exceeds 0.25 and is near zero for large inputs of either sign, a condition called **saturation**. ReLU has derivative exactly 1 for positive inputs, which is why it is the default for hidden layers. A network with layers 64-128-10 has $64 \times 128 + 128 + 128 \times 10 + 10 = 9{,}610$ parameters.

| Activation | $\varphi(z)$ | $\varphi'(z)$ | Notes |
|------------|-------------|---------------|-------|
| sigmoid | $\frac{1}{1+e^{-z}}$ | $\sigma(1-\sigma)$ | saturates; max gradient 0.25 → vanishing gradients |
| tanh | $\tanh z$ | $1-\tanh^2 z$ | zero-centred, still saturates |
| **ReLU** | $\max(0, z)$ | $[z > 0]$ | cheap, no saturation for $z>0$; default |
| Leaky ReLU | $\max(\alpha z, z)$ | $1$ or $\alpha$ | avoids "dead" ReLUs |

## Output layer and loss

The last layer has no hidden-layer activation; its form is set by the task. For classification into $K$ classes it outputs $K$ logits $Z^{(L)}$, the softmax turns them into probabilities $P$, and the loss is the cross-entropy $L = -\frac1m\sum_i\sum_k Y_{ik}\log P_{ik}$ against one-hot targets $Y$. This is softmax regression applied to the features computed by the hidden layers, and its gradient with respect to the logits is the same as there:

$$
\delta^{(L)} = \frac{\partial L}{\partial Z^{(L)}} = \frac{1}{m}(P - Y)
$$

`softmax_cross_entropy` returns the loss and this matrix together. Computing the two as one unit matters numerically as well as for convenience: differentiating the softmax and the logarithm separately would divide by probabilities that can be close to zero, and in the combined form that division cancels. For regression the output layer is linear, the loss is the mean squared error, and $\delta^{(L)} = \frac{2}{m}(\hat y - y)$. In both cases the starting point of the backward pass is the prediction error.

## Backpropagation, derived

Define $\delta^{(l)} = \partial L/\partial Z^{(l)}$, the sensitivity of the loss to the pre-activations of layer $l$. Suppose it is known for some layer. Since $Z^{(l)} = A^{(l-1)}W^{(l)} + b^{(l)}$, the chain rule gives the gradients of that layer's parameters and the gradient with respect to its input:

$$
\frac{\partial L}{\partial W^{(l)}} = A^{(l-1)\top}\delta^{(l)}, \qquad \frac{\partial L}{\partial b^{(l)}} = \sum_{\text{batch}}\delta^{(l)}, \qquad \frac{\partial L}{\partial A^{(l-1)}} = \delta^{(l)}W^{(l)\top}
$$

The third quantity passes through the previous layer's activation, entry by entry, to give that layer's sensitivity:

$$
\delta^{(l-1)} = \Big(\delta^{(l)}W^{(l)\top}\Big)\odot\varphi'\big(Z^{(l-1)}\big)
$$

Starting from $\delta^{(L)}$ and applying this recursion down to the first layer yields every gradient. The transposes are fixed by the indices: $Z_{ij} = \sum_k A_{ik}W_{kj}$, so $\partial L/\partial W_{kj} = \sum_i A_{ik}\,\delta_{ij} = (A^\top\delta)_{kj}$. In practice the shapes tell you: the gradient of a matrix has the shape of that matrix, and only one arrangement of the factors produces it.

Two properties make this the algorithm deep learning runs on. Each layer's backward step needs only quantities from its own forward step, its input and its pre-activations, so the layers are independent modules. In the code, `Dense` stores its input and `ReLU` stores its mask during `forward()`, each `backward(grad)` converts the gradient with respect to the output into the gradient with respect to the input and records the parameter gradients, and `Sequential.backward` calls the layers in reverse order. And the cost of the whole backward pass is a small constant multiple of the forward pass, where differentiating each of $p$ parameters separately by finite differences would cost $p$ forward passes.

## Worked example

One input, one hidden ReLU unit, one linear output, loss $(\hat y - y)^2$. Let $x = 2$, $w_1 = 0.5$, $b_1 = 0$, $w_2 = 3$, $b_2 = -1$ and the target $y = 4$. Forward: $z_1 = 0.5 \times 2 = 1$, $a_1 = \max(0, 1) = 1$, $\hat y = 3 \times 1 - 1 = 2$, and the loss is $(2 - 4)^2 = 4$.

Backward: $\delta_2 = 2(\hat y - y) = -4$. The output layer's gradients are $\partial L/\partial w_2 = a_1\delta_2 = -4$ and $\partial L/\partial b_2 = -4$. The gradient reaching the hidden activation is $\delta_2 w_2 = -12$; the ReLU was active, so its derivative is 1 and $\delta_1 = -12$. The hidden layer's gradients are $\partial L/\partial w_1 = x\,\delta_1 = -24$ and $\partial L/\partial b_1 = -12$.

A gradient step with learning rate 0.01 gives $w_1 = 0.74$, $b_1 = 0.12$, $w_2 = 3.04$, $b_2 = -0.96$. The new forward pass is $a_1 = 1.6$, $\hat y = 3.904$, and the loss is 0.0092, down from 4. Had $z_1$ been negative, the ReLU's derivative would have been 0, $\delta_1$ would have been 0, and the hidden weights would not have moved at all: that is the "dead ReLU" case in the table.

## Check your gradients

A backward pass with a wrong sign or a missing transpose still runs and often still reduces the loss slowly, so the bug shows up as a model that trains poorly, with no error message. The defence is a **gradient check**. Perturb one parameter $\theta$ by a small $\epsilon$ in each direction and compare the centred difference $\frac{L(\theta+\epsilon) - L(\theta-\epsilon)}{2\epsilon}$ with the value backpropagation produced.

For the worked example, set $w_1$ to 0.501 and 0.499. The outputs are 2.006 and 1.994, the losses 3.976036 and 4.024036, and the difference quotient is $-0.048/0.002 = -24$, matching the backpropagated value. `gradient_check` does this for a random sample of parameters and returns the largest relative error. The demo reports $3.12 \times 10^{-9}$. An error around $10^{-7}$ or smaller means the implementation is right, and one around $10^{-2}$ means a bug. Run the check in 64-bit floats on a tiny network, with dropout disabled, since random masks make the two loss evaluations differ.

## Universal approximation

How much can such a network represent? The universal approximation theorems (Cybenko, 1989; Hornik, 1991) state that a network with one hidden layer and a non-polynomial activation can approximate any continuous function on a bounded region to any accuracy, given enough hidden units. The theorem is about existence. It does not say how many units are needed, and it says nothing about whether gradient descent will find the weights.

Depth is what makes representation efficient. Some functions that a deep network computes with a modest number of units require exponentially many units in a shallow one, because each layer can reuse the features built by the layer below. Width has a floor too, as the demo shows on two concentric circles: with 1 hidden unit the accuracy is 0.500, with 2 it is 0.818, and with 3 it is 1.000, since enclosing a region in the plane takes at least three half-planes. On the two-moons data, logistic regression scores 0.858 and a network with two hidden layers of 32 units scores 0.986.

## In production

Nobody writes `backward` methods for production models. PyTorch's autograd records every tensor operation during the forward pass and runs this same reverse-mode recursion when you call `loss.backward()`. Two documented behaviours follow from the algorithm and cause real bugs. Gradients accumulate into each parameter's `.grad` across calls, so a training loop that omits `optimizer.zero_grad()` sums gradients over batches. And the forward pass must keep every intermediate activation until the backward pass has used it, so memory grows with depth times batch size; an out-of-memory error during training that does not occur at inference is this. For custom operations PyTorch ships `torch.autograd.gradcheck`, the finite-difference test above, which its documentation says to run with double-precision inputs. Use the framework's differentiation, gradient-check any backward function you write yourself, and zero the gradients every step.

## Exercises

1. In the widget, train on "circles" with 2 hidden units, then 8. Why does 2 fail?
2. Run the demo; break `ReLU.backward` on purpose and watch the gradient check fail.
3. Derive $\delta^{(L)} = P - Y$ for softmax + cross-entropy by hand.
