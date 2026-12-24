---
title: Training Deep Networks
order: 3
summary: Weight initialisation (Xavier/He), vanishing and exploding gradients, SGD vs momentum vs Adam in practice, dropout, batch normalisation, weight decay and early stopping.
level: advanced
minutes: 55
why: A correct network can still fail to train - activations explode, gradients vanish, the loss plateaus, or the model memorises the training set. These techniques are what make deep networks trainable and generalise.
background: Glorot & Bengio (2010) explained initialisation; He et al. (2015) adapted it for ReLU. Dropout (Srivastava, Hinton et al., 2014), batch normalisation (Ioffe & Szegedy, 2015) and Adam (Kingma & Ba, 2014) made deep training routine.
use_cases:
  - Every deep-learning training run
  - Debugging a network that won't learn or overfits
where_used:
  - 05-digit-recognizer
prerequisites:
  - 11-neural-networks/02-mlp-backpropagation
  - 00-math-foundations/04-optimization-gradient-descent
code:
  - mlscratch/neural_network.py:Dense.__init__
  - mlscratch/neural_network.py:Dropout
  - mlscratch/neural_network.py:BatchNorm
  - mlscratch/optim.py:Adam
demo: demo.py
widgets:
  - gradient-descent
workflow: |
  flowchart TD
    A[loss not decreasing] --> B{check}
    B --> C[gradients ~0 in early layers → vanishing: ReLU, He init, batch norm]
    B --> D[loss NaN / exploding → lower lr, gradient clipping, scale inputs]
    E[train ≪ validation loss] --> F[overfitting → dropout, weight decay, early stopping, more data]
---

Backpropagation gives the correct gradient for a network of any depth, and for years deep networks still would not train. The gradient was correct and useless: after ten layers it had shrunk to nothing or grown without bound, depending on how the weights were initialised and which activation was used. Training deep networks reliably is a set of specific fixes for that problem and for the overfitting that follows once training works. Each fix targets a failure you can measure.

## Initialisation

A deep network multiplies its input by one weight matrix per layer. If each multiplication shrinks the signal a little, the activations in the last layers are numerically zero and every example looks the same to the output; if each one grows it, the activations overflow. The same holds for the gradients travelling backwards. The starting weights must therefore be scaled so that the variance of the activations stays roughly constant from layer to layer:

$$
\text{Xavier/Glorot (tanh, sigmoid)}: \mathrm{Var}(W) = \frac{2}{n_{in} + n_{out}}, \qquad \text{He (ReLU)}: \mathrm{Var}(W) = \frac{2}{n_{in}}
$$

where $n_{in}$ and $n_{out}$ are the number of inputs and outputs of the layer. The He rule (He et al., 2015) follows from a short calculation. A pre-activation is $z = \sum_{j=1}^{n_{in}} w_ja_j$ with independent zero-mean weights, so $\mathrm{Var}(z) = n_{in}\,\mathrm{Var}(w)\,\mathbb{E}[a^2]$. The inputs $a$ are ReLU outputs of the previous layer, and ReLU zeroes the negative half of a symmetric distribution, so $\mathbb E[a^2] = \tfrac12\mathrm{Var}(z_{prev})$. Requiring $\mathrm{Var}(z) = \mathrm{Var}(z_{prev})$ gives $\mathrm{Var}(w) = 2/n_{in}$. The Xavier rule (Glorot and Bengio, 2010) is the same argument without the factor of one half, averaged over the forward and backward directions.

Weights must also be random, not merely small. If all weights in a layer start equal, every unit computes the same output and receives the same gradient, so they remain identical after every update and the layer behaves as a single unit. Random initialisation breaks that symmetry.

## Worked example

Take 10 ReLU layers of width 256. The variance calculation says each layer multiplies the variance of the signal by $n_{in}\,\mathrm{Var}(w)/2 = 128\,\mathrm{Var}(w)$. With weights of standard deviation 0.01 that factor is $128 \times 10^{-4} = 0.0128$, so the standard deviation shrinks by $\sqrt{0.0128} = 0.113$ per layer and by $0.113^{10} \approx 3.4 \times 10^{-10}$ over ten. With Xavier, $\mathrm{Var}(w) = 2/512$, the factor is 0.5 per layer, or 0.707 in standard deviation. With He, $\mathrm{Var}(w) = 2/256$ and the factor is exactly 1.

The demo measures the standard deviation of the activations in that network:

| Initialisation | Layer 1 | Layer 5 | Layer 10 |
|----------------|--------:|--------:|---------:|
| std 0.01 | 0.094 | $1.6 \times 10^{-5}$ | $3.0 \times 10^{-10}$ |
| Xavier | 0.589 | 0.140 | 0.028 |
| He | 0.830 | 0.748 | 0.903 |

The measured $3.0 \times 10^{-10}$ is close to the predicted $3.4 \times 10^{-10}$. Xavier, designed for symmetric activations, loses a factor of 0.707 per layer under ReLU: $0.589 \times 0.707^9 = 0.026$, against the measured 0.028. He initialisation holds the scale.

## Vanishing and exploding gradients

The backward pass has the same structure as the forward pass. Each layer multiplies the gradient by $W^\top$ and by the activation's derivative $\varphi'$, so the gradient at the first layer is a product of one such factor per layer. Factors below 1 make it shrink exponentially with depth, a **vanishing gradient**, and the early layers stop learning while the last layers train normally. Factors above 1 make it grow exponentially, an **exploding gradient**, and the loss becomes `nan`.

The sigmoid guarantees the first failure, because its derivative is at most 0.25: ten layers scale the gradient by at most $0.25^{10} \approx 10^{-6}$. The demo measures the gradient norm at the first and last layers of a 10-layer network. With sigmoid activations it is $1.3 \times 10^{-9}$ at layer 1 and $1.3 \times 10^{-3}$ at layer 10, a ratio of a million. With ReLU and He initialisation it is $2.2 \times 10^{-3}$ and $5.1 \times 10^{-3}$. The standard remedies each remove a source of shrinkage: ReLU-family activations have derivative 1 where active, proper initialisation controls the $W^\top$ factor, batch normalisation rescales activations at every layer, and residual connections (He et al., 2016, the ResNet paper) add each block's input to its output so that the gradient has a path that skips the multiplication. For explosions, **gradient clipping** rescales the gradient when its norm exceeds a limit.

## Optimisers

Plain stochastic gradient descent uses one learning rate for every parameter and follows the gradient of the current mini-batch, which is noisy and, in a badly conditioned loss, points mostly across the valley instead of along it. **Momentum** averages recent gradients so that consistent directions accumulate and oscillating ones cancel. **Adam** (Kingma and Ba, 2015) also divides each parameter's step by a running estimate of the size of its recent gradients, which gives every parameter its own effective learning rate. Part 0 derives both.

Adam with a learning rate of $10^{-3}$ is the reasonable default because it works across a wide range of problems with little tuning. In the demo, a 64-128-10 network trained for 40 epochs on the digits reaches a validation accuracy of 0.967 with SGD, 0.970 with momentum and 0.974 with Adam, differences small enough that the choice matters less than the learning rate. For long runs, reduce the learning rate over time; a short linear warm-up followed by cosine decay is the common schedule.

## Regularisation

A network with enough parameters fits its training set exactly; in the demo's dropout experiment every configuration reaches a training accuracy of 1.000 and a validation accuracy near 0.91. Regularisation narrows that gap. **Weight decay** adds $\lambda\|W\|^2$ to the loss, which adds $2\lambda W$ to each gradient and pulls weights toward zero. **Dropout** (Srivastava et al., 2014) sets each activation to zero with probability $p$ during training and multiplies the survivors by $1/(1-p)$, so the expected activation is unchanged and the layer can be used as is at inference. No unit can rely on a particular other unit being present, which discourages co-adapted features.

**Early stopping** monitors validation loss and keeps the weights from the epoch where it was lowest. In the demo, validation loss is lowest at epoch 11 without dropout and at epoch 29 with $p = 0.5$, out of 150 epochs: dropout slowed the overfitting, though it raised the final validation accuracy only from 0.909 to 0.913 on that small dataset.

| Technique | How | Implementation |
|-----------|-----|----------------|
| **Weight decay (L2)** | add $\lambda\|W\|^2$ → gradient $+2\lambda W$ | `weight_decay=` in SGD/Adam |
| **Dropout** | during training, zero each activation with probability $p$, scale the rest by $\frac{1}{1-p}$ ("inverted dropout") | `Dropout` - identity at inference |
| **Early stopping** | stop when validation loss stops improving; keep the best weights | track `val_history_` |
| Data augmentation | random shifts/rotations/noise of inputs | (images) |

## Batch normalisation

Initialisation fixes the scale of the activations at the start of training, and the scale drifts as the weights change. **Batch normalisation** (Ioffe and Szegedy, 2015) enforces it continuously. For each feature it subtracts the mean $\mu_B$ and divides by the standard deviation $\sigma_B$ computed over the current mini-batch, then applies a learned scale $\gamma$ and shift $\beta$ so that the layer can still represent any mean and variance it needs:

$$
\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma\hat x + \beta
$$

Networks with it tolerate higher learning rates and are much less sensitive to initialisation. The cost is that the layer behaves differently in its two modes. During training each example's output depends on the other examples in its batch. At inference there may be only one example, so the layer uses running averages of $\mu$ and $\sigma^2$ collected during training. A model evaluated in training mode, or trained with very small batches whose statistics are noisy, gives wrong or unstable results. The backward pass, in `BatchNorm.backward`, must account for $\mu_B$ and $\sigma_B$ depending on every example in the batch.

## A debugging checklist

A network that fails to train gives little information: the loss stays flat or becomes `nan`, and the cause could be the data pipeline, the model, the loss function or the optimiser settings. Changing several of them at once and retraining rarely finds it. The efficient approach is to test the pieces in an order that isolates them, starting from the smallest problem the model must be able to solve.

The first test is the most informative. A model with thousands of parameters can memorise 50 examples, so if the loss on 50 examples does not approach zero, the fault is in the code and not in the difficulty of the task.

1. Overfit a tiny subset, for example 50 samples. If the loss does not reach about 0, there is a bug.
2. Check gradients numerically on a tiny model.
3. Plot training and validation loss every epoch; a gap that opens early means overfitting, two flat curves mean the model is not learning.
4. Scale the inputs, and start with Adam at a learning rate of $10^{-3}$.

## In production

A detail of weight decay changed which optimiser people use. Loshchilov and Hutter (2019, "Decoupled Weight Decay Regularization") pointed out that adding an L2 term to the loss is not the same as decaying the weights once the optimiser is Adam, because Adam divides the L2 gradient by its per-parameter scale, so weights with large gradients are decayed less. Their fix, AdamW, subtracts the decay from the weights directly. PyTorch exposes both: by default `torch.optim.Adam` applies its `weight_decay` as an L2 term in the gradient, and `torch.optim.AdamW` applies it decoupled. The `Adam` in this repository's `mlscratch/optim.py` uses the decoupled form, and its `SGD` adds the term to the gradient, which for SGD without momentum is the same thing up to a rescaling by the learning rate. Use AdamW when you want weight decay with an adaptive optimiser, and call `model.eval()` before validation or inference so that dropout is off and batch normalisation uses its running statistics.

## Exercises

1. Run the demo: compare activation statistics through 10 layers for bad, Xavier and He initialisation.
2. Find the epoch where early stopping would stop training on the digits.
3. Train the same network with dropout 0, 0.2 and 0.5; compare the train-validation gap.
