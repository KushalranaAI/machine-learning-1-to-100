---
title: Recurrent Neural Networks
order: 5
summary: Sequences with a hidden state - the vanilla RNN, unrolling, backpropagation through time, vanishing gradients over long sequences, and why LSTMs/GRUs (and transformers) followed.
level: advanced
minutes: 45
why: Text, speech, sensor streams and time series are sequences whose meaning depends on order. RNNs process them step by step with a memory, and understanding their training (and its limits) explains the design of LSTMs, GRUs and the attention mechanism.
background: Elman (1990) and Jordan (1986) introduced simple recurrent networks. Hochreiter's 1991 thesis analysed vanishing gradients; LSTMs (Hochreiter & Schmidhuber, 1997) solved them. Transformers (Vaswani et al., 2017) replaced recurrence with attention.
use_cases:
  - Time-series forecasting and anomaly detection
  - Character/word-level language modelling
  - Speech and handwriting recognition (historically)
where_used:
  - 05-digit-recognizer
prerequisites:
  - 11-neural-networks/02-mlp-backpropagation
code:
  - mlscratch/neural_network.py:SimpleRNN
demo: demo.py
cons:
  - Sequential computation (slow); vanishing/exploding gradients over long sequences
workflow: |
  flowchart LR
    X1[x₁] --> H1[h₁]
    H0[h₀=0] --> H1
    X2[x₂] --> H2[h₂]
    H1 --> H2
    X3[x_T] --> H3[h_T]
    H2 -.-> H3
    H3 --> O[Dense → prediction]
---

A dense network takes an input of fixed size and has no notion of order. A sentence, an audio clip or a sensor log has neither property: its length varies, and what a value means depends on what came before it. Padding every sequence to a maximum length and feeding it to an MLP gives each position its own weights, so nothing learned about position 3 transfers to position 30. A recurrent neural network (RNN) reads the sequence one element at a time with the same weights at every step and carries a summary of what it has read so far.

## The recurrence

The summary is the **hidden state** $h_t$, a vector of fixed size. At each time step $t$ the network combines the current input $x_t$ with the previous state $h_{t-1}$ to produce the new state, starting from $h_0 = 0$:

$$
h_t = \tanh(x_tW_x + h_{t-1}W_h + b), \qquad \hat y = h_TW_o + b_o
$$

$W_x$ maps the input to the hidden size, $W_h$ maps the previous state to the new one, and $b$ is a bias. The $\tanh$ keeps every component of the state between $-1$ and $1$, so the state cannot grow without bound however long the sequence is. After the last step $T$, a dense layer with weights $W_o$ and bias $b_o$ turns the final state into the prediction $\hat y$. `SimpleRNN.forward` is this loop and returns $h_T$.

The same three parameters are used at every step. The number of parameters therefore does not depend on the sequence length, and one trained network accepts sequences of any length. The demo's network, with a scalar input and 16 hidden units, has $16 + 256 + 16 = 288$ recurrent parameters whether the sequence has 2 steps or 40. Sharing weights over time does for sequences what convolution does for images: a pattern learned at one position is recognised at every other. The cost is that everything the network knows about the past must fit in $h_t$. With 16 units, the first input of a 40-step sequence has to survive 39 rewrites of a 16-number state.

## Backpropagation through time (BPTT)

Training needs the gradient of the loss with respect to $W_x$, $W_h$ and $b$, and each of them was used $T$ times. The method is to **unroll** the network: write out the $T$ steps as a feed-forward network of $T$ layers that happen to share their weights, then apply ordinary backpropagation from the last layer to the first. That procedure is called backpropagation through time.

Let $\delta_t = \partial L/\partial h_t$ be the gradient arriving at the state of step $t$, and $z_t$ the value inside the $\tanh$. Since $\tanh'(z) = 1 - \tanh^2(z)$, each step computes

$$
\frac{\partial L}{\partial z_t} = \delta_t\odot(1 - h_t^2), \quad \frac{\partial L}{\partial W_x} \mathrel{+}= x_t^\top\frac{\partial L}{\partial z_t}, \quad \frac{\partial L}{\partial W_h} \mathrel{+}= h_{t-1}^\top\frac{\partial L}{\partial z_t}, \quad \delta_{t-1} = \frac{\partial L}{\partial z_t}W_h^\top
$$

where $\odot$ is the element-wise product. The first equation passes the gradient through the activation. The middle two are the dense-layer rule from the MLP lesson, with $\mathrel{+}=$ because the weights are shared: the total gradient for $W_x$ and $W_h$ is the **sum** of the contributions from every time step. The last equation hands the gradient to the previous step. `SimpleRNN.backward` runs this loop from $t = T$ down to 1. It needs every $h_t$ from the forward pass, so memory grows linearly with the sequence length.

## Vanishing and exploding gradients

The last equation is the source of the RNN's main weakness. Going back one step multiplies the gradient by the Jacobian $\text{diag}(1 - h_t^2)\,W_h^\top$. The gradient that reaches a state $k$ steps before the loss has been multiplied by $k$ of these matrices, and all of them contain the same $W_h$. This is the vanishing-gradient problem of deep networks in a worse form: an unrolled RNN is as deep as the sequence is long, and it cannot use a different, well-scaled matrix at each layer.

The $\tanh$ slopes $1 - h_t^2$ are at most 1. If the largest singular value of $W_h$ is below 1, every Jacobian shrinks the gradient and the product decays exponentially with $k$: the loss has almost no influence on how the network treats early inputs, so it cannot learn dependencies that span many steps. If the largest singular value is above 1 the product can grow exponentially instead, and one update throws the weights far from where they were. Exploding gradients have a direct fix, **gradient clipping**: when the norm of the whole gradient exceeds a threshold, rescale it to the threshold (Pascanu, Mikolov and Bengio, 2013). Clipping limits the size of a step and does nothing for a gradient that has vanished.

## Worked example

Take a hidden state of one number with $w_x = 1$, $w_h = 0.5$, $b = 0$ and the input sequence $(1, 0, 0)$. The forward pass gives $h_1 = \tanh(1) = 0.762$, then $h_2 = \tanh(0.5 \times 0.762) = 0.363$ and $h_3 = \tanh(0.5 \times 0.363) = 0.180$. The trace of the first input halves, roughly, at every step.

Now the backward pass. Each step back multiplies by $w_h(1 - h_t^2)$: the factor is $0.5 \times (1 - 0.180^2) = 0.484$ from $h_3$ to $h_2$ and $0.5 \times (1 - 0.363^2) = 0.434$ from $h_2$ to $h_1$. So $\partial h_3/\partial h_1 = 0.484 \times 0.434 = 0.210$. Two steps cost a factor of 5. At that rate 20 steps would cost a factor of about $0.5^{20} \approx 10^{-6}$.

The demo measures the same effect in a network with 16 hidden units. For random sequences of length $T$ it compares the gradient reaching the first input with the gradient reaching the last, before training, and then trains the network to output the first value of the sequence. Predicting zero gives a mean squared error of about 1.0.

| $T$ | Trained MSE | Gradient at $x_1$ / gradient at $x_T$ |
|----:|------------:|--------------------------------------:|
| 2 | 0.000 | 1.17 |
| 5 | 0.003 | 0.318 |
| 10 | 0.004 | 0.056 |
| 20 | 0.093 | 0.0019 |
| 40 | 0.226 | 0.0000011 |

From $T = 10$ to $T = 40$ the ratio falls by a factor of about 0.7 per step, and $0.7^{39} \approx 9 \times 10^{-7}$ matches the last row. The task is learned almost exactly up to 10 steps and degrades after that. These are training errors on 400 sequences, with clipping at norm 1.0, so they show the best case.

## What came after: LSTM, GRU, attention

The **LSTM** (Hochreiter and Schmidhuber, 1997) changes the path the gradient takes. It keeps a second state, the cell state $c_t$, and updates it by addition: $c_t = f_t \odot c_{t-1} + i_t \odot g_t$, where $g_t$ is a candidate update and $f_t$ and $i_t$ are **gates**, vectors between 0 and 1 computed from the current input and the previous hidden state. Along the cell state, one step back multiplies the gradient by the forget gate $f_t$ and not by a weight matrix and an activation slope. When the network sets $f_t$ near 1, the gradient passes almost unchanged for as many steps as it keeps the gate open. A third gate controls how much of the cell state is exposed as the output. The forget gate was added by Gers, Schmidhuber and Cummins (2000).

The **GRU** is a variant with two gates and no separate cell state, and fewer parameters. Both cost several times the parameters and compute of a vanilla RNN of the same hidden size, four times for the LSTM, and both remain sequential: step $t$ cannot start before step $t-1$ has finished, so a long sequence cannot be processed in parallel. **Transformers** (Vaswani et al., 2017) remove the recurrence. Every position attends to every other position directly, so the path between any two inputs has length 1 and all positions are computed at once, at a cost that grows with the square of the sequence length.

## In production

The word-level language model in the official PyTorch examples repository shows the two habits that make recurrent training work. After every backward pass it calls `torch.nn.utils.clip_grad_norm_`, which rescales the gradients of all parameters when their combined norm exceeds a limit. And it trains on long text with truncated BPTT: the text is cut into chunks of a few dozen tokens, the hidden state is carried from one chunk to the next, and it is detached from the computation graph in between (a helper named `repackage_hidden`), so the forward state spans the whole text while gradients and memory are limited to one chunk. `clip_grad_norm_` returns the norm it measured before clipping; log it, because a norm that sits at the limit on every step means the clip is setting your step size. For a new sequence model, start from `nn.LSTM` or `nn.GRU`, clip, and move to attention when the dependencies you need are longer than the chunk.

## Exercises

1. Run the demo: at what sequence length does the vanilla RNN fail the "remember the first value" task?
2. Measure the gradient norm reaching the first time step as the sequence grows.
3. Add gradient clipping to the training loop and check whether long sequences train more stably.
