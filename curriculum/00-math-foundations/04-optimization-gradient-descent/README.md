---
title: Optimisation & Gradient Descent
order: 4
summary: How models learn - by repeatedly stepping downhill on a loss surface. SGD, momentum, RMSProp and Adam from their update rules.
level: beginner
minutes: 45
why: Almost every model in this course is trained by minimising a loss function. Gradient descent is the engine; knowing how it behaves (learning rate, momentum, scaling) explains most training problems you will ever debug.
background: Cauchy proposed gradient descent in 1847. Stochastic gradient descent (Robbins & Monro, 1951) made it practical for big data, and adaptive methods (AdaGrad 2011, RMSProp 2012, Adam 2014) made deep learning trainable.
use_cases:
  - Training linear & logistic regression on millions of rows
  - Training every neural network (CNNs, transformers)
  - Gradient boosting (each tree is a gradient step in function space)
  - Fitting any differentiable model - recommendation, forecasting, physics
where_used:
  - 01-house-prices
  - 05-digit-recognizer
prerequisites:
  - 00-math-foundations/02-calculus-gradients
code:
  - mlscratch/optim.py:SGD
  - mlscratch/optim.py:Adam
  - mlscratch/optim.py:minimize
  - mlscratch/linear_model.py:LinearRegression.fit
demo: demo.py
widgets:
  - gradient-descent
pros:
  - Works for any differentiable loss, any number of parameters
  - Memory-cheap - only the gradient is needed
  - Mini-batches scale to datasets that don't fit in memory
cons:
  - Learning rate must be tuned - too big diverges, too small crawls
  - Converges to a local minimum on non-convex losses
  - Sensitive to feature scaling (elongated valleys)
workflow: |
  flowchart LR
    A[Initialise θ] --> B[Compute loss L θ on a batch]
    B --> C[Compute gradient ∇L θ]
    C --> D[Update θ ← θ - η·∇L]
    D --> E{Converged?}
    E -- no --> B
    E -- yes --> F[Trained model]
---

Almost no model has a formula for its best parameters. Linear regression does; logistic regression, boosted trees and every neural network do not, and even for linear regression the closed form costs $O(nd^2)$ time and stops fitting in memory on large data. **Gradient descent** replaces the formula with a loop that needs only the gradient: start anywhere, step against the gradient, repeat. Most training problems you will debug, a loss that explodes, crawls or stalls, are properties of this loop.

## The update rule

The **loss function** $L(\theta)$ measures how wrong the model is with parameters $\theta$. Its gradient $\nabla L(\theta)$ points in the direction in which the loss rises fastest, so the update moves the other way:

$$
\theta_{t+1} = \theta_t - \eta \, \nabla L(\theta_t)
$$

The **learning rate** $\eta$ (eta) is the step size. The reason the step helps is one line of calculus. A first-order Taylor expansion around $\theta$ with $g = \nabla L(\theta)$ gives $L(\theta - \eta g) \approx L(\theta) - \eta\, g^\top g = L(\theta) - \eta \|g\|^2$. Since $\|g\|^2 \ge 0$, the loss goes down for a small enough $\eta$. The approximation is only valid near $\theta$, and "small enough" is set by the curvature, which the next section makes exact.

Two properties follow directly. The step length is $\eta\|g\|$, so steps shrink on their own as the gradient vanishes near a minimum, and a constant learning rate can still converge. And the update uses nothing but the gradient: memory is one vector the size of $\theta$, which is why the method scales to models with billions of parameters where anything that stores a $d \times d$ matrix cannot.

## The learning rate and the condition number

For the 1-D quadratic $L(\theta) = \tfrac{a}{2}\theta^2$ the gradient is $a\theta$ and the update is $\theta_{t+1} = (1 - \eta a)\,\theta_t$. Every step multiplies the distance to the minimum by the same factor $1 - \eta a$, so everything depends on its size and sign.

Take $a = 25$. With $\eta = 0.02$ the factor is $0.5$: the distance halves on every step and never changes sign. With $\eta = 0.06$ the factor is $-0.5$: the distance still halves, but $\theta$ jumps to the other side of the minimum each time. With $\eta = 0.1$ the factor is $-1.5$: each step lands on the other side and 50% further away, and after 20 steps the distance has grown by a factor of about 3,300. The boundaries between these regimes are $1/a = 0.04$ and $2/a = 0.08$.

| $\eta$ | behaviour |
|--------|-----------|
| $\eta < 1/a$ | smooth, monotone convergence |
| $1/a < \eta < 2/a$ | converges while oscillating around the minimum |
| $\eta > 2/a$ | **diverges**: every step overshoots further |

In $d$ dimensions the curvature differs per direction, and the curvatures are the eigenvalues $\lambda_i$ of the Hessian. There is one learning rate for all directions, so the steepest direction caps it, $\eta < 2/\lambda_{max}$, while the flattest direction shrinks by only $1 - \eta\lambda_{min}$ per step. The ratio $\kappa = \lambda_{max}/\lambda_{min}$ is the **condition number**, and the number of steps gradient descent needs grows in proportion to it. This is why unscaled features make training slow: for a linear model the curvature along a feature scales with the square of its values, so a feature measured in thousands creates a direction about a million times more curved than a feature of order one, and the loss surface becomes a long narrow valley. Standardising features (Part 4) removes the part of $\kappa$ that comes from units.

## Worked example: an elongated bowl

The demo minimises $f(x, y) = \tfrac12(x^2 + 25y^2)$ from the start $(-3.5, 1.5)$. The curvatures are 1 along $x$ and 25 along $y$, so $\kappa = 25$ and the divergence limit is $2/25 = 0.08$. With $\eta = 0.07$ the update is $x \leftarrow 0.93\,x$ and $y \leftarrow (1 - 1.75)\,y = -0.75\,y$.

The first step by hand: $x = 0.93 \times (-3.5) = -3.255$ and $y = -0.75 \times 1.5 = -1.125$, so $f = \tfrac12(10.595 + 25 \times 1.266) = 21.12$, down from $\tfrac12(12.25 + 56.25) = 34.25$. Note where the loss sits: at the start, 82% of it comes from the $y$ term, the steep direction, even though the point is further from the minimum along $x$.

| step | $x$ | $y$ | $f$ |
|------|-----|-----|-----|
| 0 | $-3.500$ | $1.500$ | $34.25$ |
| 1 | $-3.255$ | $-1.125$ | $21.12$ |
| 2 | $-3.027$ | $0.844$ | $13.48$ |
| 3 | $-2.815$ | $-0.633$ | $8.97$ |

The table shows both failure modes at once. The steep coordinate $y$ flips sign on every step, zig-zagging across the valley, while the flat coordinate $x$ loses only 7% per step. Getting $y$ to 1% of its start takes 16 steps; getting $x$ there takes 64. The demo's sweep confirms the limit: after 100 steps the loss is $0.82$ at $\eta = 0.01$ (too slow along $x$), $3 \times 10^{-6}$ at $\eta = 0.07$, $0.18$ at $\eta = 0.079$ (barely contracting along $y$) and $3{,}925$ at $\eta = 0.081$, which is past $0.08$ and diverging.

## Batch, stochastic and mini-batch

On a dataset the loss is an average over samples, $L(\theta) = \frac{1}{n}\sum_i \ell_i(\theta)$, and so is its gradient. Computing it exactly costs a pass over all $n$ samples per step. **Stochastic gradient descent** (SGD) estimates it from a random subset instead. The estimate is unbiased, meaning its average over many draws is the true gradient, and its noise has standard deviation proportional to $1/\sqrt{b}$ for a batch of $b$ samples.

That square root sets the trade-off. Going from 32 to 128 samples costs 4 times the compute per step and only halves the noise, so many cheap noisy steps beat a few exact ones for most of training. The noise has a price at the end: with a constant learning rate the parameters keep jittering around the minimum instead of settling, which is why schedules reduce $\eta$ over time. One pass over the full dataset is called an **epoch**.

| Variant | Gradient from | Trade-off |
|---------|---------------|-----------|
| **Batch GD** | all $n$ samples | exact, but one step costs a full pass |
| **Stochastic GD** | 1 random sample | cheapest step, noisiest; cannot use vectorised hardware well |
| **Mini-batch GD** | $b$ samples (32 to 512) | the default: vectorised, with noise that shrinks as $1/\sqrt{b}$ |

## Momentum, RMSProp and Adam

Plain gradient descent uses only the current gradient, which is the cause of the zig-zag above. The three optimisers below keep running statistics of past gradients, written here with $g_t$ for the gradient at step $t$. **Momentum** accumulates a velocity:

$$
v_t = \beta v_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta\, v_t
$$

Along the steep direction, successive gradients alternate in sign and cancel inside $v$. Along the flat direction they agree and add up, to a limit of $1/(1-\beta)$ times a single gradient, which is 10 times for the usual $\beta = 0.9$. **RMSProp** instead gives each parameter its own step size by dividing by a running root-mean-square of its gradients:

$$
s_t = \rho\, s_{t-1} + (1-\rho)\, g_t^2, \qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{s_t} + \epsilon}\, g_t
$$

A parameter with consistently large gradients takes small steps and one with small gradients takes large ones, which undoes much of a bad scaling. **Adam** combines both, with $m$ as the momentum average and $v$ as the squared-gradient average:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,\quad
\hat m_t = \frac{m_t}{1-\beta_1^t},\ \hat v_t = \frac{v_t}{1-\beta_2^t},\quad
\theta_{t+1} = \theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

The hats are a **bias correction**. Both averages start at 0, so early on they underestimate. With the defaults $\beta_1 = 0.9$ and $\beta_2 = 0.999$, the first step has $m_1 = 0.1\,g$ and $v_1 = 0.001\,g^2$. Corrected, $\hat m_1 = g$ and $\hat v_1 = g^2$, and the step is $\eta\, g/|g|$: exactly $\eta$ in size for every parameter. Uncorrected it would be $0.1/\sqrt{0.001} = 3.2$ times $\eta$, an oversized first step. This also shows what Adam's learning rate means: roughly the distance each parameter moves per step, whatever the size of its gradient.

That last property is also where adaptive methods break. Because the step does not shrink with the gradient, RMSProp and Adam with a constant $\eta$ hover around the minimum at a distance of order $\eta$. In the demo, RMSProp with $\eta = 0.1$ first drops below a loss of $10^{-2}$ at step 42 and then ends 150 steps at $2.8 \times 10^{-2}$, while plain gradient descent ends at $2 \times 10^{-9}$. Adaptive optimisers need a decaying learning rate to finish the job.

## From scratch

Each optimiser in `mlscratch/optim.py` is a class with one `step` method that updates a dictionary of parameters in place, using the formulas above line for line. State such as the velocity or the squared-gradient average is kept per parameter name, and Adam keeps a step counter $t$ for the bias correction. The neural network in Part 11 uses the same objects, so what you see here on two parameters is what trains the digit recogniser.

The helper `minimize` runs any of them on a function given only its gradient and returns the path, which is what the demo plots. Before you run it, predict which optimiser reaches a loss below $10^{-2}$ first on the elongated bowl. The measured answer is close: 42 steps for RMSProp, 45 for tuned gradient descent, 54 for Adam and 57 for momentum. On a problem this small and this well understood, a tuned plain method is competitive; the adaptive methods earn their place when the curvature is unknown and different for every layer.

```python
opt = Adam(lr=0.1)
params = {"theta": np.array([3.0, 2.0])}
for step in range(200):
    opt.step(params, {"theta": grad(params["theta"])})
```

## What engineers get wrong first

The first reaction to a loss that rises or turns into `NaN` is to suspect the model, when the cause is almost always a learning rate above $2/\lambda_{max}$, or unscaled features that pushed $\lambda_{max}$ up. Divide $\eta$ by 10 and standardise the inputs before changing anything else. The opposite symptom, a loss that falls very slowly, has the same two causes with the other sign: a rate far below the limit, or a large condition number that momentum or Adam can partly absorb.

The second mistake is reading a flat loss as convergence. On non-convex losses a plateau is often a saddle point, where the gradient is near zero but some direction still descends; the loss stays flat for many steps and then drops. Momentum carries the parameters through. The third is not plotting the loss per step at all. The shape of that curve, exploding, oscillating, flat or noisy, identifies each failure above in seconds, and it is the first thing to look at in any training problem.

## In production

Adam (Kingma and Ba, 2014) is the default optimiser in most deep-learning code, and PyTorch's `torch.optim.Adam` ships with the paper's settings: $\eta = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. Its common failure in practice concerns regularisation. Adding an L2 penalty to the loss puts the term $\lambda\theta$ into the gradient, where Adam divides it by $\sqrt{\hat v}$, so parameters with large gradients are regularised less than intended. Loshchilov and Hutter ("Decoupled Weight Decay Regularization", ICLR 2019) showed that subtracting $\eta\lambda\theta$ from the weights directly, outside the adaptive scaling, generalises better; that variant is `torch.optim.AdamW`, and the `Adam` class in `mlscratch/optim.py` applies its `weight_decay` the same decoupled way. If you want weight decay with an adaptive optimiser, use AdamW, and pair it with a learning-rate schedule.

## Exercises

1. In the interactive visual, find the largest learning rate that still converges on the elongated bowl. Compare it with $2/\lambda_{max}$.
2. Run the demo and compare how many steps each optimiser needs to get within $0.01$ of the minimum. Then explain why RMSProp's final loss is the worst of the four.
3. Implement **Nesterov momentum** (evaluate the gradient at $\theta - \eta\beta v$) in `mlscratch/optim.py`.
