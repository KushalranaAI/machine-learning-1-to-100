---
title: Calculus & Gradients
order: 2
summary: Derivatives, partial derivatives, the gradient, the chain rule and the Hessian - everything needed to train a model by minimising its loss.
level: beginner
minutes: 40
why: Training a model means finding parameters that minimise a loss. The gradient tells you which way is downhill; the chain rule (backpropagation) computes it for models of any depth.
background: Newton and Leibniz invented calculus in the 1680s. Backpropagation - the chain rule applied systematically to neural networks - was popularised by Rumelhart, Hinton and Williams in 1986.
use_cases:
  - Deriving gradient-descent updates for regression and classification
  - Backpropagation in neural networks
  - Newton's method / second-order optimisers (XGBoost uses the Hessian)
  - Checking your own gradient code numerically
where_used:
  - 01-house-prices
  - 05-digit-recognizer
prerequisites:
  - 00-math-foundations/01-linear-algebra
code:
  - mlscratch/linear_model.py:LogisticRegression._fit_binary
  - mlscratch/neural_network.py:gradient_check
  - mlscratch/ensemble.py:XGBoostLike._grad_hess
demo: demo.py
workflow: |
  flowchart LR
    A[Model f x;θ] --> B[Loss L θ]
    B --> C[Derivatives ∂L/∂θᵢ]
    C --> D[Gradient ∇L]
    D --> E[Gradient descent step]
    C --> F[Chain rule → backprop]
---

Training a model means choosing parameters that make a loss small, and a model with $d$ parameters has no formula that hands you the answer in most cases. Without derivatives the only option is to try parameter values and keep the best, which needs a number of trials that grows exponentially with $d$. The gradient replaces the search with a direction: one computation tells you how to change every parameter at once to reduce the loss. This lesson builds that computation from a single slope up to backpropagation.

## Derivatives: the slope

The **derivative** of $f$ at $x$ is the rate at which the output changes when the input changes by a vanishing amount:

$$
f'(x) = \lim_{h\to 0} \frac{f(x+h) - f(x)}{h}
$$

For $f(x) = x^2$ at $x = 3$ the limit is $6$: move $x$ by $0.01$ and $f$ moves by about $0.06$. A handful of rules cover every loss in this course: $(x^n)' = n x^{n-1}$, $(e^x)' = e^x$, $(\ln x)' = 1/x$, the product rule $(fg)' = f'g + fg'$, and the **chain rule** for a function of a function:

$$
\frac{d}{dx} f(g(x)) = f'(g(x))\, g'(x)
$$

The chain rule says rates multiply along a pipeline. With $g(x) = 3x + 1$ and $f(u) = u^2$, the composite $(3x+1)^2$ has derivative $2(3x+1) \cdot 3$, which is $24$ at $x = 1$: a change in $x$ is tripled by $g$, then scaled by $2u = 8$ by $f$. Every model is such a pipeline (inputs to scores to probabilities to loss), which is why this one rule ends up doing most of the work.

## Partial derivatives and the gradient

A loss depends on many parameters, $f(\theta_1, \dots, \theta_d)$. The **partial derivative** $\partial f/\partial \theta_i$ is the ordinary derivative with respect to $\theta_i$ while every other parameter is held fixed. Stacking all $d$ of them gives the **gradient**:

$$
\nabla f(\theta) = \left[\frac{\partial f}{\partial \theta_1}, \dots, \frac{\partial f}{\partial \theta_d}\right]^\top
$$

The gradient is a vector in parameter space with two properties that matter. Its direction is the direction of **steepest increase** of $f$, so $-\nabla f$ is the direction of steepest decrease, and gradient descent (lesson 4) steps along it. Its length is the slope in that direction, so at a minimum, where no direction goes down, $\nabla f = 0$. The converse does not hold: a zero gradient also occurs at maxima and at saddle points, which is why the second derivative appears later in this lesson.

## Matrix calculus you need

Deriving a gradient one parameter at a time works, but the result for a linear model always collapses into a matrix expression. Four identities cover linear regression, Ridge and the quadratic forms that show up in PCA and Newton's method. In each, $w$ is the variable, and the gradient has the same shape as $w$.

The third row is the one to be able to derive. Write $r = Xw - y$, so the function is $r^\top r$. Changing $w$ by a small $\delta$ changes $r$ by $X\delta$ and $r^\top r$ by $2r^\top X\delta$, so the gradient is $2X^\top r$. The transpose is not decoration: $X^\top$ maps an error per sample (length $n$) back to a correction per feature (length $d$), and a gradient whose shape does not match $w$ is wrong.

| Function | Gradient w.r.t. $w$ |
|----------|-----------------------|
| $a^\top w$ | $a$ |
| $w^\top A w$ | $(A + A^\top) w$ (= $2Aw$ if $A$ symmetric) |
| $\|Xw - y\|^2$ | $2X^\top(Xw - y)$ |
| $\lambda\|w\|^2$ | $2\lambda w$ |

For mean squared error, $L(w) = \frac{1}{n}\|Xw - y\|^2$, the third row gives $\nabla L = \frac{2}{n} X^\top (Xw - y)$, the line that `LinearRegression.fit(solver="gd")` executes on every step. Adding the fourth row gives the Ridge gradient, and the demo checks both against finite differences.

## Worked example: the logistic gradient

Logistic regression predicts $p = \sigma(z)$ with $z = w^\top x$ and $\sigma(z) = 1/(1+e^{-z})$, and its loss for one sample with label $y \in \{0, 1\}$ is $\ell = -[y\ln p + (1-y)\ln(1-p)]$. The chain rule needs two local derivatives: $\sigma'(z) = \sigma(z)(1-\sigma(z)) = p(1-p)$, and $\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{p - y}{p(1-p)}$. Multiply them and the factor $p(1-p)$ cancels:

$$
\frac{\partial \ell}{\partial z} = \frac{p - y}{p(1-p)} \cdot p(1-p) = p - y, \qquad \nabla_w \ell = (p - y)\,x, \qquad \nabla_w L = \frac{1}{n}X^\top(p - y)
$$

Now with numbers. Take $x = (1, 2)$, $y = 1$ and $w = (0.5, -0.25)$. Then $z = 0.5 - 0.5 = 0$, $p = \sigma(0) = 0.5$ and $\ell = -\ln 0.5 = 0.693$. The gradient is $(0.5 - 1)(1, 2) = (-0.5, -1.0)$. One descent step with learning rate $0.1$ gives $w = (0.55, -0.15)$, so $z = 0.25$, $p = 0.562$ and $\ell = 0.576$: the loss fell by $0.117$. The second weight moved twice as far as the first because its input was twice as large; a gradient is always "error times input".

The same "prediction minus target" form appears for softmax with cross-entropy. The cancellation is the reason these losses are paired with these activations: with squared error on a sigmoid output the factor $p(1-p)$ stays in the gradient, and it is close to zero whenever the model is confident, including when it is confidently wrong, so learning stalls.

## The chain rule on a computation graph

A neural network is a longer pipeline, $L = \ell(f_3(f_2(f_1(x))))$, where each $f_k$ is a layer with its own parameters. **Backpropagation** is the chain rule evaluated in a specific order: run the network forward and store each layer's output, then walk backwards from the loss, multiplying by one local derivative per layer. Each layer receives $\partial L/\partial(\text{its output})$, computes $\partial L/\partial(\text{its parameters})$ and passes $\partial L/\partial(\text{its input})$ to the layer before it. A layer never needs to know what the rest of the network looks like.

The order is what makes it affordable. Going backwards, every intermediate product is a vector the size of one layer's output, and the whole gradient costs a small constant multiple of one forward pass, whatever the number of parameters. Perturbing parameters one at a time would cost one forward pass per parameter instead. The price is memory: every stored activation is kept until the backward pass uses it, so memory grows with depth and batch size. Part 11 implements this layer by layer.

## Second derivatives: curvature and the Hessian

The gradient says which way is down but not how far to go. The **Hessian** collects the second derivatives, which measure how fast the slope itself changes:

$$
H_{ij} = \frac{\partial^2 f}{\partial \theta_i \partial \theta_j}
$$

If $H$ is positive definite at a point where $\nabla f = 0$, the function curves upward in every direction and the point is a local minimum. If $H$ is positive semi-definite everywhere, $f$ is **convex**, and any local minimum is the global one; this holds for linear regression, logistic regression and the SVM. The demo computes the log-loss Hessian $\frac{1}{n}X^\top S X$ with $S = \mathrm{diag}(p(1-p))$ and prints eigenvalues from $0.08$ to $0.26$, all positive.

**Newton's method** divides the gradient by the curvature, $\theta \leftarrow \theta - H^{-1}\nabla f$, so it takes long steps where the surface is flat and short ones where it is sharply curved. In the demo, one gradient step with learning rate $0.5$ takes the log-loss from $0.775$ to $0.709$; one Newton step from the same point reaches $0.334$. The cost is the reason deep learning does not use it: $H$ has $d^2$ entries and solving with it takes $O(d^3)$ time, so a model with $10^6$ parameters would need 8 TB to store the Hessian in 64-bit floats. XGBoost sidesteps this by using only the per-sample second derivative $h_i$ of the loss with respect to the prediction, which sizes each leaf as $w^* = -G/(H+\lambda)$ with $G$ and $H$ the sums of first and second derivatives in the leaf.

## Checking gradients numerically

A hand-written gradient with a bug still returns numbers, and training often still makes progress, only slower or to a worse optimum. The defence is to compare each analytic partial derivative with a **central finite difference**, where $e_i$ is the unit vector along parameter $i$:

$$
\frac{\partial f}{\partial \theta_i} \approx \frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon}
$$

The central form has error proportional to $\epsilon^2$, against $\epsilon$ for the one-sided form in the definition. For $f(x) = x^2$ at $x = 3$ with $\epsilon = 0.1$, the one-sided estimate is $(9.61 - 9)/0.1 = 6.1$ and the central one is $(9.61 - 8.41)/0.2 = 6.0$. `mlscratch.neural_network.gradient_check` applies this to sampled parameters of a network, and the demo reports relative errors near $10^{-9}$; below $10^{-6}$ means the backward pass is right.

The check breaks in three places. It costs two loss evaluations per parameter, so it is a test for small models and sampled parameters, not a training method. The step $\epsilon$ has a useful range, around $10^{-5}$ to $10^{-6}$ in 64-bit floats: much smaller and the two loss values agree in so many digits that rounding error dominates. In 32-bit floats, which carry about 7 digits, no step reaches a tolerance of $10^{-6}$. And at a kink such as ReLU at zero, the two evaluation points can straddle the kink and report an error for a correct gradient.

## What engineers get wrong first

The most common bug is a missing constant, usually the $1/n$ of the mean. The direction of the gradient stays right, so the model still learns, but the effective learning rate is $n$ times larger than the one you set, and a rate that was stable on 100 samples diverges on 10,000. Exercise 3 reproduces this and shows the gradient check catching it.

The second is trusting a falling loss as evidence that the gradient is correct. A gradient with one wrong term can still point roughly downhill. The third is specific to frameworks: PyTorch adds each new gradient to the stored `.grad` instead of replacing it, so a training loop without `optimizer.zero_grad()` steps along the sum of all past gradients.

## In production

Nobody derives gradients by hand for a production network. PyTorch's autograd records each tensor operation in a graph as the forward pass runs, and `loss.backward()` walks that graph in reverse, applying the chain rule with a stored local derivative for each operation. That is reverse-mode automatic differentiation, the same algorithm as backpropagation above, and it is exact to floating-point precision, unlike finite differences. Hand derivation returns the moment you write a custom operation with its own backward function, and PyTorch ships `torch.autograd.gradcheck` for that case: it compares your backward pass with finite differences, and its documented defaults assume double-precision inputs. When you write a custom backward, run the check on a small `float64` input before training, and treat a relative error above $10^{-6}$ as a bug, not as noise.

## Exercises

1. Derive $\nabla_w$ of the Ridge loss $\frac1n\|Xw-y\|^2 + \lambda\|w\|^2$ and solve $\nabla = 0$ for the closed form.
2. Derive $\sigma'(z) = \sigma(z)(1-\sigma(z))$ from $\sigma(z) = 1/(1+e^{-z})$, then evaluate it at $z = 0$ and $z = 2$. Which input gives the larger gradient?
3. Run the demo, then break the logistic gradient on purpose (drop the $1/n$) and see the gradient check fail. Predict the size of the relative error before you run it.
