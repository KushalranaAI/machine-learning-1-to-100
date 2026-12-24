---
title: Convolutional Neural Networks
order: 4
summary: Convolution as a sliding dot product, padding and stride, parameter sharing, pooling, the im2col trick, and the convolution backward pass - implemented in NumPy.
level: advanced
minutes: 60
why: Images (and audio, and time series) have local structure that is the same everywhere. Convolutions exploit this with tiny shared filters, giving models that are far more accurate and use far fewer parameters than dense networks on images.
background: Fukushima's Neocognitron (1980) and LeCun's LeNet (1989-1998, cheque reading) introduced CNNs. AlexNet (Krizhevsky, Sutskever & Hinton, 2012) won ImageNet by a huge margin and started the deep-learning era.
use_cases:
  - Image classification, object detection, segmentation
  - Medical imaging, satellite imagery
  - Audio (spectrograms) and 1-D signals
where_used:
  - 05-digit-recognizer
prerequisites:
  - 11-neural-networks/02-mlp-backpropagation
code:
  - mlscratch/neural_network.py:im2col
  - mlscratch/neural_network.py:Conv2D
  - mlscratch/neural_network.py:MaxPool2D
demo: demo.py
pros:
  - Parameter sharing → few parameters, translation equivariance
  - Learns a hierarchy of features (edges → shapes → objects)
cons:
  - Compute-heavy; pure NumPy is slow (use PyTorch for real work)
workflow: |
  flowchart LR
    A[image C×H×W] --> B[Conv: F filters k×k → F×H×W]
    B --> C[ReLU]
    C --> D[MaxPool 2×2 → F×H/2×W/2]
    D --> E[more conv blocks]
    E --> F[Flatten → Dense → softmax]
---

A dense layer treats an image as a flat vector. It has a separate weight for every pair of input pixel and output unit, so it must learn what an edge looks like at the top left independently of what an edge looks like at the bottom right, and the number of weights grows with the square of the image size. A convolutional layer builds two facts about images into the architecture: useful patterns are small, and the same pattern can appear anywhere. It learns a few small filters and applies each one at every position.

## Convolution

A **filter** (or kernel) is a small array of weights, typically $3\times3$ per input channel. The layer slides it over the image and, at each position, computes the dot product between the filter and the patch of image under it. The result, one number per position, is a **feature map** that is large where the patch resembles the filter. A layer has $F$ filters and so produces $F$ feature maps, which become the input channels of the next layer:

$$
\text{out}[f, i, j] = \sum_{c}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} x[c,\ i\cdot s + u,\ j\cdot s + v]\;W[f, c, u, v] + b[f]
$$

Here $x[c, \cdot, \cdot]$ is channel $c$ of the input, $W[f]$ is filter $f$ with one $k\times k$ slice per input channel, $b[f]$ is its bias, and the **stride** $s$ is the number of pixels the filter moves between positions. The operation is technically cross-correlation, because the kernel is not flipped; since the weights are learned, the distinction has no practical effect.

Without padding, a $k\times k$ filter cannot be centred on border pixels, so the output is smaller than the input. **Padding** adds $p$ rows and columns of zeros on each side. The output size along one dimension of length $H$ is

$$
\left\lfloor\frac{H + 2p - k}{s}\right\rfloor + 1
$$

"Same" padding, $p = (k-1)/2$ with stride 1, keeps the size: a $3\times3$ filter with $p = 1$ maps an $8\times8$ image to $8\times8$. With $p = 0$ and $s = 2$ the same filter gives $\lfloor 5/2\rfloor + 1 = 3$.

## Why it works

Three properties follow from the definition. **Local connectivity**: each output depends on a $k\times k$ patch only, which matches the fact that neighbouring pixels are strongly correlated and distant ones are not. **Parameter sharing**: the same weights are used at every position, so an edge detector learned from one part of the image works everywhere, and the parameter count does not depend on the image size. A $3\times3$ convolution from 1 channel to 32 has $32\cdot 9 + 32 = 320$ parameters. A dense layer from a $28\times28$ image to an output of the same shape, $28\times28\times32$, would need $784 \times 25{,}088 \approx 19.7$ million weights.

**Translation equivariance**: shifting the input shifts the feature map by the same amount, so the layer responds to a pattern wherever it occurs. This holds only for shifts that are a multiple of the stride, and only away from the padded border. Convolution has no such property for rotation or scale, which is why image pipelines augment the training data with rotations and crops.

Depth supplies the large-scale structure that one small filter cannot see. The **receptive field** of a unit is the region of the input that can affect it. Two stacked $3\times3$ layers see $5\times5$ and three see $7\times7$, so later layers respond to combinations of earlier features over a wide area.

## Pooling

A feature map at full resolution is expensive to process and more precise about position than classification needs. **Max pooling** replaces each $2\times2$ block by its maximum. That halves the height and the width, so the next layer does a quarter of the work and its filters cover twice the distance in input pixels. A shift of one pixel that stays inside a block does not change the output, which gives a small amount of translation invariance. The layer has no parameters.

In the backward pass the gradient goes only to the position that held the maximum, since the other three inputs did not affect the output. `MaxPool2D` records a mask of those positions in the forward pass and multiplies the incoming gradient by it. Where several positions tie, as in an all-zero block after a ReLU, the mask marks all of them. The cost of pooling is lost position information, which matters for tasks such as segmentation that need an answer per pixel; many architectures use a stride-2 convolution in its place.

## im2col: convolution as one matrix product

Written as loops over images, filters, output positions and kernel entries, the formula is far too slow in Python. NumPy is fast only when the work is inside one array operation, so the implementation restructures the data. `im2col` copies every $C\times k\times k$ patch of the input into one row of a matrix, giving a shape of $(N\cdot H_{out}\cdot W_{out},\ Ck^2)$ for a batch of $N$ images. The filters are reshaped to $(F, Ck^2)$. The whole convolution is then `cols @ W.T`, one matrix product whose result has one row per output position and one column per filter. This is `Conv2D.forward`.

For the demo's first layer and a batch of 32 digit images of $8\times8$ with padding 1, the patch matrix is $2048 \times 9$ and the filter matrix is $8\times9$. The cost is memory: each input pixel is copied into up to $k^2$ rows, so the patch matrix is about 9 times the size of the input for a $3\times3$ filter.

## Worked example

Take a $4\times4$ image whose every row is $(0, 0, 0, 1)$, a vertical edge at the right, and the filter that the demo uses for vertical edges, with rows $(-1, 0, 1)$, $(-2, 0, 2)$, $(-1, 0, 1)$. With no padding and stride 1 the output is $(4 - 3)/1 + 1 = 2$ on each side. At the top-left position the patch is three rows of $(0, 0, 0)$ and the dot product is 0. One step to the right the patch is three rows of $(0, 0, 1)$, and the dot product is $1 + 2 + 1 = 4$. The second output row is the same, so the feature map is

$$
\begin{pmatrix} 0 & 4 \\ 0 & 4 \end{pmatrix}
$$

Zero on the flat region, 4 on the edge. The transposed filter, which detects horizontal edges, gives 0 at all four positions, because its top row of weights $(-1, -2, -1)$ and bottom row $(1, 2, 1)$ cancel when the rows of the patch are equal. A $2\times2$ max pool of the first map outputs 4.

## Backward pass

Because the forward pass is a matrix product, the backward pass is the same as for a dense layer, followed by one step that undoes the patch extraction. Let $g$ be the upstream gradient reshaped to one row per output position and one column per filter, the same layout as the forward product. The gradient for the filters is $\partial L/\partial W = g^\top\,\text{cols}$, reshaped to the filter shape. Each filter's gradient is a sum of contributions from every position where the filter was applied, which is what parameter sharing means for learning. The gradient for the bias is $\partial L/\partial b = \sum g$, summed over positions.

The gradient for the input, which the previous layer needs, is $\partial L/\partial x = \text{col2im}(g\,W)$. The product $g\,W$ gives a gradient for every entry of the patch matrix, and `col2im` adds each one back to the pixel it was copied from. A pixel that appeared in nine patches receives the sum of nine contributions, so `col2im` is a scatter-add and not a plain reshape. The tests check the result numerically.

## What it costs and where it breaks

The demo trains a network of one convolution with 8 filters, a ReLU, a max pool and a dense layer on the $8\times8$ digits. It has 1,370 parameters, 80 of them in the convolution, and reaches a test accuracy of 0.962 after 15 epochs (0.969 at epoch 10). An MLP with 40 hidden units has 3,010 parameters and reaches 0.969. The accuracies are equal within noise; the CNN gets there with fewer than half the parameters. The saving grows with resolution, because the convolution's parameter count stays fixed while a dense layer's grows with the number of pixels.

Compute is the cost. A convolution has few parameters and many multiplications, since every filter is applied at every position, and the NumPy version here is for understanding, not for training on real images. The first mistakes are usually about shapes: an output size that is off by one because of padding or stride, or a dense layer after `Flatten` sized for the wrong feature-map dimensions. Compute every layer's output size with the formula before running anything.

## In production

Simonyan and Zisserman (2015), in the VGG paper, replaced large filters with stacks of $3\times3$ ones and gave the arithmetic. Three stacked $3\times3$ layers have the same $7\times7$ receptive field as one $7\times7$ layer. With $C$ channels in and out, the stack has $3 \times 9C^2 = 27C^2$ weights against $49C^2$, a saving of 45 percent, and applies three non-linearities where the single layer applies one. In PyTorch, `nn.Conv2d` on a GPU calls cuDNN, which implements several convolution algorithms; setting `torch.backends.cudnn.benchmark = True` makes it time them for each new input shape and keep the fastest, which helps when your input sizes are fixed and hurts when they vary from batch to batch. Use $3\times3$ filters unless you have a measured reason not to, and write convolutional models in a framework.

## Exercises

1. Run the demo: apply hand-made edge filters to a digit and look at the feature maps.
2. Count the parameters of the demo CNN vs an MLP with similar accuracy.
3. Verify the output-size formula for k=5, s=2, p=1 on a 28×28 input.
