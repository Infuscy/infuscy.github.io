# 2. Networks that learn

*Part I, Foundations. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

A neural network is a function with many adjustable numbers. Given examples, training finds values for those numbers that turn inputs into useful predictions. This chapter builds a small network of two inputs, two hidden units and one output, nine parameters in all. It follows one training step from the forward pass to the loss, back through the gradients and on to the updated weights, checks every number with arithmetic, and ends with the data split that reveals whether a model has learned or merely memorised.

**Can you answer these three questions?** If you can, skip this chapter.

1. In the network of Figure 2.1, what are the nine parameters, and what does one gradient descent step at learning rate 0.5 make them?
2. Why is the slope of the loss with respect to a hidden weight the product of the local slopes along the path back from the loss?
3. Why can training loss keep falling while validation loss rises, and what is a test set for?

If an answer is unclear, read on. Every term is defined where it first appears. [Chapter 1](01-the-model-youre-going-to-build.md) sets out the model and the book's evidence labels; the maths here needs only arithmetic and careful bookkeeping.

## The problem

A programmer can write the rule for a tax or a sort order because the rule can be stated. Nobody can state the rule that decides which word comes next in an English sentence. The rule exists only as a tendency in examples. A **neural network** is an arithmetic function whose structure is fixed in advance and whose numbers are fitted to examples. Those numbers are called **parameters**, or **weights**; fitting them is **training**.

Take a smaller task. A table gives two measurements for each case, *x*₁ and *x*₂, and a target *t*. No formula connects them. A straight-line rule, *a*·*x*₁ + *b*·*x*₂ + *c*, has three knobs and can only tilt a flat plane. Put a layer of simple units between the input and the output and the rule can bend. Each **hidden unit** adds up its inputs with weights, applies a fixed curve, and passes the result on. The output combines the hidden units. This is a neural network: numbers in, layers of arithmetic, a prediction out.

DeepSeek-V4.1-Flash-1214 is a far larger version of the same idea, with 763.2 billion parameters in layers that turn tokens into scores for the next token (chapter 1). Every such network starts with arbitrary numbers. On an example it produces a prediction; a **loss** measures the gap between prediction and target; training changes parameters to make that gap smaller. Three questions shape the mechanism:

- **Which way should each parameter move?** A loss says how wrong a prediction is, not which of many parameters caused the error. What is needed is the slope of the loss with respect to each weight. The list of all those slopes is the **gradient**, and the procedure that computes it in one backward sweep is **backpropagation**.
- **How far should each parameter move?** The simplest rule, **gradient descent**, takes a step proportional to each slope. The proportion is the **learning rate**. It decides whether training inches towards a better setting, leaps past it, or runs away. Real training averages the slopes over a **batch** of examples before each step.
- **When has the network learned?** A network can push its error on the training examples close to zero by memorising their quirks and still fail on new examples. That gap is **overfitting**; separate validation and test sets measure it.

This chapter works through one small network with a calculator, answering all three.

## How it works

Figure 2.1 shows the network before and after one training step. The top picture holds the starting weights, chosen to keep the arithmetic simple. The bottom picture holds the weights after a single gradient descent step at learning rate 0.5. Between them lies the training loop: a forward pass produces a prediction, a loss compares it with the target, a backward pass carries slopes to every weight, and an update moves each weight against its slope.

![Figure 2.1. Two copies of a fully connected network of two inputs, two hidden units and one output, stacked vertically, compare the parameters before and after one gradient descent step. All numbers are illustrative and rounded. Inputs are x1 = 1 and x2 = 2 and the target is t = 1. In the top grey panel, headed Before the step, hidden unit 1 has weights w11 = 1.00 and w12 = −0.50 and bias b1 = 0.00, so z1 = 0.00 and a1 = 0.500; hidden unit 2 has w21 = −1.00, w22 = 1.00 and b2 = −1.00, so z2 = 0.00 and a2 = 0.500. The output has v1 = 0.80, v2 = −0.40 and bias c = 0.20, giving y = 0.400; with target t = 1 the loss is L = 0.180. A band between the panels gives the update θ ← θ − 0.5 × ∂L/∂θ and the fall in loss from 0.180 to 0.001468. In the bottom light blue panel, headed After one step, the parameters, shown in blue, are w11 = 1.06, w12 = −0.38, b1 = 0.06, w21 = −1.03, w22 = 0.94, b2 = −1.03, v1 = 0.95, v2 = −0.25 and c = 0.50. The hidden values are z1 = 0.36, a1 = 0.589, z2 = −0.18 and a2 = 0.455; the prediction is y = 0.946 and the loss is L = 0.00147.](figures/02-1-before-after-step.svg)

*Figure 2.1. A two-input, two-hidden-unit network before and after one step at learning rate 0.5, with illustrative numbers.*

### Layers of simple arithmetic

A network reads its **input** as a list of numbers, called a vector. The example uses two, *x*₁ = 1 and *x*₂ = 2. Each connection into a hidden unit carries a weight, a number by which the value travelling along the connection is multiplied. The unit adds its incoming values and a **bias**, a number added after the weighted sum. It then applies a fixed nonlinear function, its **activation**. The unit's output is also called its activation.

For hidden unit *j*, the weighted sum is *z*_j = *w*_j1*x*₁ + *w*_j2*x*₂ + *b*_j, and the activation is *a*_j = σ(*z*_j), where σ is the **sigmoid**, σ(*z*) = 1/(1 + exp(−*z*)). The sigmoid turns any real number into a value between 0 and 1: large negative inputs approach 0, large positive inputs approach 1, and σ(0) = 0.5. Its graph is an S-shaped curve. This chapter uses it because its slope at 0 is 0.25, which keeps the arithmetic clean; other activation functions serve other purposes ([Understanding Deep Learning, chapter 3](https://udlbook.github.io/udlbook/)).

The output unit is linear: it forms *y* = *v*₁*a*₁ + *v*₂*a*₂ + *c*, the hidden activations multiplied by output weights *v*₁ and *v*₂ and shifted by bias *c*. It does not squash *y*, so the prediction can be any number. The network has nine parameters: four weights and two biases in the hidden layer, two weights and one bias in the output. A **layer** is a set of units that read the same inputs. The hidden layer sits between input and output; its values are called hidden because they are not given in the data. Larger networks repeat this pattern in wider rows and more layers, often grouping weights into matrices (chapter 4); the element-by-element arithmetic is the same.

The starting weights in Figure 2.1 are chosen so that both hidden weighted sums are 0. Unit 1 has *w*₁₁ = 1.00, *w*₁₂ = −0.50 and *b*₁ = 0.00, so 1.00 × 1 + (−0.50) × 2 + 0.00 = 0. Unit 2 has *w*₂₁ = −1.00, *w*₂₂ = 1.00 and *b*₂ = −1.00, so −1.00 × 1 + 1.00 × 2 − 1.00 = 0. Both activations are therefore σ(0) = 0.500. The output weights 0.80 and −0.40 with bias 0.20 give *y* = 0.80 × 0.500 + (−0.40) × 0.500 + 0.20 = 0.400. The target is *t* = 1. These are illustrative settings, picked for hand arithmetic rather than measured from any model.

### The forward pass

The trip from input to prediction is called the **forward pass**. Hidden unit 1 computes *z*₁ = 1.00 × 1 + (−0.50) × 2 + 0.00 = 0.00 and *a*₁ = σ(0) = 0.500. Hidden unit 2 computes *z*₂ = −1.00 × 1 + 1.00 × 2 − 1.00 = 0.00 and *a*₂ = σ(0) = 0.500. The output computes *y* = 0.80 × 0.500 + (−0.40) × 0.500 + 0.20 = 0.400. With target *t* = 1, the prediction is 0.6 below the target.

Every number computed on the way is kept for the backward pass. The activations *a*₁ and *a*₂ will multiply the changes from the output layer, and the pre-activations *z*₁ and *z*₂ will set how steep the sigmoid is at this point. The forward pass is where the inputs enter the calculation; after it, the loss brings in the target and the network's job is to measure and reduce its error.

### Loss: a number for how wrong the guess is

A loss (also called a cost or an objective) compares the prediction *y* with the target *t*. For a single numerical prediction, this chapter uses **squared error**, *L* = ½(*y* − *t*)². Squaring makes misses of either sign count as positive and makes a large miss count for more than a small one. The factor ½ cancels the 2 that appears when the slope is taken, and it does not move the setting where the loss is smallest. Squared error is a standard loss for predicting a number ([Understanding Deep Learning, chapter 5](https://udlbook.github.io/udlbook/)).

At the starting point, *L* = ½(0.400 − 1)² = ½ × (−0.600)² = 0.180. The average of this loss over many examples is the quantity that training tries to lower. It is not the only measure of a model: chapter 3 uses cross-entropy, which scores the probability given to the right next token, and chapter 29 turns to the benchmarks on which a finished model is judged. The machinery of gradients is the same for either loss.

### Slope, derivative and gradient

Change one weight by a small amount and hold the others fixed. The change in the loss divided by the change in that weight is the loss's **derivative** with respect to that weight. With several weights, the slope along one weight while the others are held fixed is a **partial derivative**, written ∂*L*/∂*w*. The list of partial derivatives for every parameter is the gradient. The same words are used loosely for the same idea: a local slope.

Two signs are all that gradient descent needs. If ∂*L*/∂*w* is positive, raising *w* raises *L*, so lowering *w* lowers *L*. If it is negative, raising *w* lowers *L*. The size of the slope says how much a small nudge matters. Near the bottom of a valley the slope approaches zero, so the steps shrink.

For a tiny nudge, each operation in the network behaves like multiplication by its local slope. A sum passes a slope through unchanged. For a product *u*·*v*, the slope with respect to *u* is *v*, and the slope with respect to *v* is *u*. The function ½(*y* − *t*)² has slope *y* − *t* with respect to *y*. The sigmoid has slope σ′(*z*) = σ(*z*)(1 − σ(*z*)), which at *z* = 0 is 0.5 × 0.5 = 0.250. These are the standard rules of differentiation ([Mathematics for Machine Learning, §5.2.2](https://mml-book.github.io)).

An example with one output weight makes the idea concrete. With the hidden activations fixed at 0.500, the prediction is *y* = 0.500·*v*₁, because the other two output terms, −0.40 × 0.500 + 0.20, cancel. At *v*₁ = 0.80 the slope of *y* with respect to *v*₁ is 0.500, and the slope of *L* with respect to *y* is *y* − *t* = −0.600. The slope of the loss with respect to *v*₁ is therefore −0.600 × 0.500 = −0.300: raising *v*₁ would lower the loss. A move of 0.01 should change the loss by about 0.003 with the other weights fixed; the approximation is close because 0.01 is small relative to the curvature.

### Gradient descent and the learning rate

With a slope for each parameter, the simplest update is θ ← θ − η·∂*L*/∂θ, where η is the learning rate. This is gradient descent: move each parameter a little in the direction that lowers the loss. The whole list of gradients is computed once per step. The rule is the simplest member of a family; real optimisers add momentum, per-parameter scaling and weight decay, as chapter 18 explains, but the gradients are still their input.

Figure 2.2 shows the effect of the learning rate in the simplest case, a model with one weight *w* whose prediction is *w*·*x*. With *x* = 1 and target 1, the loss is *L*(*w*) = ½(*w* − 1)², a bowl with its lowest point at *w* = 1. Its slope is *w* − 1, so the update is *w* ← *w* − η(*w* − 1). Starting from *w* = 0, the error *e* = *w* − 1 is multiplied by 1 − η each step.

![Figure 2.2. Two panels compare learning rates for a one-weight model: prediction w × x, input x = 1, target t = 1 and loss L(w) = ½(w − 1)², starting from w = 0. The left panel plots the bowl-shaped loss curve for w from −1.6 to 4.7 and L from 0 to 6.2. A dashed vertical line marks the minimum at w = 1, L = 0. Orange numbered points joined by arrows follow learning rate 2.5: from w = 0, L = 0.5 to w = 2.5, L = 1.125, then w = −1.25, L = 2.531, then w = 4.375, L = 5.695, bouncing across the bowl and upward. The right panel is a table for five learning rates, giving the weight after step 1, the weight after step 2, the loss after step 2 and the outcome: 0.5 gives 0.50, 0.75, loss 0.0313 and converges; 1.0 gives 1.00, 1.00, loss 0 and reaches the minimum in one step; 1.5 gives 1.50, 0.75, loss 0.0313 and overshoots, then converges; 2.0 gives 2.00, 0.00, loss 0.5000 and oscillates; 2.5 gives 2.50, −1.25, loss 2.5313 and diverges. A footer gives the update w ← w − η(w − 1), says that the error w − 1 is multiplied by 1 − η each step, and notes that the numbers are illustrative and belong to this one-weight model, not the nine-parameter network of Figure 2.1.](figures/02-2-learning-rate-bowl.svg)

*Figure 2.2. Learning rate on a one-weight bowl: convergence, overshoot, oscillation and divergence, with illustrative numbers.*

The left panel of Figure 2.2 follows η = 2.5. The first step from *w* = 0 lands at *w* = 2.5 and raises the loss from 0.5 to 1.125. The second lands at −1.25, with loss 2.531; the third at 4.375, with loss 5.695. A rate that is too large jumps over the valley and magnifies the error each time. At η = 2.0 the weight alternates between 0 and 2 and the loss stays at 0.5. At η = 1.5 the first step also overshoots, to *w* = 1.5, but the next step returns to 0.75; the error reverses sign and halves, so the loss still falls. At η = 0.5 the weight approaches 1 from below, also halving the error each step. For this bowl, rates between 0 and 2 converge, and rates above 2 diverge.

The precise boundary depends on the curvature of the loss: a sharper bowl tolerates a smaller step. In a network with many weights, different directions can curve differently, so one learning rate is always a compromise. Too small a rate makes training slow; too large a rate overshoots, fails to converge or diverges ([Mathematics for Machine Learning, §7.1.1](https://mml-book.github.io)). The value 0.5 used for the tiny network is a choice for the example, not a recommended setting for larger models.

Real runs schedule the learning rate rather than holding it fixed. The V4.1 report says its learning rate was warmed up linearly over the first 2,000 steps, then held at 2.6 × 10⁻⁴ until 28 trillion tokens before decaying ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [chapter 21](21-the-pre-training-run.md)). Those numbers belong to an optimiser and a schedule that chapters 18 and 21 describe; they are not comparable with 0.5 on a nine-parameter example. They show the scale of the same two choices: how far to step and over how much data. The one-weight bowl had its slope ready to use. A network with nine parameters, or 763 billion, needs a slope for every parameter at every step; the next subsection shows how one backward sweep produces them all.

### The chain rule and backpropagation

For the nine-parameter network, the loss does not depend on *w*₁₁ directly. It depends on *y*, *y* depends on *a*₁, *a*₁ depends on *z*₁, and *z*₁ depends on *w*₁₁. For a small nudge of *w*₁₁, each link multiplies the effect: changing *w*₁₁ by a small amount changes *z*₁ by *x*₁ times that amount; *a*₁ changes by σ′(*z*₁) times the change in *z*₁; *y* changes by *v*₁ times the change in *a*₁; and *L* changes by *y* − *t* times the change in *y*. Multiplying those four local slopes gives the effect of *w*₁₁ on *L*. This is the **chain rule** ([Mathematics for Machine Learning, §5.2.2](https://mml-book.github.io)).

Backpropagation applies the chain rule through the whole graph efficiently, from the loss backwards. Figure 2.3 draws the computational graph for the example: boxes are quantities, arrows are the operations that produce them, and each arrow carries a local slope. The forward pass fills the top row with values. The backward pass starts at ∂*L*/∂*L* = 1 and, for each box, multiplies the gradient arriving from the right by the local slope on each arrow leading into it. A gradient needed along several backward branches, such as ∂*L*/∂*y*, is computed once and then multiplied along each path.

![Figure 2.3. A forward and backward computation graph for the example network, with x = (1, 2) and t = 1; all numbers are illustrative. The top light blue panel, headed Forward, runs left to right: an input box with x1 = 1 and x2 = 2 feeds two hidden-unit boxes. The first computes z1 = 1.00·1 − 0.50·2 + 0.00 = 0.00 and a1 = σ(0.00) = 0.500; the second computes z2 = −1.00·1 + 1.00·2 − 1.00 = 0.00 and a2 = σ(0.00) = 0.500. Both feed an output box, y = 0.80·0.500 − 0.40·0.500 + 0.20 = 0.40, which feeds a loss box, t = 1 and L = 0.18. The lower pale orange panel, headed Backward, repeats the starting gradient ∂L/∂y = −0.60 on three lanes that run right to left. In the first lane, multiplying by v1 = 0.80 gives ∂L/∂a1 = −0.480, then by σ′(0) = 0.250 gives ∂L/∂z1 = −0.120, then by x1 = 1, x2 = 2 and 1 gives w11 = −0.120, w12 = −0.240 and b1 = −0.120. In the second lane, multiplying by v2 = −0.40 gives ∂L/∂a2 = +0.240, then by 0.250 gives ∂L/∂z2 = +0.060, then w21 = +0.060, w22 = +0.120 and b2 = +0.060. The third lane, for the output parameters, gives ∂L/∂v1 = −0.60 × 0.50 = −0.30, ∂L/∂v2 = −0.30 and ∂L/∂c = −0.60 × 1 = −0.60. A note says each gradient is the local slope on an arrow multiplied by the gradient in the box it leaves, and that a shared gradient is computed once and reused.](figures/02-3-forward-backward-graph.svg)

*Figure 2.3. The forward values and the backward slopes of the example, with the chain rule's local factors on the arrows.*

Two properties make the procedure worth its name. First, it uses the same numbers twice: the forward pass already computed *a*₁, *a*₂, σ′(*z*₁) and σ′(*z*₂), and the backward pass reuses them. Second, each node's gradient is shared by every parameter that feeds it, so the work stays comparable to a small multiple of one forward pass even when the network has billions of parameters. Computing each parameter's slope by nudging that parameter separately would cost a full forward pass per parameter. Karpathy's micrograd video builds this backward sweep for a small graph by hand, then automates it in code ([Zero to Hero, micrograd](https://youtu.be/VMj-3S1tku0)); [Understanding Deep Learning, chapter 7](https://udlbook.github.io/udlbook/) develops the same recursion.

### The backward pass of the tiny network

With the graph in Figure 2.3, the backward pass is bookkeeping. The rules used in this chapter are collected below. Hidden unit *j* reads inputs *x*_i with weights *w*_ji and bias *b*_j; *v*_j is the output weight from hidden unit *j* and *c* the output bias. Σ_i sums over the two inputs and Σ_j over the two hidden units; θ stands for any one parameter and η for the learning rate.

```text
z_j   = Σ_i w_ji x_i + b_j                    hidden unit j's weighted sum
a_j   = σ(z_j) = 1 / (1 + exp(−z_j))          hidden unit j's activation
y     = Σ_j v_j a_j + c                       prediction
L     = ½ (y − t)²                            loss for one example

∂L/∂y   = y − t                               start here, at the loss
∂L/∂v_j = (y − t) · a_j                       output weights
∂L/∂c   = y − t                               output bias
∂L/∂a_j = (y − t) · v_j                       hidden activations
∂L/∂z_j = ∂L/∂a_j · σ′(z_j)                   through the sigmoid
σ′(z)   = σ(z) · (1 − σ(z))                   slope of the sigmoid
∂L/∂w_ji = ∂L/∂z_j · x_i                     hidden weights
∂L/∂b_j = ∂L/∂z_j                             hidden biases
θ ← θ − η · ∂L/∂θ                            gradient descent for any parameter θ
```

The loss is *L* = ½(*y* − *t*)², so its slope with respect to *y* is *y* − *t* = 0.400 − 1 = −0.600. From *y*, the three output parameters receive gradients. The slope of *y* with respect to *v*₁ is *a*₁ = 0.500, and with respect to *v*₂ is *a*₂ = 0.500; the slope with respect to *c* is 1. Multiplying by −0.600 gives ∂*L*/∂*v*₁ = ∂*L*/∂*v*₂ = −0.300 and ∂*L*/∂*c* = −0.600. The signs say that raising *v*₁, *v*₂ or *c* would lower the loss at this point.

Into the hidden layer. The slope of *y* with respect to *a*₁ is *v*₁ = 0.800, so ∂*L*/∂*a*₁ = −0.600 × 0.800 = −0.480. The sigmoid at *z*₁ = 0 has slope 0.250, so ∂*L*/∂*z*₁ = −0.480 × 0.250 = −0.120. Finally, *z*₁ is a weighted sum: its slope with respect to *w*₁₁ is *x*₁ = 1, with respect to *w*₁₂ is *x*₂ = 2, and with respect to *b*₁ is 1. Hence ∂*L*/∂*w*₁₁ = −0.120, ∂*L*/∂*w*₁₂ = −0.240 and ∂*L*/∂*b*₁ = −0.120.

For the second hidden unit the signs change. Its output weight is *v*₂ = −0.400, so increasing *a*₂ lowers *y* and moves the prediction further from 1; the loss rises. The chain is ∂*L*/∂*a*₂ = −0.600 × (−0.400) = +0.240, then ∂*L*/∂*z*₂ = +0.240 × 0.250 = +0.060, then ∂*L*/∂*w*₂₁ = +0.060, ∂*L*/∂*w*₂₂ = +0.120 and ∂*L*/∂*b*₂ = +0.060. A positive gradient makes the update lower its weight, so the step pushes this unit's weights down while raising those of unit 1.

With learning rate 0.5, every parameter moves by half its gradient in the opposite direction. For example, *w*₁₁ becomes 1.00 − 0.5 × (−0.120) = 1.06, and *w*₂₂ becomes 1.00 − 0.5 × 0.120 = 0.94. The full set of updated values is in [the reader's check](#the-readers-check). A second forward pass with the updated weights gives *z*₁ = 0.36, *a*₁ = 0.589040; *z*₂ = −0.18, *a*₂ = 0.455121; and *y* = 0.945808. The loss is ½(0.945808 − 1)² = 0.001468, down from 0.180. That is a fall by a factor of about 123 (calculated).

### Batches, steps and epochs

So far each step used a single example. Training data contains many. The loss over a dataset is the average of the per-example losses, and its gradient is the average of the per-example gradients. Computing that average over every example for every update is expensive. Instead, each step uses a batch (or **mini-batch**): a small, usually random group of examples, with its own average loss and gradient. The batch gradient is not the exact dataset gradient, but on average it points the same way; averaging more examples reduces its noise. This is **stochastic gradient descent**, where stochastic refers to the random sampling of batches ([Mathematics for Machine Learning, §7.1.3](https://mml-book.github.io)). A batch that is the whole dataset gives plain gradient descent; a batch of one is the narrowest stochastic case. The tiny step above was a batch of one.

The same calculation for a batch:

```text
L_B     = (1 / |B|) Σ_{n in B} L_n                average loss on batch B
∂L_B/∂θ = (1 / |B|) Σ_{n in B} ∂L_n/∂θ            its slope for each parameter θ
θ       ← θ − η · ∂L_B/∂θ                         one update per batch
epoch   = one pass through the training set      not one update
```

Here *B* is the batch, |*B*| its number of examples, *L*_n the loss on example *n*, and θ any one parameter. One pass through the training set is an **epoch**. If a training set has 1,000 examples and each batch holds 100, one epoch has 10 updates. A small batch makes each update cheap; a large batch gives a steadier gradient and puts more examples through each update. The choice trades one against the other, and the weights move once per batch rather than once per example.

Language models count their batches in tokens. The V4.1 report says pre-training held the batch fixed at 100.6 million tokens per step ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). With 45 trillion tokens in the run, that is about 447,316 updates (calculated, [chapter 21](21-the-pre-training-run.md)). Each token supplies a target for the next-token prediction, so the batch's 100.6 million tokens are about 100.6 million examples for the loss of chapter 3. The gradients for nearly all 763.2 billion parameters are accumulated over the batch and summed across GPUs before one update ([chapter 20](20-splitting-the-model-across-gpus.md)). The average in the formula is taken before the update: the weights move once per batch, not once per token.

### Training, validation and test data

A network that fits its examples has not necessarily learned the pattern behind them. The goal is **generalisation**: low loss on examples the network has not seen ([Understanding Deep Learning, chapter 8](https://udlbook.github.io/udlbook/)). The available data is therefore divided by use.

| Split | Role | Feeds the gradients? |
|---|---|---|
| **Training set** | Fit the weights: every batch comes from it | Yes |
| **Validation set** | Compare settings and models; decide when to stop; also called the development or dev set | No |
| **Test set** | One final estimate on unseen examples | No |

*The three roles follow [Understanding Deep Learning, chapter 8](https://udlbook.github.io/udlbook/) and [Mathematics for Machine Learning, §8.2.4](https://mml-book.github.io). Split proportions vary by project and are not fixed here.*

Settings chosen before training rather than learned from gradients, such as the learning rate, the number of hidden units or layers and how long to train, are **hyperparameters**. The validation set reports on them without supplying gradients. It is also used to decide when to stop. The test set is kept back until all such choices are finished. If test scores are consulted and models or settings are changed in response, the test set has become part of the training process in effect, and its score no longer estimates performance on truly unseen data. Mathematics for Machine Learning puts the rule plainly: do not return to training after observing the test set ([§8.2.3](https://mml-book.github.io)).

Overfitting is the condition in which loss on the training set keeps falling while loss on unseen examples stops falling or rises: the network has fitted particular examples and their noise rather than the pattern shared with new data ([Mathematics for Machine Learning, §8.2.3](https://mml-book.github.io)). **Underfitting** is the opposite failure: training loss itself stays high, because the model is too simple or training has not run long enough. A typical course of training shows both.

| Training step | Training loss | Validation loss | What it suggests |
|---|---|---|---|
| 0 | 2.40 | 2.38 | Both high: not yet fitted |
| 200 | 1.10 | 1.08 | Both falling: learning a general pattern |
| 1,000 | 0.31 | 0.45 | Validation turns up while training keeps falling: overfitting begins |
| 3,000 | 0.04 | 0.92 | Training set memorised; unseen loss poor |

*Illustrative numbers only; this is not a measured training run.*

Karpathy's makemore Part 2 builds a multilayer perceptron and uses a train, dev and test split to show underfitting and overfitting in practice ([Zero to Hero, makemore Part 2](https://youtu.be/TCH_1BHY58I)). Methods that limit overfitting are called **regularisation**. They include adding a penalty for large weights (**weight decay**), randomly dropping units during training (**dropout**) and stopping when validation loss stops improving (**early stopping**); [Understanding Deep Learning, chapter 9](https://udlbook.github.io/udlbook/) treats them. This chapter stops at the principle: a falling training loss alone is not evidence of learning, and a validation set is what makes overfitting visible. Validation has limits too: if its examples differ systematically from the examples the model will meet, low validation loss can still overstate real-world performance. That is a matter of data collection, taken up in [chapter 17](17-data.md) and [chapter 29](29-measuring-the-model.md).

### From one step to a training run

One step of this chapter is a whole training loop in miniature. For each batch: run the forward pass; average the losses; run the backward pass for the gradients; update every parameter; fetch the next batch. A run repeats this for many batches, for a planned number of steps or until validation loss stops improving.

The V4.1 report gives the same loop at scale: batches of 100.6 million tokens, 45 trillion tokens in all, and a learning rate warmed up to 2.6 × 10⁻⁴ and later decayed ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [chapter 21](21-the-pre-training-run.md)). Its optimisers turn gradients into steps differently from the plain rule above ([chapter 18](18-optimisers.md)), and its loss is the next-token loss of chapter 3. Neither change removes the need for gradients or for held-out data.

## The reader's check

Train the network in Figure 2.1 for one step by hand. Use input *x*₁ = 1, *x*₂ = 2, target *t* = 1 and learning rate 0.5. Find the nine gradients, the nine updated parameters and the loss after the step. You need:

- The starting parameters. Hidden unit 1: *w*₁₁ = 1.00, *w*₁₂ = −0.50, *b*₁ = 0.00. Hidden unit 2: *w*₂₁ = −1.00, *w*₂₂ = 1.00, *b*₂ = −1.00. Output: *v*₁ = 0.80, *v*₂ = −0.40, *c* = 0.20.
- Both hidden units use σ(*z*) = 1/(1 + exp(−*z*)). At *z* = 0, σ(0) = 0.500 and σ′(0) = σ(0) × (1 − σ(0)) = 0.250.
- The loss is *L* = ½(*y* − *t*)². Each parameter θ changes to θ − 0.5 × ∂*L*/∂θ.
- The starting forward values are *z*₁ = *z*₂ = 0, *a*₁ = *a*₂ = 0.500, *y* = 0.400 and *L* = 0.180.

Try it before reading on.

| Quantity | Working | Gradient |
|---|---|---|
| ∂*L*/∂*y* | *y* − *t* = 0.400 − 1 | −0.600 |
| ∂*L*/∂*v*₁ | (*y* − *t*) × *a*₁ = −0.600 × 0.500 | −0.300 |
| ∂*L*/∂*v*₂ | (*y* − *t*) × *a*₂ = −0.600 × 0.500 | −0.300 |
| ∂*L*/∂*c* | *y* − *t* | −0.600 |
| ∂*L*/∂*a*₁ | (*y* − *t*) × *v*₁ = −0.600 × 0.800 | −0.480 |
| ∂*L*/∂*z*₁ | −0.480 × σ′(0) = −0.480 × 0.250 | −0.120 |
| ∂*L*/∂*w*₁₁ | ∂*L*/∂*z*₁ × *x*₁ = −0.120 × 1 | −0.120 |
| ∂*L*/∂*w*₁₂ | ∂*L*/∂*z*₁ × *x*₂ = −0.120 × 2 | −0.240 |
| ∂*L*/∂*b*₁ | ∂*L*/∂*z*₁ × 1 | −0.120 |
| ∂*L*/∂*a*₂ | (*y* − *t*) × *v*₂ = −0.600 × (−0.400) | +0.240 |
| ∂*L*/∂*z*₂ | 0.240 × σ′(0) = 0.240 × 0.250 | +0.060 |
| ∂*L*/∂*w*₂₁ | ∂*L*/∂*z*₂ × *x*₁ = 0.060 × 1 | +0.060 |
| ∂*L*/∂*w*₂₂ | ∂*L*/∂*z*₂ × *x*₂ = 0.060 × 2 | +0.120 |
| ∂*L*/∂*b*₂ | ∂*L*/∂*z*₂ × 1 | +0.060 |

*Calculated by the chain rule from the starting values; σ′(0) = 0.250.*

| Parameter | Before | Gradient | −0.5 × gradient | After |
|---|---|---|---|---|
| *w*₁₁ | 1.00 | −0.120 | +0.060 | 1.06 |
| *w*₁₂ | −0.50 | −0.240 | +0.120 | −0.38 |
| *b*₁ | 0.00 | −0.120 | +0.060 | 0.06 |
| *w*₂₁ | −1.00 | +0.060 | −0.030 | −1.03 |
| *w*₂₂ | 1.00 | +0.120 | −0.060 | 0.94 |
| *b*₂ | −1.00 | +0.060 | −0.030 | −1.03 |
| *v*₁ | 0.80 | −0.300 | +0.150 | 0.95 |
| *v*₂ | −0.40 | −0.300 | +0.150 | −0.25 |
| *c* | 0.20 | −0.600 | +0.300 | 0.50 |

*Calculated as θ − 0.5 × ∂L/∂θ.*

| Quantity | Working | Value |
|---|---|---|
| *z*₁ | 1.06 × 1 + (−0.38) × 2 + 0.06 | 0.36 |
| *a*₁ | σ(0.36) | 0.589040 |
| *z*₂ | −1.03 × 1 + 0.94 × 2 − 1.03 | −0.18 |
| *a*₂ | σ(−0.18) | 0.455121 |
| *y* | 0.95 × 0.589040 + (−0.25) × 0.455121 + 0.50 | 0.945808 |
| **L** | **½(0.945808 − 1)²** | **0.001468** |

*Calculated from the updated parameters. Sigmoid values are rounded to six decimal places, so the last digit of y and L can vary with rounding.*

The loss falls from 0.180 to 0.001468. That is 0.180 ÷ 0.001468 = 122.6, about 123 times smaller (calculated). The after panel of Figure 2.1 rounds the prediction to 0.946 and the loss to 0.00147. Those are the same result, not a separate measurement.

**A second check.** Strip the network to one weight. The prediction is *w* × *x*; with *x* = 1, target *t* = 1 and squared error, *L*(*w*) = ½(*w* − 1)² and the gradient is *w* − 1, so the update is *w* ← *w* − η(*w* − 1). Starting from *w* = 0, work out *w* after one and two steps and the loss after each for η = 0.5, 1.5 and 2.5.

| η | Step 1: w | Loss after 1 | Step 2: w | Loss after 2 | Outcome |
|---|---|---|---|---|---|
| 0.5 | 0.50 | 0.125 | 0.75 | 0.03125 | Approaches 1 from below |
| 1.5 | 1.50 | 0.125 | 0.75 | 0.03125 | Overshoots, then turns back |
| 2.5 | 2.50 | 1.125 | −1.25 | 2.53125 | Overshoots and grows |

*Calculated from w ← w − η(w − 1) and L = ½(w − 1)²; the start is w = 0 with L = 0.500.*

For η = 1.5 the first step passes the minimum at *w* = 1 and lands at 1.5, yet the loss still falls from 0.500 to 0.125; the next step crosses to 0.750. For η = 2.5 the loss rises at the first step and more than doubles at the second: 0.500, 1.125, 2.53125. At η = 2.0 the weight alternates between 0 and 2 and the loss stays 0.500. The error *w* − 1 is multiplied by 1 − η each step, so a negative factor flips its sign (an overshoot) and a factor larger than 1 in size magnifies it. Figure 2.2 plots these cases.

## What this chapter leaves out

- **The shapes of real networks.** The example has one hidden layer of two sigmoid units and one linear output. Real networks have wider layers, many more layers, matrix products, and other activations and normalisations. [Chapter 4](04-the-transformer.md) introduces the Transformer layer; chapters 12 to 16 add the rest of V4.1. The chain rule and the update rule do not change with shape.
- **Losses other than squared error.** The chapter predicts a single number and squares its miss. A language model produces a score for each token in its vocabulary and is trained with a cross-entropy loss on the correct next token (chapter 3). Everything here about gradients and held-out data applies to that loss; its formula does not.
- **Optimisers beyond gradient descent.** V4.1 does not train with the plain gradient descent step used here. Its optimisers keep running averages of gradients, adapt step sizes, normalise matrix updates and decay weights ([chapter 18](18-optimisers.md)). They still take gradients from backpropagation and a learning rate from a schedule ([chapter 21](21-the-pre-training-run.md)); what changes is how each gradient becomes a step.
- **Regularisation and the stopping rule.** Weight decay, dropout and early stopping are named but not derived here; [Understanding Deep Learning, chapter 9](https://udlbook.github.io/udlbook/) treats them. This chapter gives no rule for when a particular network will overfit, and no numerical split proportions: both depend on the data and the model.
- **Why deep networks generalise, and the data question.** The chapter shows what training does, not why very large networks generalise as well as they often do, nor how a benchmark score relates to the tasks a user cares about ([chapter 29](29-measuring-the-model.md)). It is general background, not a description of DeepSeek's training data or recipe; [chapter 21](21-the-pre-training-run.md) covers the schedule DeepSeek reports, and [chapter 17](17-data.md) the data.

## Next

A network can now turn numbers into a prediction, measure its error, learn from its slopes and submit to a held-out test. A language model faces one further translation: its inputs are text. [Chapter 3](03-predicting-the-next-token.md) turns a sentence into tokens and vectors, produces a score for every possible next token, and shows the loss used to train that prediction.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), micrograd; makemore Part 2: MLP | Backpropagation built by hand; training loop, learning-rate tuning, train/dev/test splits and over- and underfitting | `karpathy2022zero` |
| [Understanding Deep Learning](https://udlbook.github.io/udlbook/), chapters 3, 5, 7, 8, 9 | Hidden units and activations, loss functions, backpropagation and gradients, held-out performance, overfitting and regularisation | `prince2023udl` |
| [Mathematics for Machine Learning](https://mml-book.github.io), §5.2.2, §7.1, §7.1.1, §7.1.3, §8.2.3, §8.2.4 | Chain rule, gradient descent, step size, stochastic gradient descent, overfitting and validation | `deisenroth2020mml` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §4.2.2 | Warm-up, peak learning rate 2.6 × 10⁻⁴, the fixed 100.6-million-token batch and the 45-trillion-token run | `deepseek2026v41` |
