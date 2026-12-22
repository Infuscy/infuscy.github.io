# 2. Networks that learn

*Part I, Foundations. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

DeepSeek-V4.1-Flash-1214 is a program and 763 billion numbers. People wrote the program. The numbers were found by training, and nobody could say what most of them do. This chapter shows how training finds them. It uses a network with six numbers, small enough to follow with a pencil.

**Can you skip this chapter?** Yes, if you can answer these three questions:

1. Raising one number in a network by 0.01 makes its error 0.08 larger. Which way should training move that number, and how far? ([One step downhill](#one-step-downhill))
2. How can a single sweep through a network show what each of its billions of numbers does to the error? ([All slopes in one sweep](#all-slopes-in-one-sweep))
3. The error on the training examples keeps falling, but on new examples it rises. What's going on? ([Learning or memorising](#learning-or-memorising))

## The problem

Some rules can be written down. A program can add tax to a price, because somebody knows the rule. Nobody knows the rule for which word comes next in a sentence. Even people who finish the sentence without thinking can't say how they do it.

What does exist is examples. In any text, the word that comes next is already there. So the idea is to write a program with many adjustable numbers, and to let the examples adjust them. Three questions have to be answered first:

- **What should the program look like?** Some setting of its numbers has to do the job well.
- **Which way should each number move?** One wrong answer has to tell billions of numbers what to change.
- **Did it learn the rule?** It could also have learned the examples by heart.

## How it works

The first two parts build a small network and look at what more of the same can do. The next four take it through one round of training, shown in Figure 2.1. The last two add what a real run needs: many examples, and a test on new ones.

![Figure 2.1. The same small network three times: two inputs on the left, two units in the middle and one answer on the right, joined by six arrows. Panel 1, forwards: with the inputs 1 and 2 and the weights 1, 0.5, minus 1, 1, 1 and 2, the units give 2 and 1 and the answer is 4. The right answer is 3, so the loss is 1. Panel 2, backwards: the arrows point from right to left and carry slopes. The answer has the slope 2, the units have 2 and 4, and the six weights have 2, 4, 4, 8, 4 and 2. Panel 3, one step: each weight has moved by 0.01 times its slope, to 0.98, 0.46, minus 1.04, 0.92, 0.96 and 1.98. The units now give 1.9 and 0.8, the answer is 3.41 and the loss is 0.17.](figures/02-1-one-training-step.svg)

*Figure 2.1. One training step on a network with six weights: forwards, backwards, and the change.*

### Numbers in, numbers out

A **neural network** turns numbers into other numbers by simple arithmetic. The one in Figure 2.1 takes two numbers and gives one. Between them stand two **units**. A unit has a number of its own for each input, the **weight** of that input. It multiplies each input by its weight and adds up the results. Then comes a bend: if the sum is below zero, the unit gives 0 instead. This bend is called **ReLU**.

For the inputs 1 and 2, the network works out:

```text
unit 1 = 1 × 1 + 0.5 × 2  = 2
unit 2 = −1 × 1 + 1 × 2   = 1
answer = 1 × 2 + 2 × 1    = 4
```

This run from the inputs to the answer is the **forward pass**.

Large networks do the same with longer lists. A list of numbers is called a **vector**. Multiplying two vectors number by number and adding up the results gives their **dot product**, so a unit is a dot product and a bend. Units that read the same vector form a **layer**. The weights of a layer fit in a table with one row for each unit and one column for each input, called a **matrix**. All but a few of V4.1's numbers stand in such tables (calculated). The numbers that training sets are also called **parameters**.

The size of a matrix says how many weights it holds, and also how much work it makes. V4.1 has a kind of layer that reads 5,120 numbers and gives 2,304 ([chapter 12](12-experts.md)). That's 2,304 × 5,120 = 11.8 million weights. Each one is used in one multiplication and one addition. So the layer takes 23.6 million operations for every vector it reads.

### What the bend is for

The bend looks like a detail, but without it more layers would be pointless. Leave it out of Figure 2.1, and the two layers together come to −1 × the first input + 2.5 × the second. One layer can do that alone. However many layers are stacked, sums of sums stay sums.

With the bend, a network can follow curves. Take a network with a single input. Each of its units gives a flat line up to some point, and a slanted one after it. The answer adds up many such lines, each bent in another place, and that makes a shape with many corners. With enough units, it can come as close to any curve as needed. *Understanding Deep Learning* shows this in pictures, in its chapter 3 ([book](https://udlbook.github.io/udlbook/)).

To put the corners where they're needed, a unit also needs a fixed number that it adds to its sum, the **bias**. The networks of this kind in V4.1's language layers do without one. They also use a smoother bend, which [chapter 4](04-the-transformer.md) introduces.

### How wrong was it?

Suppose the right answer was 3. Training needs to know how bad a 4 is, as a single number. This number is the **loss**. A common choice is the square of the difference:

```text
loss = (answer − right answer)² = (4 − 3)² = 1
```

Squaring counts errors in both directions, and large ones much more than small ones. A language model has another loss, its surprise at the word that really came next ([chapter 3](03-predicting-the-next-token.md)). The rest of this chapter holds for both. It needs only a number that's smaller when the answer is better.

### What each weight does to the loss

Which weights should change? One way to find out is to try. Raise the first weight of unit 1 from 1 to 1.01, and run the network again. The loss goes from 1 to 1.02. So raising this weight makes things worse, by about 2 for every 1 that's added. This rate is the **slope** of the loss for this weight. The slopes of all weights together are the **gradient**.

A slope says two things. Its sign says which way is down: this weight should fall. Its size says how much the weight matters. One with a slope of 8 matters four times as much as this one.

Trying works, but it takes one more run for each weight. For V4.1, that would be 763 billion runs to prepare a single change.

### All slopes in one sweep

**Backpropagation** finds all slopes in one sweep, from the loss back to the inputs. At each number on the way it asks: if this went up a little, how much would the loss go up?

1. **The answer.** It's 1 too high. The slope of a square is twice the difference, so the answer's slope is 2 × 1 = 2.
2. **The last layer.** Its first weight multiplies unit 1's value, which is 2. So raising this weight by a little raises the answer by twice as much. Its slope is 2 × 2 = 4.
3. **The units.** Unit 1's value is multiplied by 1 on its way to the answer, and unit 2's by 2. So their slopes are 2 × 1 = 2 and 2 × 2 = 4.
4. **The first layer.** The rule of step 2 applies again, now with the slopes of the units.

For every weight the rule is the same:

```text
slope of a weight = slope of what it feeds × the number it multiplies
```

| Weight | Slope of what it feeds | The number it multiplies | Its own slope |
|---|---|---|---|
| Input 1 to unit 1 | 2 | 1 | 2 |
| Input 2 to unit 1 | 2 | 2 | 4 |
| Input 1 to unit 2 | 4 | 1 | 4 |
| Input 2 to unit 2 | 4 | 2 | 8 |
| Unit 1 to the answer | 2 | 2 | 4 |
| Unit 2 to the answer | 2 | 1 | 2 |

*Calculated. The first row agrees with the slope found by trying.*

The bend lets a slope through unchanged where the unit's sum was above zero. Where the sum was below zero, nothing gets through. The weights of such a unit get a slope of 0, since a small change to them changes nothing.

This way back is called the **backward pass**. Three things about it matter for the rest of the book:

- **Its work.** Going forwards, there's one multiplication for each weight. Going back there are two, one for the weight's own slope and one to pass the slope on to the layer before. So training on an example costs about three times as much as running the network on it, however many weights there are.
- **Its memory.** The slopes of a layer depend on the numbers it read. So these numbers have to be kept until the sweep comes back. [Chapter 6](06-training-on-many-machines.md) shows how much that takes, and how to save some of it.
- **Its length.** In a deep network, a slope is passed on many times, and every layer multiplies it. If each made it 1.5 times as large, 40 layers would make it 11 million times as large. If each halved it, almost nothing would be left (calculated). [Chapter 4](04-the-transformer.md) and [chapter 13](13-the-residual-stream.md) show how a Transformer keeps the slopes of its first layers alive.

### One step downhill

Think of the loss as the height of a landscape, with one direction for each weight. Training can't see the landscape. It feels only the slope under its feet, so it takes a small step downhill and feels again. This is **gradient descent**. The **learning rate** sets the length of the step:

```text
new weight = old weight − learning rate × slope
```

With a rate of 0.01, the weight with the slope 8 falls from 1 to 0.92, and the others move less. The third panel of Figure 2.1 shows the result. The network now gives 3.41 instead of 4, and its loss falls from 1 to 0.17. After five steps the answer is 3.02.

How long should a step be? A slope is only true close by. Figure 2.2 shows the loss after one step, for every learning rate up to 0.04. The dashed line is what the slopes promise. For very short steps the promise holds, but then the landscape bends. The loss is lowest at a rate of 0.017. From 0.035 on, the step leads so far across the valley that the loss is higher than before.

![Figure 2.2. A line chart for the network of Figure 2.1. The horizontal axis is the learning rate from 0 to 0.04, the vertical axis the loss after one step. At a rate of 0 the loss is still 1. A grey dashed straight line shows what the slopes promise: it falls to 0 already at about 0.008. The blue curve shows the real loss. It starts out along the dashed line, then bends away above it. At 0.01, the step of Figure 2.1, it is at 0.17. It reaches almost 0 at 0.017 and then climbs. At 0.035 the loss is back at 1, and beyond that it lies in a shaded area marked as worse than before the step.](figures/02-2-how-long-a-step.svg)

*Figure 2.2. The loss after one step, for different learning rates. Calculated for the network of Figure 2.1.*

In a large network the best rate isn't known in advance, and it changes during the run. V4.1 raises its rate slowly over the first 2,000 steps, and lowers it to a tenth towards the end ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). The rules that large models really use also remember the slopes of earlier steps. [Chapter 18](18-optimisers.md) explains them.

### Many examples

So far the network has seen a single example. A change that's right for one can be wrong for the next, so each step averages the slopes of several examples, a **batch**. Taking a new random batch for each step, and not all examples every time, is called **stochastic gradient descent**. One pass through all examples is an **epoch**.

A batch gives only an estimate of the slopes for all examples, because chance decides which ones are in it. Four times as many examples halve this noise, at four times the work. So small batches waste steps on noise, and very large ones waste work. V4.1 reads 100.6 million tokens for each step ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). It takes about 447,000 steps ([chapter 21](21-the-pre-training-run.md#the-readers-check)).

What are the weights before the first step? They're small random numbers. They mustn't be equal. Two units that start with the same weights get the same slopes at every step, so they'd stay copies of each other forever.

### Learning or memorising

A low loss on the examples isn't the goal. The goal is good answers to inputs that the network has never seen. A large network can reach the first without the second, by learning the examples by heart.

Figure 2.3 shows it happening. A network with 100 units and 301 weights learns a curve from 20 points, each moved up or down a little by chance. After 51 steps it has found the shape. After 30,000 it runs through every point, and goes far off between them. Its loss on the 20 points falls almost to 0. On 400 new points, the loss falls to 0.14 and then climbs back to 0.85. This is called **overfitting**.

![Figure 2.3. Two panels from a simulation. On the left, 20 black dots lie roughly along a wave, and two curves run through the chart. The blue one, after 51 steps, is smooth and follows the wave. The orange one, after 30,000 steps, hits every dot but swings far away between them. On the right, the loss is drawn against the number of steps, on a scale of powers of ten. The solid line, for the network's own 20 points, falls almost to 0. The dotted line, for 400 new points, falls together with it to 0.14 at step 51, then climbs back to 0.85 by the end.](figures/02-3-learning-then-memorising.svg)

*Figure 2.3. A network that first learns the shape, and then the points. Simulated.*

So some examples are kept out of training, to watch the loss on them. But choosing settings by these examples is also a way of learning from them. That's why careful projects keep two sets apart. The **validation set** is for choosing, and can be used often. The **test set** is for the final verdict, and should be used once.

The surest cure for overfitting is more examples, and language models have plenty. For them the danger looks different. The questions of a public test may stand somewhere among their trillions of training tokens. Then the model may know the answers by heart, and its score says little. [Chapter 29](29-measuring-the-model.md) comes back to this.

To go further, [Karpathy's lectures](https://karpathy.ai/zero-to-hero.html) build networks like this one in code. The first is, in its own words, "the most step-by-step spelled-out explanation of backpropagation and training of neural networks". *Understanding Deep Learning* covers the same ground with many figures, in its chapters 2 to 9. For the maths of slopes with many inputs, see chapter 5 of [Mathematics for Machine Learning](https://mml-book.github.io).

## Where V4.1 uses this

V4.1 is trained with the same round as the network in this chapter: forward pass, loss, backward pass, change. What's different is the size.

| Idea | In V4.1 | Chapter |
|---|---|---|
| Weights | 763 billion, of which 552 billion in the main network | [16](16-the-whole-model.md) |
| Loss | Its surprise at every next token | [3](03-predicting-the-next-token.md) |
| Backward pass | Spread over many GPUs, with part of the numbers worked out again instead of kept | [20](20-splitting-the-model-across-gpus.md) |
| Gradient descent | Two better rules, Muon and AdamW | [18](18-optimisers.md) |
| Learning rate | Up to 2.6 × 10⁻⁴ in 2,000 steps, later down to a tenth of that | [21](21-the-pre-training-run.md) |
| Batch | 100.6 million tokens, in about 447,000 steps | [21](21-the-pre-training-run.md) |
| New examples | Public tests, and what can go wrong with them | [29](29-measuring-the-model.md) |

## The reader's check

This check takes the network through a step on another example.

You need:

- the network of Figure 2.1 before its step: weights 1 and 0.5 for unit 1, −1 and 1 for unit 2, and 1 and 2 for the answer
- a new example, with the inputs 2 and 1, and the right answer 2
- a learning rate of 0.04

1. Work out the answer and the loss.
2. Work out the six slopes.
3. Take the step. What does the network answer now?

Try it before reading on.

1. Unit 1 gives 1 × 2 + 0.5 × 1 = 2.5. Unit 2's sum is −1 × 2 + 1 × 1 = −1, which the bend turns into 0. The answer is 1 × 2.5 + 2 × 0 = 2.5. That's 0.5 too high, so the loss is 0.5² = 0.25.
2. The answer's slope is 2 × 0.5 = 1. The last two weights have the slopes 1 × 2.5 = 2.5 and 1 × 0 = 0. Unit 1's slope is 1 × 1 = 1, so its weights have 1 × 2 = 2 and 1 × 1 = 1. Unit 2 gave 0, so nothing gets through to its weights. Their slopes are 0.
3. Unit 1's weights become 1 − 0.04 × 2 = 0.92 and 0.5 − 0.04 × 1 = 0.46. Its weight in the answer becomes 1 − 0.04 × 2.5 = 0.9. The other three stay as they are. Unit 1 now gives 0.92 × 2 + 0.46 × 1 = 2.3, and the answer is 0.9 × 2.3 = 2.07. The loss is down from 0.25 to 0.005.

**A second check.** What happens with a learning rate of 0.1? The three weights become 0.8, 0.4 and 0.75. Unit 1 gives 0.8 × 2 + 0.4 × 1 = 2, and the answer is 0.75 × 2 = 1.5. That's as far below 2 as the old answer was above it, so the loss is 0.25 again. The direction was right, but the step was too long.

## Next

[Chapter 3](03-predicting-the-next-token.md) applies all this to text. It shows how words become numbers, what the loss of a language model measures, and how a network that can only guess the next piece of text writes whole answers.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) | Backpropagation and training, built step by step in code | `karpathy2022zero` |
| [Understanding Deep Learning](https://udlbook.github.io/udlbook/) | What units with a bend can do, and more on every part of this chapter | `prince2023udl` |
| [Mathematics for Machine Learning](https://mml-book.github.io) | The maths of slopes with many inputs | `deisenroth2020mml` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §4.2.2 | V4.1's learning rate and batch | `deepseek2026v41` |
