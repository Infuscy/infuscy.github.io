# 5. The machine

*Part I, Foundations. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Models like V4.1 are trained and run on **GPUs**, chips that were first built to draw pictures and turned out to be good at multiplying matrices. This chapter shows how a GPU works, and why it often waits for numbers instead of calculating with them. It also shows how to work out on paper how long a step takes and how much memory it needs. Many of V4.1's design choices only make sense with these numbers in mind.

**Can you skip this chapter?** Yes, if you can answer these three questions:

1. A GPU writes the next token of a single text. Why does it spend most of that time waiting? ([The time of a step, on paper](#the-time-of-a-step-on-paper))
2. Why can it do the same for 28 texts in hardly more time? ([Many texts at once](#many-texts-at-once))
3. What does a number lose when it's stored in 8 bits instead of 16? ([Smaller numbers](#smaller-numbers))

## The problem

DeepSeek-V1 67B, DeepSeek's first large model, has 67.0 billion weights ([chapter 4](04-the-transformer.md)). For each token, every weight is multiplied once and added once. That makes 134 billion operations. A B200, a GPU made for this kind of work, can do 2.25 million billion of them a second ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/#summary-of-gpu-specs)). So the arithmetic for one token takes 60 microseconds, or millionths of a second. The GPU could write over 16,000 tokens a second.

With a single text, it can't write more than 60. The weights aren't where the arithmetic happens. They lie in the GPU's memory, all 134 GB of them, and have to be fetched again for every token. At 8,000 GB a second, that takes 17 milliseconds, about 280 times as long as the arithmetic. For more than 99% of the time, the GPU waits.

This is normal. DeepSeek's paper on the hardware lessons of V3 says that when a model writes, memory access becomes "the primary bottleneck" ([§2.1.2](https://arxiv.org/html/2505.09343v2#S2.SS1.SSS2)). Whoever designs a model has to know where its numbers lie, how fast they can be moved, and how to move fewer of them.

## How it works

The examples use V1 67B and a B200, because all tokens of V1 use the same weights. V4.1 comes back in the reader's check.

### Many small processors

The main processor of a computer, its CPU, has a few strong cores. NVIDIA's own machine for eight B200s has two CPUs with 56 cores each ([NVIDIA](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)). Such cores are good at long chains of different steps, where each step depends on the one before.

A GPU is built the other way round. It has many small processors, which NVIDIA calls streaming multiprocessors, or **SMs**. They're at their best when they all do the same simple step, each with its own numbers. A B200 has 148 of them ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/)).

Inside each SM are units that can do only one thing, multiply two small matrices and add up the results. On an H100, an older GPU, they do 990 of its 1,056 trillion operations a second ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/)). That suits neural networks, whose layers are mostly large matrices ([chapter 2](02-networks-that-learn.md)). A large multiplication is cut into tiles, and every SM works on some of them ([chapter 19](19-kernels.md)).

So a GPU is fast when it can work on one large multiplication. It's slow when the steps are small, when they depend on each other, or when the numbers come from far away.

### Where the numbers live

Figure 5.1 shows four places for numbers. Going down, they get larger and slower.

![Figure 5.1. Four rows, from the smallest and fastest place to the largest and slowest, each with a bar for its size and one for its speed. On the chip itself, 126 MB hold the numbers in use right now, at a speed that isn't published. GPU memory holds 180 GB, the weights and the KV cache of texts in work, and is read at 8,000 GB a second. Ordinary memory holds 2 TB for eight GPUs, among it Engram's tables and windows for later, and is read at 64 GB a second. The SSDs of a storage machine hold 615 TB, the long-range entries of the last days, and are read at 40 GB a second or more.](figures/05-1-memory-ladder.svg)

*Figure 5.1. The memory ladder, for a machine with B200 GPUs.*

- **On the chip.** Arithmetic can only use numbers that are here. Each SM has half a megabyte of its own, and all of them share 126 MB ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/)). That's less than a thousandth of V1's weights, so they come and go in pieces.
- **In GPU memory.** This memory sits right next to the chip. NVIDIA's own machine has 1,440 GB of it for eight B200s, 180 GB each ([NVIDIA](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)). [How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/#summary-of-gpu-specs) lists 192. The speed at which it can be read is its **bandwidth**, 8,000 GB a second on a B200. Whatever a step needs should be here: the weights, and the KV cache of every text in work.
- **In ordinary memory.** This belongs to the machine around the GPUs, 2 TB for eight of them in NVIDIA's own ([NVIDIA](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)). A GPU reaches it over a link of 16 lanes. In the current generation, 160 lanes carry 640 GB a second ([Insights into V3, §6.2](https://arxiv.org/html/2505.09343v2#S6.SS2)), so 16 carry 64. That's 125 times as slow as GPU memory.
- **On SSDs.** These drives keep their contents without power. DeepSeek recommends storage machines with 20 SSDs of 30.73 TB each, which deliver at least 40 GB a second ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L101)).

The differences are large enough to decide what's possible. Reading V1's weights once takes 17 milliseconds from GPU memory, 2.1 seconds from ordinary memory and 3.4 seconds from such a storage machine (calculated).

### The time of a step, on paper

Two divisions give a first estimate for any step:

```text
time to calculate = operations / operations per second
time to read      = bytes / bytes per second
```

A GPU can do both at once, and read the next weights while it works with the last ones. So a step takes at least as long as the longer of the two, and at most as long as both together ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/roofline/)). For one token of V1 67B:

| | Amount | A B200's speed | Time |
|---|---|---|---|
| Calculate | 134 billion operations | 2.25 × 10¹⁵ a second | 0.06 ms |
| Read | 134 billion bytes | 8 × 10¹² a second | 17 ms |

Real steps take longer. A B200 usually reaches only 80 to 85% of its promised operations ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/roofline/)). An estimate like this one is a limit that no program can beat. That's what makes it useful: a plan that's too slow on paper will be too slow in practice.

Memory is even simpler, since it's the count of numbers times the bytes that each one takes. V1's weights take 67.0 billion × 2 bytes = 134 GB. They fit on a B200, with 46 GB to spare.

### Many texts at once

The weights are the same for every text. So the GPU can fetch some of them once and use them for the next token of many texts, before it fetches more. As in training, such a group is called a batch ([chapter 2](02-networks-that-learn.md)). Reading the weights takes as long as before, and only the arithmetic grows. In Figure 5.2, everything up to 281 tokens costs almost no extra time.

![Figure 5.2. A chart with both scales in steps of ten. The horizontal axis is the number of tokens in the step, from 1 to 10,000, and the vertical axis its time, from 10 microseconds to 1 second. Reading the weights takes 17 milliseconds, however many tokens there are, and is a flat line. Calculating takes 60 microseconds for each token, a rising line. They cross at 281 tokens. To the left, the GPU waits for its memory. There lies a dot for writing, with 28 texts and one token each. To the right, the GPU is busy calculating. There lies a dot for reading a prompt of 4,096 tokens, at 244 milliseconds. A thick line follows whichever takes longer.](figures/05-2-tokens-at-once.svg)

*Figure 5.2. The time of one step, for different numbers of tokens. Calculated from the weights alone, without the KV cache.*

This makes reading a prompt very different from writing an answer:

- **Reading.** All tokens of a prompt are there from the start, so they're a batch by themselves. For 4,096 tokens, the arithmetic takes 15 times as long as reading the weights. The GPU is busy, and its operations per second set the pace.
- **Writing.** Each text gives one token per step, because the next one depends on it. It takes many texts to keep the GPU busy, and its bandwidth sets the pace.

How many texts can there be? They share the weights, but each has a KV cache of its own. V1 keeps 389,120 bytes for each token ([chapter 4](04-the-transformer.md)), so a text of 4,096 tokens takes 1.6 GB. In the 46 GB that are left, there's room for 28 texts.

These caches have to be read in every step as well. For 28 texts, the GPU reads 179 GB, which takes 22 milliseconds, and calculates for 1.7. So it's busy for 7% of the time (calculated). That's still far better than with one text, since a step that takes 1.3 times as long gives 28 tokens instead of one.

This is the reason for Part II of this book. A smaller cache leaves room for more texts and takes less time to read. V4.1 keeps 890 bytes for each token.

V4.1 also makes one thing harder. In each layer, a token uses only 6 of the 384 experts, and the next token may use others. So the tokens of a batch share less of the reading. [Chapter 26](26-running-the-model.md) shows how DeepSeek gets enough tokens to every expert.

### Smaller numbers

The other way to move fewer bytes is to make each number smaller. Computers store numbers with fractions as **floating-point numbers**, in three parts. The first is the sign. The **exponent** picks a power of two, which says how large the number is. The **mantissa** says where it lies between that power of two and the next.

More bits for the exponent mean a wider range. More bits for the mantissa mean finer steps. Four formats matter in this book:

| Format | Bytes for each number | Values from 1 up to 2 | What 1.3 becomes | Operations a second on a B200 |
|---|---|---|---|---|
| **FP32** | 4 | 8,388,608 | 1.29999995 | not listed |
| **BF16** | 2 | 128 | 1.296875 | 2.25 × 10¹⁵ |
| **FP8** | 1 | 8 | 1.25 | 4.5 × 10¹⁵ |
| **FP4** | 0.5 | 2 | 1.5 | 9.0 × 10¹⁵ |

*The speeds are from [How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/#summary-of-gpu-specs), and the rest is calculated.*

Half the bits mean half the bytes to read, and on a B200 also twice as many operations a second. So both times of a step halve. The price is rounding, which Figure 5.3 shows for a whole curve.

![Figure 5.3. Three panels show the same smooth hill, rising from about 0 to 6 and falling again. In BF16, at 2 bytes for each number, it looks smooth. In FP8, at 1 byte, it has small steps, which are finer near 0 and coarser near the top. In FP4, at half a byte, only eight levels are left, 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and the hill becomes a staircase. Rows of boxes show how each format spends its bits. BF16 has 1 for the sign, 8 for the exponent and 7 for the mantissa. FP8 has 1, 4 and 3. FP4 has 1, 2 and 1.](figures/05-3-formats.svg)

*Figure 5.3. One curve in three formats. The grey line is the original. Calculated.*

FP4 can't hold anything above 6, and has nothing between 4 and 6. A model's weights vary far more than that. So neighbouring weights share a multiplier that brings them into range ([chapter 11](11-fewer-bits.md#one-multiplier-for-many-numbers)).

How rough a number may be depends on its use. Weights that are only read can be quite rough. In training, each step changes a weight by very little, and in a rough format the change is lost: in BF16, 1 + 0.003 is still 1. So training keeps a fine copy of every weight in FP32, and makes the rough ones from it ([chapter 11](11-fewer-bits.md#training-in-fp8)).

### When one GPU isn't enough

1214's files hold 510 GB ([chapter 16](16-the-whole-model.md#counting-the-bytes)), and a B200 has 180. Engram's tables, 203 GB of them, can stay in ordinary memory ([chapter 14](14-engram.md#fetching-rows-ahead-of-time)). The other 307 GB still need two GPUs, before a single text has a cache.

The eight GPUs of a machine are joined by **NVLink**, which carries 900 GB a second from each B200 to the others. Between machines there's often **InfiniBand**, with 50 GB a second for each card ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/)). GPU memory is 9 times as fast as the first, and 160 times as fast as the second. So a model has to be cut where little needs to cross. The next chapter shows five ways to do it.

To go further, [How to Scale Your Model](https://jax-ml.github.io/scaling-book) estimates whole training runs with divisions like these. [Inference Engineering](https://www.baseten.co/inference-engineering/) explains the same hardware for people who run models. DeepSeek's [Insights into DeepSeek-V3](https://arxiv.org/abs/2505.09343) shows how a machine can shape a model.

## Where V4.1 uses this

| Idea | In V4.1 | Chapter |
|---|---|---|
| Less to keep for each text | 890 bytes for each token, where V1 keeps 389,120 | [7](07-smaller-entries.md), [8](08-fewer-entries.md), [10](10-fewer-layers-that-store.md) |
| Smaller numbers | Experts and long-range cache entries in FP4, windows and most other weights in FP8 | [11](11-fewer-bits.md) |
| Weights that wait in ordinary memory | Engram's tables, of which a token needs 48 rows | [14](14-engram.md) |
| Staying on the chip | Several steps merged into one program for the GPU, so that fewer numbers go back to its memory | [19](19-kernels.md) |
| Many tokens for each expert | Groups of GPUs that share out the experts | [26](26-running-the-model.md) |
| Storage on SSDs | The entries of a session, for at least 72 hours | [27](27-keeping-the-cache-for-days.md) |
| Several tokens of one text in a step | A small network drafts up to 5 tokens, and the large one checks them together | [28](28-dspark-drafting-ahead.md) |

## The reader's check

How fast can V4.1 write a single text, if only its memory sets the limit?

You need:

- the weights V4.1 uses to write one token, 15.8 billion of them. In their formats, they take 12.7 GB (calculated from the [released files](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), without Engram's rows)
- two operations for each weight
- a B200 with 8,000 GB a second, and 4.5 × 10¹⁵ operations a second in FP8

1. How long does it take to read the weights?
2. How long does the arithmetic take?
3. How many tokens a second is that at most, with one token for each step?
4. How does it compare with V1 67B?

Try it before reading on.

1. 12.7 GB ÷ 8,000 GB a second = 1.6 milliseconds.
2. 2 × 15.8 billion ÷ (4.5 × 10¹⁵) = 7 microseconds. Reading takes over 200 times as long.
3. 1 ÷ 0.0016 = about 630 tokens a second.
4. V1 stays below 60. V4.1 has 763 billion weights, 11 times as many, and still needs only a tenth of the reading. Most of its weights rest at any moment, and those in use are small.

This is a limit, and not a forecast. It leaves out the caches, and the weights don't even fit on one GPU.

**A second check.** What if the weights lay in ordinary memory? Then 12.7 GB ÷ 64 GB a second = 0.2 seconds for each token, or 5 tokens a second. From the storage machine it would be 0.32 seconds, or 3 a second. That's why only things that are rarely needed go down the ladder.

## Next

[Chapter 6](06-training-on-many-machines.md) divides a model and its training among many such machines, in five ways.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book) | How a GPU is built, its sizes and speeds, and estimates on paper | `austin2025scaling` |
| [Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures](https://arxiv.org/abs/2505.09343), §2.1.2, §6.2 | Why writing waits for memory, the speed of the link to ordinary memory, and the quotation | `zhao2025insights` |
| [Introduction to NVIDIA DGX B200 Systems](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) | The parts of a machine with eight B200s, and their memory | `nvidia2026dgxb200` |
| [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | A storage machine for the cache | `deepseek2026deployqa` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The weights that one token uses | `deepseek2026v41flash1214` |
| [Inference Engineering](https://www.baseten.co/inference-engineering/) | The same hardware, for people who run models | `kiely2026inference` |
