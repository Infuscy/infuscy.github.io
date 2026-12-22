# 6. Training on many machines

*Part I, Foundations. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

A single large GPU can run DeepSeek-V1 67B ([chapter 5](05-the-machine.md)). Training it is another matter. It keeps eight times as much in memory, and one GPU would need more than ten years. So the work is divided among hundreds or thousands of GPUs. This chapter shows five ways to divide it, and how to save memory by doing some of the work twice. It ends with a choice that comes before all of this: a larger model, or more text to read?

**Can you skip this chapter?** Yes, if you can answer these three questions:

1. What does training keep in memory that running a model doesn't need? ([What training keeps](#what-training-keeps))
2. Each GPU holds some of the layers. Why does the batch have to be cut into pieces as well? ([Splitting the layers](#splitting-the-layers))
3. You get ten times the compute. How much larger should the model be, and how much more should it read? ([Size or data](#size-or-data))

## The problem

V1 67B read 2 trillion tokens in training ([DeepSeek LLM, Table 2](https://arxiv.org/html/2401.02954v1#S2.T2)). Each token takes two operations for every weight on the way forwards, and four on the way back ([chapter 2](02-networks-that-learn.md)). With 67.0 billion weights, that makes 8 × 10²³ operations. A B200 at its full promised speed would need 11 years for them (calculated).

Memory is the second problem. The weights fit on a B200, but training also needs a gradient for each of them, and more numbers that the next section counts. In all they take 1,072 GB. Five B200s together hold 900.

So a training run uses many GPUs, and two questions decide how well that works. Which numbers does each GPU hold, and which have to travel between them? Every link between GPUs is slower than a GPU's own memory, by 9 times inside a machine and by 160 times between machines ([chapter 5](05-the-machine.md#when-one-gpu-isnt-enough)). A GPU that waits for numbers from elsewhere does nothing.

The Ultra-Scale Playbook, Hugging Face's guide to this subject, opens with what everyone is after: "Thousands of GPUs humming in perfect harmony" ([playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

## How it works

V1 67B serves as the example again. All its tokens use the same weights, and DeepSeek has said how it was trained.

### What training keeps

For each weight, training usually keeps 16 bytes ([Rajbhandari et al., §3.1](https://arxiv.org/html/1910.02054v3#S3.SS1)):

| Kept for each weight | Bytes | For V1 67B |
|---|---|---|
| The weight, in BF16 | 2 | 134 GB |
| Its gradient, in BF16 | 2 | 134 GB |
| A fine copy of the weight, in FP32 | 4 | 268 GB |
| Two running averages, in FP32 | 8 | 536 GB |
| **In all** | **16** | **1,072 GB** |

*The gigabytes are calculated. V1 itself added up its gradients in FP32 ([DeepSeek LLM, §2.4](https://arxiv.org/html/2401.02954v1#S2.SS4)), which takes another 134 GB.*

The fine copy is there because small changes get lost in BF16 ([chapter 5](05-the-machine.md#smaller-numbers)). The averages belong to the **optimiser**, the rule that turns gradients into new weights. Plain gradient descent follows each new gradient. The usual optimiser smooths the gradients first, and for that it keeps two averages for every weight, of the gradient and of its square ([chapter 18](18-optimisers.md)).

None of this depends on the text. The rest does. The backward pass needs the numbers that each step of the forward pass has read ([chapter 2](02-networks-that-learn.md)). These numbers are called **activations**. For each token, a layer of V1 leaves about 139,000 of them behind. Six pieces are as long as the token's vector, four are as long as the wide one inside the feed-forward network, and the rest are its key and value (calculated).

A text of 4,096 tokens leaves 1.1 GB in each layer that way, and 108 GB in all 95. So even one short text needs 80% as much memory as all the weights.

### Five ways to split

Two things can be divided, the batch and the model. Figure 6.1 shows the five ways that are in common use. In each, dark blue marks what the first of four GPUs holds.

![Figure 6.1. Five panels show the same training job, a batch of 4 texts with 8 tokens each and a model of 4 layers with attention and 4 experts. Dark blue marks what the first of four GPUs works on or holds. Data: one of the texts, and the whole model. What travels are the gradients of all weights, once a step. Pipeline: all texts, and one of the layers. One vector for each token travels at every cut. Tensor: all texts, and a quarter of every matrix. Two sums across the GPUs are needed in every layer. Expert: one of the texts, attention in every layer, and one of the 4 experts in each. Tokens travel to their experts and back. Context: a quarter of every text, and the whole model. Keys and values of earlier tokens travel.](figures/06-1-five-ways.svg)

*Figure 6.1. One model, split five ways.*

Large runs combine several of these. The framework that trained V1 had the first three ([DeepSeek LLM, §2.4](https://arxiv.org/html/2401.02954v1#S2.SS4)). The next sections take them one by one.

### Splitting the batch

**Data parallelism** is the simplest way. Each GPU, or each group of GPUs, holds a whole copy of the model, called a **replica**, and trains on its own share of the batch. Before the weights change, the replicas add up their gradients. So all of them take the same step and stay equal. The gradients are large, 134 GB for V1, but they travel only once a step, and one step of V1 covered 18.9 million tokens (calculated).

This saves time, but no memory, since every replica keeps all 1,072 GB. **ZeRO** removes the waste. The averages and the fine copies are only needed when the weights change. So each replica keeps them for its own share of the weights, updates that share, and sends the result to the others ([ZeRO, §5.1](https://arxiv.org/html/1910.02054v3#S5.SS1)). Gradients and weights can be shared out as well:

| Shared out among 64 replicas | Bytes for each weight | On each GPU, for V1 67B |
|---|---|---|
| Nothing | 16 | 1,072 GB |
| Averages and fine copies | 4.19 | 281 GB |
| Gradients too | 2.22 | 149 GB |
| Weights too | 0.25 | 17 GB |

*Calculated with the formulas of [ZeRO, §5](https://arxiv.org/html/1910.02054v3#S5).*

The last row has a price. Each layer's weights have to be fetched just before they're used, which makes the traffic 1.5 times as large ([§5.3](https://arxiv.org/html/1910.02054v3#S5.SS3)).

### Splitting the layers

**Pipeline parallelism** gives each GPU some consecutive layers. A text passes from GPU to GPU on the way forwards, and returns on the way back. Little has to travel: at every cut, one vector for each token, and later its slopes.

The trouble is waiting. While the batch is with one GPU, the others have nothing to do. So it's cut into **micro-batches**. As soon as the first has moved on, the second follows. Figure 6.2 shows how much this helps.

![Figure 6.2. Two timelines with a row for each of four GPUs. Above, the batch goes through in one piece. GPU 1 works forwards, then GPU 2, 3 and 4, and the backward pass returns from GPU 4 to GPU 1, taking twice as long on each. Every GPU works a quarter of the time and waits for the rest. Below, the same batch is cut into 8 pieces that follow each other. The GPUs overlap, and wait only while the first pieces fill the pipeline, between the two directions and while the last pieces leave. Every GPU works 73% of the time, and the batch is done in about a third of the time.](figures/06-2-bubble.svg)

*Figure 6.2. The same batch in one piece and in eight. Calculated, with a backward pass that takes twice as long as the forward pass.*

What's left of the waiting is called the **bubble**. With p GPUs and m micro-batches, it's (p − 1) / m of the working time ([Megatron-LM, §2.2.1](https://arxiv.org/html/2104.04473v5#S2.SS2.SSS1)). For four GPUs and eight micro-batches that's 3/8, and the GPUs work 73% of the time. More micro-batches make the bubble smaller. But each one leaves activations in memory until it comes back.

### Splitting the matrices

**Tensor parallelism** cuts every matrix. Take a feed-forward network and two GPUs. Of the first matrix, each GPU gets the weights for half of the outputs. Of the second, it gets the weights that read just this half. So neither GPU needs anything from the other until the very end, when both have a half-finished result for every output. They add up the two ([Megatron-LM, §3](https://arxiv.org/html/1909.08053v4#S3)). Attention works the same way, with half of the heads on each GPU.

That makes two sums in every layer on the way forwards, and two on the way back. In the 95 layers of V1, each token's vector is summed across the GPUs 380 times, and each time the next step has to wait for it. That's why tensor parallelism is best kept inside one machine, where the links are fastest ([playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

### Splitting the experts, or the text

The last two ways are for models such as V4.1.

**Expert parallelism** gives each GPU some experts of every layer. An expert is a small network of its own ([chapter 12](12-experts.md)), so no matrix has to be cut. But each token has to be sent to the GPUs that hold its experts, 6 of them in V4.1, and the results have to come back. This happens in every layer. [Chapter 19](19-kernels.md) shows how that traffic can hide behind arithmetic.

**Context parallelism** cuts each text into stretches, one for each GPU. It's for texts so long that the activations of one alone are too much for a GPU. Most parts of a layer work on each token by itself, so they don't notice the cut. Attention does. A token looks back at keys and values, and some of them were made on other GPUs ([chapter 20](20-splitting-the-model-across-gpus.md#splitting-long-sequences)).

The five ways side by side:

| Way | What each GPU holds | What travels | How often |
|---|---|---|---|
| Data | The whole model, for some of the texts | Gradients of all weights | Once a step |
| Pipeline | Some layers | One vector for each token | At every cut |
| Tensor | A slice of every matrix | Sums of half-finished vectors | Twice in every layer |
| Expert | Some experts of every layer | Vectors to the experts and back | In every layer |
| Context | The whole model, for a stretch of each text | Keys and values of earlier tokens | In layers that make or read them |

### Doing some work twice

Activations take the most room, and they can be made again. **Recomputation** keeps only the vector that goes into each layer, and forgets everything else. When the backward pass gets to a layer, the layer's forward pass runs a second time and brings the other numbers back. For V1 and a text of 4,096 tokens, 6.4 GB are left of the 108, and 1.1 GB for the layer in progress.

The price is time. A training step has one forward pass, and a backward pass that takes twice as long. Now the forward pass is done twice, so the work grows by a third. In practice it's up to 30 to 40% ([playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). A better compromise is to keep the numbers that are hard to make, and recompute those that are large and easy to make. [Chapter 20](20-splitting-the-model-across-gpus.md#four-copies-at-every-cut) describes the tool that V4 uses for this.

### Size or data

All of this decides how fast a model can be trained. How large it should be is another question. The budget is usually fixed, so many GPUs for so many weeks, and it can go into a larger model or into more text:

```text
operations = 6 × weights at work on a token × tokens
```

In 2020, researchers at OpenAI trained many small models, and saw the loss fall along smooth curves as size, data and compute grew ([Kaplan et al., §1.1](https://arxiv.org/html/2001.08361v1#S1.SS1)). Such curves are called **scaling laws**. Theirs said that most of a larger budget should go into the model. With ten times the compute, it should be 5.5 times as large and read only 1.8 times as much ([Hoffmann et al., §1](https://arxiv.org/html/2203.15556v1#S1)). GPT-3 was built in this spirit, with 175 billion weights and 300 billion tokens.

Two years later, DeepMind repeated the study with over 400 runs and found something else: size and data should grow together ([§5](https://arxiv.org/html/2203.15556v1#S5)). With ten times the compute, both should be about three times as large. DeepMind tested this with one large model. **Chinchilla** had the same budget as its predecessor Gopher, but only a quarter of the weights, 70 billion, and 1.4 trillion tokens instead of 300 billion. It was better in nearly every test. It had read 20 tokens for each weight, and that number became a rule.

DeepSeek did its own study for V1. It measured size by the operations for each token and not by the weights, and it also found that size and data should grow almost equally ([DeepSeek LLM, §3.2](https://arxiv.org/html/2401.02954v1#S3.SS2)). Figure 6.3 shows where models have landed since.

![Figure 6.3. A chart with both scales in steps of ten. The horizontal axis is the number of weights, from 10 billion to 1,000 billion, and the vertical axis the tokens read in training, from 0.1 to 100 trillion. A dashed line marks 20 tokens for each weight. GPT-3 with 175 billion weights and Gopher with 280 billion lie far below it, at 0.3 trillion tokens. An arrow marked same budget leads from Gopher to Chinchilla, on the line, with 70 billion weights and 1.4 trillion tokens. V1 67B lies just above it, at 2 trillion. V3, V4-Flash and V4.1 are pairs of dots joined by a line, for the weights at work on each token and for all weights: 37 and 671 billion at 14.8 trillion tokens, 13 and 284 billion at 32 trillion, 16 and 552 billion at 45 trillion. All of them lie above the dashed line, except V3 when all its weights are counted, which lies on it.](figures/06-3-size-and-data.svg)

*Figure 6.3. Weights and training tokens of seven models. GPT-3, Gopher and Chinchilla are from [Chinchilla, Table 1](https://arxiv.org/html/2203.15556v1#S1.T1), V1 from [DeepSeek LLM, Table 2](https://arxiv.org/html/2401.02954v1#S2.T2), and the others from their reports ([V3 report, §1](https://arxiv.org/html/2412.19437v2#S1), [V4 report, §1](https://arxiv.org/html/2606.19348v1#S1), [V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)).*

Newer models read far more than the rule asks for. There are two reasons:

- **The rule only counts training.** It gives the best model for a training budget. But every token that a finished model reads or writes also costs operations, for each weight at work. A smaller model that reads more costs more to train for the same quality, but less every time it's used.
- **Weights and work are no longer the same.** With experts, a model can hold many weights and use only a few for each token. The rule was found with models that use all of them.

To go further, the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) explains every way of splitting, with measurements from over 4,000 experiments.

## Where V4.1 uses this

| Idea | In V4.1 | Chapter |
|---|---|---|
| Splitting data, layers and experts | As in V3 and V4. How many GPUs held which part isn't public | [20](20-splitting-the-model-across-gpus.md) |
| Splitting the text | For texts of up to a million tokens | [20](20-splitting-the-model-across-gpus.md) |
| ZeRO | Whole matrices are shared out, because the optimiser Muon needs them in one piece | [18](18-optimisers.md), [20](20-splitting-the-model-across-gpus.md) |
| Recomputation | Chosen for single groups of numbers, and not for whole layers | [20](20-splitting-the-model-across-gpus.md) |
| Waiting for experts | Traffic hides behind arithmetic | [19](19-kernels.md) |
| Size and data | 552 billion weights, 16 billion of them at work on each token, and 45 trillion tokens | [21](21-the-pre-training-run.md) |

## The reader's check

What does Chinchilla's rule say about V4.1?

You need:

- the main network's 552 billion weights, of which 16 billion are at work on each token ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1))
- 45 trillion tokens read in training
- the rule: 20 tokens for each weight
- operations = 6 × weights at work × tokens

1. How many tokens does the rule ask for, if it counts all weights of the main network? And if it counts only those at work?
2. How many operations did V4.1's training take?
3. What would the rule have built with that budget, if all weights work on every token?

Try it before reading on.

1. 20 × 552 billion = 11 trillion, and 20 × 16 billion = 0.3 trillion. V4.1 read 4 times the first and 140 times the second.
2. 6 × 16 billion × 45 trillion = 4.3 × 10²⁴.
3. With 20 tokens for each weight, the operations are 6 × 20 × weights². So weights² = 4.3 × 10²⁴ ÷ 120. That's a model of 190 billion weights, which reads 3.8 trillion tokens.

Which of the two models would be better, the rule can't say. It doesn't cover models with experts. But the one with 190 billion weights would need 12 times as much work for every token, for as long as it's in use.

**A second check.** Can eight B200s hold V1 67B for training, with data parallelism and ZeRO alone? Together they have 1,440 GB, and the weights with everything kept for them take 1,072. But if only averages and fine copies are shared out, each GPU still holds all weights and gradients, 268 GB. With the gradients shared out too, it's 251 GB. It only fits when the weights are shared out as well: 1,072 ÷ 8 = 134 GB, which leaves 46 GB of each GPU for activations.

## Next

This was the last of the foundations. [Chapter 7](07-smaller-entries.md) starts Part II, and with it the story of how DeepSeek made the KV cache 437 times smaller.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | The five ways, the price of recomputation, and the quotation | `tazi2025ultrascale` |
| [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054), §3.1, §5, §5.1, §5.3 | What training keeps for each weight, and how to share it out | `rajbhandari2019zero` |
| [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473), §2.2.1 | Pipelines and the bubble | `narayanan2021megatron` |
| [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053), §3 | Splitting matrices | `shoeybi2019megatron` |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), §1.1 | The first scaling laws | `kaplan2020scaling` |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), §1, §5, Table 1 | Chinchilla, its rule, and the size and data of older models | `hoffmann2022chinchilla` |
| [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954), §2.4, §3.2, Table 2 | How V1 67B was trained, and DeepSeek's own scaling study | `deepseek2024llm` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §1 | V3's size and data | `deepseek2024v3` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1 | V4-Flash's size and data | `deepseek2026v4` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1 | V4.1's size and data | `deepseek2026v41` |
