# 12. Experts

*Part III, The rest of the network. First draft, 16 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Part II made the model's memory small. Part III turns to the rest of the network, starting with the part that holds most of its parameters. Each of the 40 layers of DeepSeek-V4.1-Flash-1214 has 385 small feed-forward networks, called experts. A token passes through only 7 of them: 6 chosen for it out of 384, and 1 that every token shares. That's how a backbone of 552 billion parameters uses only 16 billion for each token it writes. This chapter explains how the 6 are chosen, and what keeps the tokens spread evenly.

**New to this?** Read [chapter 4](04-the-transformer.md) first, for the feed-forward network that every expert is built from. This chapter repeats the part it needs.

**Already know mixture-of-experts layers and DeepSeekMoE?** Skip to [Spreading the load](#spreading-the-load), then go to [the blueprint page](#the-blueprint-page).

## The problem

Every layer of a Transformer has two parts. Attention moves information between tokens, and a feed-forward network works on each token on its own ([chapter 4](04-the-transformer.md)). In an ordinary, dense model, every token passes through every parameter. Each parameter costs a multiplication and an addition per token. So a model twice as large costs about twice as much for every token, in training and in service.

But more parameters can hold more of what the training data has to teach. How can a model have them without paying for all of them each time? By giving each token only part of the network. The experts of V4.1's 40 layers hold 545.0 billion parameters. A token that passed through all of them would need 545.0 billion multiply-adds. A token that V4.1 writes uses 9.9 billion of them, 1.8% (calculated).

Three things make this hard:

- **The choice.** Something has to pick the experts for every token, cheaply, and learn to pick well along with the rest of the network.
- **The balance.** If tokens crowd a few experts, the others go unused, and the hardware that holds the crowded ones holds up everything else.
- **Stability.** V4's report traced spikes in its training loss to the expert layers.

## How it works

The first two subsections explain how one network became many small experts. The next two show how the gate chooses among them, and how the load is kept even. The others cover images, the first layers, a limit on large values, and where the experts run.

### From one network to many

The feed-forward network that V4.1 uses is a **SwiGLU** network ([chapter 4](04-the-transformer.md)). It multiplies a token's vector of 5,120 numbers by two matrices, giving two vectors of another length, the **hidden size**. One passes through the SiLU function and then scales the other, number by number. A third matrix brings the result back to 5,120 numbers. With a hidden size h, the three matrices hold 3 × 5,120 × h parameters.

In 2017, Shazeer et al. replaced one such network with many, each called an expert. They added a small trainable network, the **gate**, that picks a few of them for each token ([§2](https://arxiv.org/html/1701.06538v1#S2)). Their gate gave each expert a score, kept the k highest, and turned those into weights with a softmax. The layer's output is the chosen experts' outputs, weighted and added ([§2.1](https://arxiv.org/html/1701.06538v1#S2.SS1)).

They called this a sparsely gated **mixture of experts**. They built layers with up to thousands of experts, and raised their models' capacity more than a thousandfold at a small cost in efficiency ([abstract](https://arxiv.org/abs/1701.06538)).

GShard, in 2020, spread the experts of a translation model of more than 600 billion parameters over 2,048 TPU chips ([abstract](https://arxiv.org/abs/2006.16668)). It sent each token to 2 experts. To keep the work even, it capped the number of tokens an expert takes from a batch, its **expert capacity**. A token whose experts were both full skipped the layer, carried on by the residual connection ([§2.2](https://arxiv.org/html/2006.16668v1#S2.SS2)).

Switch Transformers, in 2021, went down to a single expert per token, which simplified routing and cut communication ([§2.1](https://arxiv.org/html/2101.03961v3#S2.SS1)). Each of its experts takes at most the batch's tokens divided by the number of experts, times a capacity factor ([§2.2](https://arxiv.org/html/2101.03961v3#S2.SS2)). Its gate read its input in float32 while the rest of the model ran in bfloat16, because the lower precision made training unstable ([§2.4](https://arxiv.org/html/2101.03961v3#S2.SS4)). Switch reached up to 7 times the pre-training speed of a dense model with the same computational resources ([abstract](https://arxiv.org/abs/2101.03961)).

V4.1 keeps the design in all its layers. Figure 12.1 shows one of them: the gate scores 384 **routed experts** and keeps 6, and a **shared expert** runs for every token. Each expert is a SwiGLU network with a hidden size of 2,304 ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).

![Figure 12.1. One expert layer of V4.1, drawn from left to right. A token's vector of 5,120 numbers enters the gate, a matrix of 1,966,080 parameters, which scores each of the 384 routed experts and keeps the 6 highest. The routed experts are drawn as a grid of 384 small squares, 6 of them highlighted. Each expert holds 3 × 5,120 × 2,304 = 35,389,440 parameters. Below the grid, the shared expert, of the same size, runs for every token. The outputs of the 6 chosen experts, weighted so that their weights add up to 1.5, and the output of the shared expert, with a weight of 1, are added, and leave the layer as 5,120 numbers.](figures/12-1-one-layer.svg)

*Figure 12.1. One expert layer: the gate picks 6 of 384 routed experts, and the shared expert runs for every token.*

### Many small experts, and one for everyone

In early 2024, expert layers often had 8 or 16 experts, each built like the feed-forward network it replaced. DeepSeekMoE, published by DeepSeek that January, argued that this hurts in two ways ([§1](https://arxiv.org/html/2401.06066v1#S1)). With few experts, the tokens sent to any one of them cover many kinds of knowledge, which that expert has to hold all at once. And knowledge that many tokens need gets learned again by several experts.

It has a fix for each:

- **More and smaller experts.** Split each expert into m smaller ones and pick m times as many. The parameters and the work stay the same, but the ways to combine experts multiply. With 16 experts and 2 picked, there are 120 combinations. Split each into 4 and pick 8 of the 64, and there are 4,426,165,368 ([§3.1](https://arxiv.org/html/2401.06066v1#S3.SS1)).
- **Shared experts.** Set aside some experts that every token goes through. They hold common knowledge, so that the routed experts needn't ([§3.2](https://arxiv.org/html/2401.06066v1#S3.SS2)).

Both held up in its tests. One test turned off the shared expert and picked one more routed expert instead, at the same cost. The loss on the Pile, a large collection of text, rose from 1.808 to 2.414 ([§4.5](https://arxiv.org/html/2401.06066v1#S4.SS5)). At 16 billion parameters, DeepSeekMoE matched DeepSeek's dense model of 7 billion with about 40% of the computation ([§5.2.1](https://arxiv.org/html/2401.06066v1#S5.SS2.SSS1)).

How small should an expert be? A study from 2024 measured this as **granularity**: the hidden size of a dense feed-forward network, divided by the hidden size of one expert. A token goes to that many experts, so that the work stays the same ([§4](https://arxiv.org/html/2402.07871v1#S4)). Experts as large as the dense network were almost never the best choice.

In the study's scaling laws, the best expert model trained with 10²⁰ operations matches a dense model trained with 20 times as many. Beyond 10²⁵ operations, the saving passes 40 times ([§1](https://arxiv.org/html/2402.07871v1#S1)).

V4.1 takes the idea far. There are 4,281,625,192,384 ways to pick 6 experts out of 384, about 4.3 trillion (calculated). With the shared expert, a token uses 7 × 2,304 = 16,128 hidden values, about 3.15 times the model's width of 5,120 (calculated).

V4.1 has no dense layer to compare with, but V3 had three ([V3 report, §4.2](https://arxiv.org/html/2412.19437v2#S4.SS2)). In V3's layout, which V3.2 keeps, those layers have a hidden size of 18,432. That's 9 times the 2,048 of an expert ([V3.2-Exp config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/config.json)).

### The gate

V4.1's gate is a matrix with one row of 5,120 numbers for each of the 384 routed experts, 1,966,080 parameters in all. It's stored in BF16 and used in FP32 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L813)). It multiplies the token's vector by each row, which gives 384 results. Each result z then goes through Sqrt(Softplus): the square root of ln(1 + e to the power z) ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L819)). That's the expert's score.

The function decides what scores look like. GShard and Switch used a softmax over all the experts. V3 used a sigmoid, which squeezes every score into the range from 0 to 1 ([V3 report, §2.1.2](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS2)). A result of 10 already gives 0.99995.

Sqrt(Softplus) is also above 0, and close to 0 for large negative results. But it keeps growing, as the square root of the result: 10 gives 3.16, and 100 gives 10 (calculated). V4's report made this change without giving a reason ([§2.1](https://arxiv.org/html/2606.19348v1#S2.SS1)).

To choose, the gate adds to each score a number that belongs to the expert, its **bias**, and keeps the 6 experts with the highest sums ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L824)). The bias is the subject of the next section. It affects only the choice.

The 6 chosen experts are weighted by their scores without the bias. The 6 scores are divided by their sum, so that they add up to 1, and multiplied by 1.5 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L827-L828)). Each chosen expert's output is multiplied by its weight, and the 6 results are added to the shared expert's output, which has no weight ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L905)).

The gate is cheap. It takes 1,966,080 multiply-adds per token in each layer, against 247,726,080 in the 7 experts. That's 0.79% (calculated).

V3 picked 8 of 256 experts for each token. To limit the traffic between machines, they came from at most 4 of the machines that held them ([§2.1.2](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS2), [§4.2](https://arxiv.org/html/2412.19437v2#S4.SS2)). The code of V3.2-Exp, which keeps V3's experts, shows how. It splits the 256 experts into 8 groups and keeps the 4 groups whose two best experts score highest ([V3.2-Exp code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/inference/model.py#L700)). V3.2-Exp also multiplies the experts' weights by 2.5 ([V3.2-Exp config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/config.json)). V4 removed the limit ([V4 report, §2.1](https://arxiv.org/html/2606.19348v1#S2.SS1)), and 1214's gate has no groups.

### Spreading the load

Left alone, a gate tends to favour a few experts. Shazeer et al. saw theirs settle on large weights for the same few. Such an imbalance feeds itself: the favoured experts train faster, so they get chosen even more ([§4](https://arxiv.org/html/1701.06538v1#S4)). At the extreme, the gate keeps choosing a few experts, and the others never get enough training. That's called **routing collapse** ([DeepSeekMoE, §3.3](https://arxiv.org/html/2401.06066v1#S3.SS3)).

Even short of that, imbalance costs time when experts sit on different GPUs. The GPU with the busiest experts holds up the rest.

The usual remedy was an **auxiliary loss**: an extra term in the training objective that is smallest when the tokens spread evenly. Switch's is typical. For each expert, it multiplies the share of tokens the expert receives by the average score the gate gives it. It sums these over the experts, and multiplies the sum by the number of experts and a small weight, 10⁻² in its experiments ([§2.2](https://arxiv.org/html/2101.03961v3#S2.SS2)). DeepSeekMoE used two such terms, one for experts and one for devices ([§3.3](https://arxiv.org/html/2401.06066v1#S3.SS3)).

The weight is a compromise. If it's too small, the load stays uneven. If it's too large, the extra term's gradients pull against learning the language. Wang et al. showed the dilemma by training with weights from 10⁻² down to 0 ([§2.2](https://arxiv.org/html/2408.15664v1#S2.SS2)).

Their answer, published in August 2024 and used by DeepSeek since V3, leaves the training objective alone ([§3](https://arxiv.org/html/2408.15664v1#S3)). Each expert gets a bias, added to its score for choosing only. After each step, an expert that received more tokens than the average has its bias lowered by a fixed step. One that received fewer has it raised by the same step. So a crowded expert's chances fall until its load comes back down.

The loads are those of the batch just trained. So a token's choice never depends on the tokens after it, which the model can't see when it writes ([§3](https://arxiv.org/html/2408.15664v1#S3)).

The paper measures balance by MaxVio: the busiest expert's load minus the average load, divided by the average ([§4.1](https://arxiv.org/html/2408.15664v1#S4.SS1)). On models of 1 and 3 billion parameters, the biases kept MaxVio at 0.04, where an auxiliary loss left it at 0.72 and 0.52. Perplexity was slightly better too: 9.50 against 9.56, and 7.92 against 7.97 ([§4.2](https://arxiv.org/html/2408.15664v1#S4.SS2)). A step of 0.001 worked best. A step of 0.0001 balanced too slowly early in training, and 0.01 balanced worse later on ([§4.3](https://arxiv.org/html/2408.15664v1#S4.SS3)).

V3 adopted the method, with a step of 0.001 for its first 14.3 trillion tokens and 0 for the last 500 billion ([§4.2](https://arxiv.org/html/2412.19437v2#S4.SS2)). It kept a sequence-wise balance loss with an extremely small weight, to stop extreme imbalance within a single sequence ([§2.1.2](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS2)). In V3's comparisons at two sizes, the biases did better than an auxiliary loss on most benchmarks ([§4.5.2](https://arxiv.org/html/2412.19437v2#S4.SS5.SSS2)). The experts also specialised more clearly by domain ([§4.5.3](https://arxiv.org/html/2412.19437v2#S4.SS5.SSS3)).

V4 keeps both, with a step of 0.001 and a sequence-wise loss weighted 0.0001 ([§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). So does V4.1 ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

Figure 12.2 follows one token's choice with and without the bias. The bias pushes out experts 273 and 322, which the token scores highly, and brings in 66 and 201. The weights still come from the scores alone. So expert 31, held back by the most negative bias in the figure, stays in and still gets the largest weight.

![Figure 12.2. One token's scores for 16 of the 384 experts, drawn as bars in two panels, with illustrative numbers. Top, without the bias: the 6 highest scores, for experts 31, 139, 273, 90, 226 and 322, are chosen. Bottom, with the bias: each bar is the score plus the expert's bias, with the part added drawn on top of the bar and the part taken away drawn as an outline. Experts 273 and 322, with biases of −0.25 and −0.10, drop out, and experts 66 and 201, with biases of 0.12 and 0.18, come in. Expert 31 has the most negative bias, −0.30, but stays in. Below, the weights of the 6 chosen experts come from their scores alone, scaled to add up to 1.5: 0.31 for expert 31, 0.29 for 139, 0.26 for 90, 0.24 for 226, 0.21 for 66 and 0.19 for 201.](figures/12-2-one-token.svg)

*Figure 12.2. One token choosing its six experts, with and without the bias.*

Su Jianlin derives the rule from a balance objective after all ([Su](https://kexue.fm/archives/10757), in Chinese). Measure imbalance as the distance between the experts' loads and an even split. Let only the biases change it, and step each bias by the sign of its gradient. That gives the same rule. In Su's reading, the absence of an extra loss isn't what matters. What matters is that balancing and learning the language no longer adjust the same parameters.

Su also notes that adding the same number to every bias changes no choice, so the whole set can drift without harm. In 1214's released weights, the biases lie between 8.5 and 57.6. But the 384 biases that any one choice compares never span more than 2.94 (calculated).

### Text and images

V4.1 reads images as well as text ([chapter 15](15-images.md)). Its report notes that image tokens and text tokens have different vectors and may prefer different experts: "Balancing their aggregate load may therefore obscure modality-specific imbalance" ([§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1)). A total that looks even can hide two loads that aren't.

So each expert gets two biases, one for text tokens and one for image tokens. Each token's experts are chosen with the biases of its own kind, and weighted by its scores as before. After each training step, each set of biases is updated from the loads of its own kind of token. The step is 0.001 for both ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). In the code, the image biases are `bias_vl`, used for the tokens inside an image ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L822)).

Each of the 40 gates in the released weights has both sets, 384 numbers each, in FP32 ([one of its files](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model-00023-of-00048.safetensors)). Figure 12.3 sorts those of layer 20. Most experts need about the same bias: 323 of the 384 text biases lie within 0.05 of their median. The others are held back, 23 of them by more than 0.1. Without their biases, text tokens would crowd them.

The image biases hold back fewer experts, and push 20 others forward by more than 0.1. Those are experts that image tokens would otherwise leave idle.

![Figure 12.3. The 384 text biases and the 384 image biases of layer 20 in 1214's released weights, each set sorted from lowest to highest and drawn as a line, measured from its own median. Both lines stay close to 0 for most experts. The text line drops steeply at the left: its lowest bias is 0.46 below the median, and 23 experts lie more than 0.1 below it. The highest text bias is only 0.02 above it. Only 4 image biases lie more than 0.1 below the median, though the lowest is 0.57 below. The image line rises at the right, with 20 experts more than 0.1 above the median and the highest 0.29 above.](figures/12-3-released-biases.svg)

*Figure 12.3. The text and image biases of one layer in the released weights, sorted.*

The two sets don't rank the experts alike. In every one of the 40 layers, the rank correlation between an expert's text bias and its image bias is negative, between −0.13 and −0.54 (calculated). So the experts that one kind of token crowds tend to be ones the other kind leaves idle. A single set of biases would hide that imbalance.

The three layers of DSpark, the drafter of [chapter 28](28-dspark-drafting-ahead.md), have 128 routed experts each, and choose 3 for each token ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L142)). Their biases are all zero in the released weights, so their experts are chosen by score alone.

### No more fixed routing in the first layers

V3's first three layers kept ordinary dense feed-forward networks. V4 replaced them with expert layers that use **hash routing**. Each token's experts are fixed in advance, and looked up from its ID in the vocabulary ([§2.1](https://arxiv.org/html/2606.19348v1#S2.SS1)).

The idea comes from Hash Layers, in 2021. They route each token by a hash of its ID, with no routing parameters and no balancing term ([abstract](https://arxiv.org/abs/2106.04426)). A random assignment balances poorly, because a few tokens are far more frequent than the rest. So the paper also tries a table built before training, which gives the most frequent tokens to the emptiest experts first ([§3.1](https://arxiv.org/html/2106.04426v3#S3.SS1)).

V4-Flash routes its first 3 layers this way ([§4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1)). Its code keeps a fixed table of 129,280 × 6 expert numbers for each of them, one row per token in the vocabulary ([V4 code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L559)). The gate still weighs the 6 experts by its scores. Only the choice is fixed.

1214 has no such layers. All 40 use the learned gate, its code has no table and neither has its checkpoint ([`Gate`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L794)). The V4.1 report doesn't mention the change.

### Clipped at 10

V4's report describes loss spikes in training that kept coming back after rollbacks. It ties them to outliers in the expert layers, which routing itself seemed to make worse ([§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)). It gives two remedies, and admits that it doesn't fully understand why they work:

- **Anticipatory Routing.** Each step's experts are chosen with the parameters of an earlier step, so that the gate and the rest of the network don't change in lockstep. The choice is worked out ahead of time, which costs about 20% more time. So it runs only after a spike is detected, with a short rollback, and training returns to normal after a while.
- **Clamping.** SwiGLU makes two vectors. The one that passes through SiLU is capped at 10 from above, and the other is kept between −10 and 10. V4 clamped throughout the training of both its models, and found that this removed the outliers without hurting performance.

The clamping comes from OpenAI's gpt-oss models. Their model card calls the SwiGLU unconventional, with clamping and a residual connection, but gives no limit ([§2.2](https://arxiv.org/html/2508.10925v1#S2.SS2)). V4.1 keeps clamping at 10 ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)), and 1214's code applies it in every expert, the shared one included ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L848)).

Why has the first vector no lower limit? SiLU of a large negative number is already close to 0: SiLU(−10) is about −0.00045. Above 0, SiLU grows almost as fast as its input. With both clamps, no hidden value inside an expert can exceed 10 × SiLU(10) ≈ 99.995 in size (calculated).

The code's comment says the clamps keep the FP8 and FP4 values of training in range ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L833)). The values entering the third matrix are rounded to FP8 with one scale for every 32. So a single outlier would coarsen the steps of the other 31 in its group ([chapter 11](11-fewer-bits.md)).

### Where the experts run

The routed experts are stored in FP4 and the shared expert in FP8 ([chapter 11](11-fewer-bits.md)). One routed expert with its scales takes 18,800,640 bytes, and the 384 of one layer take 7.22 GB (calculated).

In the reference code, each GPU holds an equal share of the routed experts and runs them on every token that chose them. The GPUs then add up their results ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L904)). Serving systems use **expert parallelism**: the experts are spread over many GPUs, and each token is sent to the GPUs that hold its experts. DeepSeek's own service uses groups of 2 to 8 GPUs to read prompts, and 64 to 128 GPUs to write answers ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L47-L49)).

Balance matters here too, because the busiest GPU sets the pace. Each GPU holds extra copies of busy experts, and the copies are reassigned from the loads measured over recent steps ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L125)). When writing with 64 GPUs, each GPU holds 7 routed experts, one more than an even split. The slowest GPU was measured at 1.09 times the average ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L131)). [Chapter 20](20-splitting-the-model-across-gpus.md) covers how the experts are split in training, and [chapter 26](26-running-the-model.md) in service.

## The blueprint page

This page has the expert layers of DeepSeek-V4.1-Flash-1214: their settings, the steps for one token, what one layer holds, and what changed since V4. Each of the 40 layers has one expert layer, after its attention ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L994)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `num_hidden_layers` | 40 | Layers, each with an expert layer | Reported, and in the code |
| `hidden_size` | 5120 | Numbers in a token's vector | Reported, and in the code |
| `n_routed_experts` | 384 | Routed experts in each layer | Reported, and in the code |
| `n_shared_experts` | 1 | Experts that every token passes through | Reported, and in the code |
| `num_experts_per_tok` | 6 | Routed experts chosen for each token | Reported, and in the code |
| `moe_intermediate_size` | 2304 | The hidden size of each expert | Reported, and in the code |
| `hidden_act` | silu | The function inside each expert | In the code |
| `swiglu_limit` | 10.0 | Where the clamps sit | Reported, and in the code |
| `scoring_func` | sqrtsoftplus | The gate's score function | Reported for V4, and in the code |
| `topk_method` | noaux_tc | Choose with biases, without an auxiliary loss | Reported, and in the code |
| `norm_topk_prob` | true | The 6 weights are divided by their sum | In the code |
| `routed_scaling_factor` | 1.5 | Then multiplied by 1.5 | In the code |
| `dspark_n_routed_experts` | 128 | Routed experts in each layer of DSpark | In the code |
| `dspark_num_experts_per_tok` | 3 | Routed experts chosen there for each token | In the code |

These settings sit under `text_config` ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The step of 0.001 for the biases and the weight of 0.0001 for the sequence-wise loss are reported. They belong to training, whose code isn't released.

### Order of steps

Status: in the code, from `Block`, `Gate`, `Expert` and `MoE` in `inference/model.py`, with step 8 reported. The steps take one token through one expert layer.

1. **Normalise.** The token's vector, 5,120 numbers taken from the residual stream ([chapter 13](13-the-residual-stream.md)), goes through RMSNorm.
2. **Score.** Multiply it by the gate's 384 × 5,120 matrix in FP32, and apply Sqrt(Softplus) to each of the 384 results.
3. **Choose.** Add each expert's bias, from the image set if the token is part of an image and from the text set otherwise. Keep the 6 experts with the highest sums.
4. **Weigh.** Take the 6 chosen experts' scores without their biases, divide them by their sum and multiply them by 1.5.
5. **Run.** Each chosen expert multiplies the vector by two matrices of 2,304 × 5,120 and clamps the two results. It applies SiLU to the first and multiplies them number by number. It scales the result by its weight, and a third matrix, of 5,120 × 2,304, brings it back to 5,120 numbers.
6. **Share.** The shared expert does the same, without a weight.
7. **Add.** Sum the 7 results and return them to the residual stream.
8. **Update the biases, in training only.** After each step, in each set, lower by 0.001 the bias of every expert that received more tokens of its kind than the average. Raise by 0.001 the bias of every expert that received fewer.

### Formulas

The same steps again, for one token x:

```text
z_i  = w_i · x                                    each of the 384 rows of the gate, in FP32
s_i  = sqrt(ln(1 + e^z_i))                        the score, always above 0
S    = the 6 experts with the highest s_i + b_i   b from the token's set: text or image
g_i  = 1.5 · s_i / (sum of s_j over S)            for each i in S, so the 6 add up to 1.5
E(x) = W2 · (SiLU(min(W1 · x, 10)) ⊙ clip(W3 · x, −10, 10))
y    = sum of g_i · E_i(x) over S, plus E_shared(x)

after each training step, for each set and each expert i:
b_i  = b_i + 0.001 · sign(average load − load of i)
```

### What one layer holds

| Part | Shape | Parameters | Stored as |
|---|---|---|---|
| Gate | 384 × 5,120 | 1,966,080 | BF16 |
| Text biases | 384 | 384 | FP32 |
| Image biases | 384 | 384 | FP32 |
| One routed expert | 3 matrices of 2,304 × 5,120 | 35,389,440 | FP4, a scale per 32 |
| All 384 routed experts | | 13,589,544,960 | FP4, a scale per 32 |
| Shared expert | 3 matrices of 2,304 × 5,120 | 35,389,440 | FP8, a scale per block of 32 × 32 |
| **One layer** | | **13,626,901,248** | |

*Calculated from `config.json`, with the formats from the checkpoint ([chapter 11](11-fewer-bits.md)). With their gates and biases, the expert layers of all 40 layers hold 545.1 billion parameters.*

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Layers with experts | 43 | 40 |
| Numbers in a token's vector | 4,096 | 5,120 |
| Routed experts per layer | 256 | 384 |
| Hidden size of an expert | 2,048 | 2,304 |
| Experts per token | 6 routed and 1 shared | 6 routed and 1 shared |
| Routing in the first 3 layers | Fixed by the token's ID | The gate, as in every layer |
| Sets of biases | One | Two, for text and for images |
| Score function | Sqrt(Softplus) | Sqrt(Softplus) |
| Factor on the routed weights | 1.5 | 1.5 |
| Clamps inside each expert | 10 | 10 |
| Bias step, weight of the sequence-wise loss | 0.001, 0.0001 | 0.001, 0.0001 |
| Routed experts in all layers | 277.0 billion parameters | 543.6 billion parameters |

*Status: reported, and in the code and configuration of both releases. The last row is calculated.*

## The reader's check

How large is one expert? What share of the backbone do the experts take, and how much of it does one token use? You need:

- The model's width, 5,120, and an expert's hidden size, 2,304.
- 384 routed experts and 1 shared expert in each of 40 layers, with 6 routed experts chosen for each token.
- The backbone's 552 billion parameters.

Try it before reading on.

| Part | Working | Parameters |
|---|---|---|
| One expert | 3 × 5,120 × 2,304 | 35,389,440 |
| The experts of one layer | 385 × 35,389,440 | 13,624,934,400 |
| The experts of 40 layers | 40 × 13,624,934,400 | 544,997,376,000 |
| Used by one token in one layer | 7 × 35,389,440 | 247,726,080 |
| **Used by one written token** | 40 × 247,726,080 | **9,909,043,200** |

The experts take 545.0 billion of the backbone's 552 billion parameters, 98.7%. A written token uses 9.9 billion of them, 1.8%, most of the 16 billion it uses in all. A token of the prompt goes through only the lower 20 layers ([chapter 9](09-reading-with-half-the-network.md)), so it uses 4.95 billion, most of its 8 billion ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).

**A second check.** DSpark has 3 layers of 128 routed experts of the same size. They hold 3 × 128 × 35,389,440 = 13,589,544,960 parameters, about 13.6 billion: exactly as many as the 384 routed experts of one layer of the backbone.

## What isn't public

- **Why the routed experts' outputs are multiplied by 1.5.** `routed_scaling_factor` is 1.5 in V4 and V4.1. V3.2-Exp's configuration, which keeps V3's experts, uses 2.5 with 8 experts per token. Neither value is explained.
- **Why the score function changed.** V4's report replaced the sigmoid with Sqrt(Softplus) without a reason or a comparison. The step for the biases stayed at 0.001. But Su suggests that this step suited sigmoid scores, which lie between 0 and 1. For other functions, it may need tuning again.
- **Why hash routing went.** V4's code and report route its first three layers by token ID. 1214's code has no such layers, and V4.1's report doesn't mention the change.
- **How the biases were trained.** Were the loads counted over the whole batch or on each GPU? Was the step lowered to 0 near the end, as in V3's last 500 billion tokens? How were the image biases updated in steps with few images? The training after September's release left them alone. All three versions of V4.1 hold the same ones, apart from rounding ([chapter 30](30-what-changed-in-1214.md#how-far-the-weights-moved)).
- **Whether V4.1 needed Anticipatory Routing.** V4's report describes it as a remedy for loss spikes. V4.1's report mentions neither, and says only that its training on 45 trillion tokens had no instability.
- **How the sizes were chosen:** 384 experts with a hidden size of 2,304, 6 of them per token, and one shared expert of the same size. V4.1's report gives no comparisons, and describes its sequence-wise loss only by its weight.

## Next

The expert layer's output goes back into the residual stream, which carries each token's vector from layer to layer. V4.1 widens that stream to four copies and mixes them with Single-Pass mHC, the subject of [chapter 13](13-the-residual-stream.md).

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.1.1, §4.2.1, §4.2.2 | The experts' sizes, the text and image biases, clamping at 10, the 8 and 16 billion parameters, training without instability | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.1, §4.2.1, §4.2.2, §4.2.3 | Sqrt(Softplus), hash routing, V4-Flash's experts, loss spikes, Anticipatory Routing and clamping | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §2.1.2, §4.2, §4.5.2, §4.5.3 | Sigmoid scores, the bias rule in V3, the sequence-wise loss, the limit of 4 machines, the comparisons | `deepseek2024v3` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, `Gate`, `Expert` and `MoE`, the biases in the checkpoint | `deepseek2026v41flash1214` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | The hash table in V4's code | `deepseek2026v4flash` |
| [DeepSeek-V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) | V3's experts: sigmoid scores, groups and a factor of 2.5 | `deepseek2025v32exp` |
| [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | Expert parallelism in DeepSeek's service, and extra copies of busy experts | `deepseek2026deployqa` |
| [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538) | The sparsely gated mixture of experts, and the imbalance that feeds itself | `shazeer2017moe` |
| [GShard](https://arxiv.org/abs/2006.16668) | Two experts per token, and expert capacity | `lepikhin2020gshard` |
| [Switch Transformers](https://arxiv.org/abs/2101.03961) | One expert per token, the capacity factor, the auxiliary loss, the gate in float32 | `fedus2021switch` |
| [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | Fine-grained and shared experts, routing collapse, the tests of both | `dai2024deepseekmoe` |
| [Scaling Laws for Fine-Grained Mixture of Experts](https://arxiv.org/abs/2402.07871) | Granularity, and the saving over dense models | `krajewski2024granularity` |
| [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) | The bias rule, its step, MaxVio and the results | `wang2024auxfree` |
| [Hash Layers for Large Sparse Models](https://arxiv.org/abs/2106.04426) | Routing by token ID, and the balanced table | `roller2021hash` |
| [gpt-oss-120b and gpt-oss-20b model card](https://arxiv.org/abs/2508.10925) | Clamping in SwiGLU | `openai2025gptoss` |
| [Su Jianlin on expert balancing](https://kexue.fm/archives/10757), in Chinese | The bias rule derived from a balance objective, and why the biases can drift, read in [machine translation](https://rohin-garg.github.io/kexue-en/translations/translation_10757.html) | `su2025moe` |
