# 13. The residual stream: Single-Pass mHC

*Part III, The rest of the network. First draft, 17 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Every attention layer and every expert layer of DeepSeek-V4.1-Flash-1214 reads its input from a running sum, the **residual stream**, and adds its output back to it. In most Transformers, the stream is one vector per token. In V4 and V4.1, it's four copies, mixed around every such layer. **Hyper-Connections**, the first design of this kind, became unstable in large models. mHC made it stable by restricting the mixing to weighted averages. V4.1 now does in one pass what V4 needed several for, and halves the numbers moved to and from memory.

**New to this?** Read [chapter 4](04-the-transformer.md) first, for RMSNorm and the two sublayers of a Transformer layer. This chapter repeats what it needs.

**Already know Hyper-Connections and mHC?** Skip to [One pass instead of two](#one-pass-instead-of-two), then go to [the blueprint page](#the-blueprint-page).

## The problem

A Transformer of 40 layers, like 1214, has 80 sublayers: attention and a feed-forward or expert layer in each layer. In the usual design, no sublayer replaces the token's vector. Each reads the vector, passes it through RMSNorm, works out a change and adds the change to the vector it read ([chapter 4](04-the-transformer.md)). So the vector that enters any sublayer is the token's embedding plus the changes made below it. The one that leaves the last layer is the embedding plus 80 changes.

Nothing on the way multiplies the stream. So the embedding reaches the top unchanged, and the gradient travels back down the same way. The mHC paper calls this property the **identity mapping**. Following earlier research, it credits this property with keeping training stable and efficient at large scale ([mHC, §1](https://arxiv.org/html/2512.24880v2#S1)).

But the single stream is also a constraint. Every change is added with the same weight, and every sublayer reads the same vector. The authors of Hyper-Connections describe a seesaw. Normalising each sublayer's input, as V4.1 does, keeps gradients from fading in deep networks. But it tends to make the vectors of deeper layers more and more alike, so that extra layers add less. Normalising after the addition avoids that, but brings back the fading gradients ([Hyper-Connections, §1](https://arxiv.org/html/2409.19606v3#S1)).

V4 and V4.1 widen the stream to several vectors and let each sublayer choose how to read them and how to write to them. Widening raises three problems:

- **Stability.** Learned weights mix the vectors around every sublayer. So a signal crossing the 80 sublayers is multiplied by 80 sets of mixing weights, and small gains compound.
- **Memory traffic.** Four vectors are four times the numbers to read and write around every sublayer. These steps do little arithmetic for each number they move, so memory, not arithmetic, sets their speed ([mHC, §3.2](https://arxiv.org/html/2512.24880v2#S3.SS2)).
- **Order.** The weights that turn the vectors into a sublayer's input are worked out from all of them. So the vectors have to be read once to work out the weights, and again to use them ([V4.1 report, §2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)).

## How it works

The first two subsections introduce the idea, and what went wrong with it in large models. The third gives DeepSeek's answer, and the next three show how V4 and V4.1 run it. The last two look at the released weights, and at the cost in training.

### Four copies: Hyper-Connections

Zhu et al. published Hyper-Connections in September 2024 ([abstract](https://arxiv.org/abs/2409.19606)). The stream holds n copies of the token's vector instead of one. At the start, the embedding is copied n times. At the end, the copies are added up and passed to the final normalisation and the output head ([§2.1](https://arxiv.org/html/2409.19606v3#S2.SS1)). Around each sublayer, three sets of learned weights decide how the copies are used:

- The **input weights**, one for each copy, add the copies up into the sublayer's input.
- The **output weights**, one for each copy, say how much of the sublayer's output each copy receives.
- The **mixing table**, of n × n weights, makes each copy's new value out of the old ones.

Each new copy is then the old copies mixed by its row of the table, plus the sublayer's output times its output weight ([§2.1](https://arxiv.org/html/2409.19606v3#S2.SS1)). With one copy and every weight fixed at 1, this is the ordinary residual stream ([§3.1](https://arxiv.org/html/2409.19606v3#S3.SS1)). Figure 13.1 shows one sublayer with four copies.

![Figure 13.1. One sublayer with four copies of the residual stream, with illustrative numbers. On the left, four old copies of 5,120 numbers each. Each copy is multiplied by its input weight, 0.7, 0.2, 0.1 and 0.4, and the four are added up into one vector of 5,120 numbers, which goes through RMSNorm and then through the sublayer, attention or the expert layer, giving its output y. Below, a mixing table of 4 rows and 4 columns, with rows for the new copies and columns for the old copies. Row 0 reads 0.58, 0.14, 0.25 and 0.03, and every row and every column adds up to 1.00. On the right, the four new copies: each is its row of the table applied to the old copies, plus y times its output weight, 1.2, 0.8, 0.5 and 1.0.](figures/13-1-one-sublayer.svg)

*Figure 13.1. One sublayer with four copies: input weights, output weights and a mixing table.*

The sublayer itself doesn't change. It still reads and writes vectors of the model's width. So the stream can hold n times as much while the sublayers cost the same ([V4 report, §2.2](https://arxiv.org/html/2606.19348v1#S2.SS2)).

In the dynamic version of Hyper-Connections, the weights depend on the token. A projection of the normalised copies is passed through tanh, scaled by a learned factor that starts small, and added to fixed learned values ([§2.2](https://arxiv.org/html/2409.19606v3#S2.SS2)). The extra cost is small. In a model of 1 billion parameters, 4 copies added 0.03% to the parameters and 0.2% to the operations ([Appendix B](https://arxiv.org/html/2409.19606v3#A2)).

Did it help? With one copy, the dynamic weights did worse than the baseline. With 2 or more, models of 1 billion parameters trained better than the baseline, and going from 4 copies to 8 added little ([§4.1](https://arxiv.org/html/2409.19606v3#S4.SS1)). On OLMoE-1B-7B, a mixture-of-experts model, 4 copies converged 1.8 times faster. They scored 6 points higher on ARC-Challenge after 500 billion tokens ([§1](https://arxiv.org/html/2409.19606v3#S1), [§4.4](https://arxiv.org/html/2409.19606v3#S4.SS4)). The authors also saw no loss spikes with dynamic weights, while their 7-billion-parameter baseline had frequent ones ([§4.1](https://arxiv.org/html/2409.19606v3#S4.SS1), [§4.3](https://arxiv.org/html/2409.19606v3#S4.SS3)).

With more than one copy, the weights can even place two sublayers side by side. Both then read the same input, instead of one after the other ([§3.2](https://arxiv.org/html/2409.19606v3#S3.SS2)).

### What went wrong at scale

DeepSeek tried Hyper-Connections with 4 copies in mixture-of-experts models modelled on V3 ([mHC, §5.1](https://arxiv.org/html/2512.24880v2#S5.SS1)). At 27 billion parameters, training loss surged around step 12,000, together with instability in the size of the gradients ([§3.1](https://arxiv.org/html/2512.24880v2#S3.SS1)). V4's report puts it plainly: training frequently became numerically unstable when many layers were stacked ([§2.2](https://arxiv.org/html/2606.19348v1#S2.SS2)).

The mixing table is the cause. Follow a signal from a low sublayer to a high one. On the way, it's multiplied by every mixing table in between, and nothing keeps their product near 1 ([mHC, §1](https://arxiv.org/html/2512.24880v2#S1)). The paper measured how much that product can amplify. Its largest row sum, in absolute value, is the limit for a signal going up. Its largest column sum is the limit for a gradient coming down. Both should stay close to 1. In the 27-billion-parameter model, they peaked at about 3,000 ([§3.1](https://arxiv.org/html/2512.24880v2#S3.SS1)).

Yet the mixing table is also where most of the gain comes from. In the paper's tests, the mixing table alone gave 0.022 of the 0.027 by which full Hyper-Connections lowered their model's loss ([§3](https://arxiv.org/html/2512.24880v2#S3)).

### Rows and columns that add up to one

DeepSeek published mHC on the last day of 2025 ([abstract](https://arxiv.org/abs/2512.24880)). It keeps the copies and the three sets of weights, but restricts them ([§4.1](https://arxiv.org/html/2512.24880v2#S4.SS1)). The input and output weights can't be negative, so copies can't cancel each other out. The mixing table must be **doubly stochastic**: no negative entries, and every row and every column adds up to 1.

Read each row of the table as the recipe for one new copy, and each column as the way one old copy is shared out. Rows that add up to 1 make each new copy a weighted average of the old ones. Columns that add up to 1 share each old copy out in full, so the copies keep their sum. Three properties follow ([§4.1](https://arxiv.org/html/2512.24880v2#S4.SS1)):

- **No amplification.** Such a table can't lengthen any vector: its spectral norm, the most it can stretch one, is at most 1.
- **Closed under products.** The product of two such tables is another one, so the product of all the tables between two sublayers is one too.
- **The old stream as a special case.** With a single copy, the only such table is the number 1, and mHC becomes the ordinary residual connection.

How do 16 numbers become such a table? mHC uses the **Sinkhorn-Knopp** algorithm. It raises e to the power of each number, which makes them all positive. Then it divides each column by its sum and each row by its sum, and repeats ([§4.2](https://arxiv.org/html/2512.24880v2#S4.SS2)). Sinkhorn and Knopp proved in 1967 that this converges. For a matrix of positive numbers, alternately scaling the rows and columns leads to a doubly stochastic one ([Sinkhorn and Knopp](https://doi.org/10.2140/pjm.1967.21.343)).

mHC stops after 20 rounds, and so do V4 and V4.1 ([§4.2](https://arxiv.org/html/2512.24880v2#S4.SS2), [V4 report, §4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1), [V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). The table in Figure 13.1 was made this way. Each round ends with the rows, so their sums are exact, and the column sums close in. After one round, they lie between 0.87 and 1.09, and after three between 0.977 and 1.016. After 20, they differ from 1 by less than 10⁻⁷ (calculated).

At 27 billion parameters, the restriction worked. With mHC, the largest gain of the product across the layers peaked at about 1.6, not 3,000. It isn't exactly 1 because 20 rounds leave each table only nearly doubly stochastic ([§5.4](https://arxiv.org/html/2512.24880v2#S5.SS4)).

The model ended training with a loss 0.021 below the baseline's. Of 8 benchmarks, it beat the baseline on all 8 and Hyper-Connections on 7. On BBH, a set of reasoning tasks, it scored 51.0, against 48.9 with Hyper-Connections and 43.8 for the baseline ([§5.2](https://arxiv.org/html/2512.24880v2#S5.SS2)).

### How V4 and V4.1 work out the weights

V4 adopted mHC with 4 copies ([V4 report, §2.2](https://arxiv.org/html/2606.19348v1#S2.SS2), [§4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1)), and V4.1 keeps it ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). Each of the 80 sublayers has its own weights, worked out for every token from the copies that reach it ([V4 report, §2.2](https://arxiv.org/html/2606.19348v1#S2.SS2)):

1. Lay the four copies end to end, 20,480 numbers.
2. Multiply them by a matrix of 24 × 20,480, and divide the 24 results by the root mean square of the 20,480 numbers.
3. Multiply the first 4 results by one learned factor, the next 4 by a second and the last 16 by a third. Add a learned fixed value to each of the 24.
4. Pass the first 4 through a sigmoid. They become the input weights, between 0 and 1. Pass the next 4 through a sigmoid and double them. They become the output weights, between 0 and 2. Put the last 16 through 20 rounds of Sinkhorn-Knopp. They become the mixing table.

Why divide after multiplying? Dividing every input by one number divides every output by it too, so the result is the same. V4.1's report notes that a single pass over the copies can then gather both the products and the sum of squares ([§2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)). The factors start small ([V4 report, §2.2](https://arxiv.org/html/2606.19348v1#S2.SS2)). Hyper-Connections worked out each copy's weights from that copy alone ([mHC, §3](https://arxiv.org/html/2512.24880v2#S3)). mHC reads the four copies as one vector ([§4.2](https://arxiv.org/html/2512.24880v2#S4.SS2)).

In 1214's code, the 24 numbers come from one projection ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L956)). One GPU kernel, a program that runs on the GPU, turns them into the three sets ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L427-L458)). The sublayer's output then goes back with the output weights. Each new copy is the old copies mixed by its row of the table, plus the output times the copy's output weight ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L967)).

### One pass instead of two

V4.1's report counts the numbers moved to and from memory for one token around one sublayer, with n copies of d numbers ([§2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)). V4 ran the mixing as three kernels, one after another, and the sublayer's RMSNorm as a fourth:

1. The residual update reads the old copies and the previous sublayer's output, (n + 1)d numbers, and writes the new copies, nd.
2. The weights for this sublayer are worked out from the new copies, which takes reading them, nd.
3. The input mixing reads the copies again, nd, and writes the sublayer's input, d.
4. RMSNorm reads the input and writes it normalised, d each way.

That's (3n + 2)d read and (n + 2)d written, (4n + 4)d in all. The least any implementation could move is (n + 1)d each way: read the old copies and the output once, and write the new copies and the normalised input once. V4's kernels move twice that.

Which of these steps can share a pass? The first two can. The residual update works on each part of the vector on its own, so each piece of the new copies can feed the sums for the weights as soon as it's made. The input mixing can't join them. It needs this sublayer's input weights, and those exist only once the sums over all 20,480 numbers are complete. So even when fused, mHC takes two passes, (3n + 2)d ([§2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)).

V4.1's **Single-Pass mHC** removes the wait. Each sublayer uses the input weights that the sublayer before it worked out ([§2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)). Its mixing table and output weights still come from the copies that reach it. With the input weights known in advance, each piece of the copies can go into the input as soon as it's made. Meanwhile, the sums for the other weights build up.

One kernel, **Mega-mHC**, does all of it in a single pass: the residual update, the input mixing, the next weights, the RMSNorm and the conversion of the input to FP8 ([chapter 11](11-fewer-bits.md)). It moves (2n + 2)d, half of V4's (4n + 4)d. Figure 13.2 compares the three ways.

![Figure 13.2. The numbers moved to and from memory for one token around one sublayer, with 4 copies of d numbers, drawn as bars in the order the steps run. Top, V4's four kernels: the residual update reads 5d and writes 4d, working out the weights reads 4d, the input mixing reads 4d and writes d, and RMSNorm reads d and writes d, 20d in all. The input mixing has to wait until the weights are complete, which needs all 20,480 numbers. Middle, mHC fused into two passes: the first pass does the residual update and the weights, reading 5d and writing 4d, and the second does the input mixing and RMSNorm, reading 4d and writing d, 14d in all. Bottom, V4.1's Single-Pass mHC in one kernel, Mega-mHC, which reads 5d and writes 5d, 10d in all, the least possible, because each sublayer uses input weights worked out one sublayer earlier.](figures/13-2-reads-and-writes.svg)

*Figure 13.2. The order of reads and writes around one sublayer, before and after Single-Pass mHC.*

What does the shift cost? The report gives no measurements, only this: "Empirically, this shift incurs negligible performance degradation" ([§2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)). Pre-training kept V4's separate kernels, because the shift changes only which input weights each sublayer uses. Mega-mHC is for serving. It's in DeepGEMM, DeepSeek's library of GPU kernels ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)). A test there checks it against a short reference in PyTorch that shows each step ([DeepGEMM test](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_mega_mhc.py#L123-L204)).

1214's code shows the shift in each layer ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L984-L996)). The layer's attention takes its input weights from the expert layer of the layer below. Its expert layer takes them from its own attention, and passes its own on to the next layer. V4's code works out a sublayer's input weights and uses them in the same step ([V4 code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L673-L681)).

### Where the copies begin and end

In 1214's code ([`Transformer`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1260-L1272)):

- The token's embedding is copied four times.
- The first attention layer has no sublayer before it, so it reads copy 0 alone ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1162-L1165)). The four copies are still equal at that point.
- Before layers 1 and 14, Engram adds what it looks up into the copies ([chapter 14](14-engram.md)).
- DSpark, the drafter of [chapter 28](28-dspark-drafting-ahead.md), reads the average of the four copies as they enter layers 37, 38 and 39.
- After layer 39, the input weights from its expert layer add the copies up into one vector, which goes through RMSNorm to the output head.

V4's code has a separate set of weights for that last step, worked out from the final copies by a matrix of its own ([V4 code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L797-L799)). 1214's checkpoint has no such weights, and DeepSeek's serving engine keeps them only for models without the shift ([DeepInfer code](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/deepseek.py#L253-L266)).

### What the released weights show

Each of the 24 numbers in step 3 above is the sum of two parts. One is a fixed value, the same for every token. The other is worked out from the token. The checkpoint holds the fixed values of all 80 sublayers ([its index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model.safetensors.index.json) lists where each is stored). Suppose the part worked out from the token were 0. Then the fixed values alone give a set of weights for each sublayer, and these follow a clear pattern (calculated):

- **Each layer favours one copy.** In all 40 layers, the input weights that the fixed values give favour the same copy in both of the layer's sets. It's copy 0 in layers 0, 4, 8 and so on, copy 1 in layers 1, 5, 9 and so on, then copies 2 and 3. In 74 of the 80 sets, the favoured copy's weight is above 0.8. In 77, every other copy's is below 0.2.
- **The fixed mixing keeps the copies apart.** In 74 of the 80 mixing tables that the fixed values give, every copy keeps at least 0.9 of itself.

Because of the shift, the input weights worked out around a layer's attention serve its expert layer. Those worked out around its expert layer serve the next layer's attention. So each copy is read mainly by two sublayers in a row. Figure 13.3 shows the input weights that the fixed values give each sublayer.

![Figure 13.3. A grid with one column for each of the 80 sublayers in the order they run, attention 0, expert layer 0, attention 1 and so on up to expert layer 39, plus a last column for the output head, and one row for each of the 4 copies. Each cell is shaded by the input weight that the fixed values in 1214's released weights give that copy, from almost white for 0 to dark blue for 1. In almost every column one cell is dark and the other three are light. The dark cells form a staircase: attention 0, set by the code, expert layer 0 and attention 1 read copy 0, the next two sublayers read copy 1, the next two copy 2, the next two copy 3, and then the pattern repeats every 8 sublayers up to the head, which reads copy 3.](figures/13-3-released-input-weights.svg)

*Figure 13.3. Which copy each sublayer reads, from the fixed values in the released weights.*

The input weights and the mixing resemble the starting point that Hyper-Connections proposed. There, layer k reads only copy k mod n, the remainder when k is divided by n. The mixing table leaves each copy as it is, and every copy receives the whole output. So training starts from an ordinary residual stream ([Hyper-Connections, §2.3](https://arxiv.org/html/2409.19606v3#S2.SS3)).

The released output weights fit that picture less well. Those the fixed values give lie between 0 and 0.87 in layers 0 to 4, and between 0.79 and 1.27 in layers 30 to 39 (calculated). Whether V4.1 started from Hyper-Connections' values isn't public. How much each token actually mixes the copies depends on the part worked out from it, which the weights alone don't show.

### What it costs in training

The copies mean more activations to keep for the backward pass, and more data to send between the GPUs that hold consecutive layers ([V4 report, §3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2)). V4 took three measures against that:

- **Fused kernels.** V4 merged mHC's steps into fewer kernels, for training as well as serving.
- **Recomputing instead of storing.** In the backward pass, V4 recomputed most of the states passed between layers and all the normalised sublayer inputs.
- **An adjusted schedule.** V4 changed its DualPipe schedule to make room for the extra communication ([chapter 20](20-splitting-the-model-across-gpus.md)).

Together, these held mHC's cost to 6.7% of the time of a pipeline stage ([§3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2)). The mHC paper describes the same measures. Its recomputation stores only the input to the first of each run of layers ([mHC, §4.3](https://arxiv.org/html/2512.24880v2#S4.SS3)).

Is there open training code for V4.1? The nearest thing is a reference branch of Megatron-LM, NVIDIA's training library. The pull request that tracks it lists Single-Pass mHC among the parts done, and says the branch itself won't be merged ([pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)).

## The blueprint page

This page has the residual stream of DeepSeek-V4.1-Flash-1214: its settings, the steps around one sublayer, what the mixing holds, and what changed since V4. Each of the 40 layers mixes the copies twice, around attention and around the expert layer ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L984-L995)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `hc_mult` | 4 | Copies of the residual stream | Reported, and in the code |
| `hc_sinkhorn_iters` | 20 | Rounds of Sinkhorn-Knopp for each mixing table | Reported, and in the code |
| `hc_eps` | 1e-06 | Added to the input weights and in each round | In the code |
| `hidden_size` | 5120 | Numbers in each copy | Reported, and in the code |
| `num_hidden_layers` | 40 | Layers, each mixing the copies twice | Reported, and in the code |
| `rms_norm_eps` | 1e-20 | Added to the mean square, in the mixing and in every RMSNorm of the text model | In the code |

These settings sit under `text_config` ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The factor of 2 on the output weights is in the code, not in the configuration ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L429)).

### Order of steps

Status: in the code, from `Block`, `Transformer` and `make_identity_pre_mix` in `inference/model.py` and `hc_split_sinkhorn` in `inference/kernel.py`. The steps take one token through one sublayer, attention or the expert layer, with 4 copies of 5,120 numbers.

1. **Project.** Lay the 4 copies end to end, 20,480 numbers in FP32. Multiply them by the sublayer's 24 × 20,480 matrix, and divide the 24 results by the root mean square of the 20,480 numbers.
2. **Split.** Multiply the first 4 results by the first factor, the next 4 by the second and the last 16 by the third. Add the 24 fixed values. The input weights are the sigmoids of the first 4, plus 10⁻⁶. The output weights are twice the sigmoids of the next 4. The mixing table is the last 16 after 20 rounds of Sinkhorn-Knopp.
3. **Collapse.** Add up the 4 copies, each times the input weight from the sublayer before. The first sublayer takes copy 0 alone.
4. **Normalise.** Pass the result through the sublayer's RMSNorm.
5. **Run** the sublayer.
6. **Expand.** Make each new copy from the old copies with its row of the mixing table, and add the sublayer's output times the copy's output weight.
7. **Pass on** the input weights from step 2 to the next sublayer. After the last sublayer, they collapse the copies for the final RMSNorm and the output head.

### Formulas

The same steps again, for one token:

```text
X     = the 4 copies, X[0] to X[3], 5,120 numbers each
v     = X laid end to end                            20,480 numbers, in FP32
z     = (W · v) / sqrt(mean(v²) + 1e-20)             24 numbers, W is 24 × 20,480
a     = sigmoid(f1 · z[0..3] + s[0..3]) + 1e-6       input weights, for the next sublayer
c     = 2 · sigmoid(f2 · z[4..7] + s[4..7])          output weights
B     = Sinkhorn(M)                                  4 × 4, rows and columns add up to 1
u     = sum of a_prev[i] · X[i] over the 4 copies    a_prev from the sublayer before
y     = F(RMSNorm(u))                                attention or the expert layer
X'[j] = c[j] · y + sum of B[j][i] · X[i] over i      the 4 new copies

M[j][i] = f3 · z[8 + 4i + j] + s[8 + 4i + j], the raw weight of old copy i in new copy j.
Sinkhorn(M): E = e^M, then 20 times, divide each column of E by its sum, then each row.
```

### What the mixing holds

| Part | Shape | Parameters | Stored as |
|---|---|---|---|
| Projection | 24 × 20,480 | 491,520 | FP32 |
| Fixed values | 24 | 24 | FP32 |
| Factors | 3 | 3 | FP32 |
| **One sublayer** | | **491,547** | |
| **All 80 sublayers** | | **39,323,760** | |

*Calculated from the checkpoint, where the three parts are `hc_attn_fn`, `hc_attn_base` and `hc_attn_scale` for attention, and `hc_ffn_fn`, `hc_ffn_base` and `hc_ffn_scale` for the expert layer. The 3 layers of DSpark hold another 2,949,282.*

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Copies of the stream | 4 | 4 |
| Numbers in each copy | 4,096 | 5,120 |
| Sublayers that mix the copies | 86 | 80 |
| Rounds of Sinkhorn-Knopp | 20 | 20 |
| Input weights a sublayer uses | Its own | Those of the sublayer before |
| Weights that collapse the copies for the head | Their own, from a 4 × 16,384 matrix | The last expert layer's input weights |
| Added to the mean square before normalising | 10⁻⁶ | 10⁻²⁰ |
| Numbers moved around a sublayer, per token | 20d, with V4's kernels | 10d, with Mega-mHC |

*Status: reported, and in the code and configuration of both releases. The values added to the mean square are in the code and configurations but not the reports. The sublayer counts are calculated from the layer counts, and the last row applies the V4.1 report's counts to 4 copies.*

## The reader's check

Count the numbers that V4 and V4.1 move to and from memory, for one token around one sublayer. You need:

- 4 copies of d numbers each, and the sublayer's output, also d numbers.
- V4's four kernels, in order. The residual update reads the old copies and the output and writes the new copies. The weights are worked out from the new copies. The input mixing reads the copies and writes the input. RMSNorm reads the input and writes it normalised.
- V4.1's Mega-mHC, which reads the old copies and the output once, and writes the new copies and the normalised input once.

Try it before reading on.

| Step | Reads | Writes |
|---|---|---|
| Residual update | 4d + d = 5d | 4d |
| Weights | 4d | only the 24 weights |
| Input mixing | 4d | d |
| RMSNorm | d | d |
| **V4, four kernels** | **14d** | **6d** |
| **V4.1, Mega-mHC** | **5d** | **5d** |

The 24 weights are too few to count next to d = 5,120 numbers, and the report leaves them out too. V4 moves 20d and V4.1 10d. With d = 5,120, that's 102,400 numbers against 51,200. Over the 80 sublayers, it's 8,192,000 against 4,096,000 for each token (calculated).

And with a single stream? Counted the same way, it would move 4d: read the vector and the output, write the new vector and the normalised input. So the four copies still cost 2.5 times the traffic of one stream. V4's kernels cost 5 times.

**A second check.** Each sublayer's mixing holds a 24 × 20,480 matrix, 24 fixed values and 3 factors, 491,547 parameters. The 80 sublayers hold 80 × 491,547 = 39,323,760, about 0.007% of the backbone's 552 billion. Working out the weights takes one multiply-add per number of the 80 matrices, 80 × 491,520 = 39,321,600 per token. The experts a token uses hold 9.9 billion parameters, one multiply-add each ([chapter 12](12-experts.md)). So the mixing adds about 0.4% to their work (calculated).

## What isn't public

- **How much the shift costs.** V4.1's report calls the drop in performance negligible, and gives no measurements of the model with the shift or without it.
- **Why four copies.** V4 and V4.1 use 4 without comparing other numbers. In the Hyper-Connections paper, going from 4 copies to 8 added little at 1 billion parameters, and the mHC paper tested only 4.
- **How the mixing was initialised.** The reports say only that the factors start small. The fixed input weights and mixing in the released weights resemble the starting point of Hyper-Connections. But how training began, and how far the values moved, isn't known.
- **Why the output weights can reach 2, and why 20 rounds.** Neither the papers nor the reports explain the factor of 2 or compare other numbers of rounds. The mHC paper calls 20 a practical value.
- **Why the value added before normalising fell to 10⁻²⁰.** V4's configuration adds 10⁻⁶ to the mean square, in every RMSNorm and in the mixing, and 1214's adds 10⁻²⁰. Neither report mentions the change. Both give 10⁻²⁰ only as a constant of the optimisers, a separate setting ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)).

## Next

Before two of the 40 layers, the copies receive more than the sublayers' outputs. Engram turns the last few tokens into addresses in tables that hold 196.6 billion parameters. It adds the rows it finds into the copies, each copy through a gate of its own. [Chapter 14](14-engram.md) shows how.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.4.1, §3.2, §4.2.1, §4.2.2 | Single-Pass mHC, the memory traffic of each version, Mega-mHC, 4 copies, 20 rounds, and the optimisers' 10⁻²⁰ | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.2, §3.4.2, §4.2.1, §4.2.2 | mHC as V4 uses it, how the weights are worked out, the cost in training, the optimisers' 10⁻²⁰ | `deepseek2026v4` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, `Block`, `Transformer` and `hc_split_sinkhorn`, the fixed values in the checkpoint | `deepseek2026v41flash1214` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4's mixing without the shift, and its separate weights for the head | `deepseek2026v4flash` |
| [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) | The identity mapping, why Hyper-Connections fail at scale, doubly stochastic mixing, the tests at 27 billion parameters, recomputation | `xie2025mhc` |
| [Hyper-Connections](https://arxiv.org/abs/2409.19606) | Copies of the stream and the three sets of weights, the seesaw, the first tests, the starting point | `zhu2024hyper` |
| [Concerning nonnegative matrices and doubly stochastic matrices](https://doi.org/10.2140/pjm.1967.21.343) | Why alternate scaling of rows and columns converges | `sinkhorn1967` |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | The reference for Mega-mHC | `deepseek2025deepgemm` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | No separate weights for the head when serving a model with the shift | `deepseek2026deepinfer` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | Single-Pass mHC in the reference branch for training V4.1 | `megatron2026v41` |
