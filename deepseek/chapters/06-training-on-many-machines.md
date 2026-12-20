# 6. Training on many machines

*Part I, Foundations. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

A training step for DeepSeek-V4.1-Flash has to hold 552 billion backbone parameters and their state, pass 100.6 million tokens through 40 layers, and fit devices whose fast memory is measured in tens of gigabytes. One GPU cannot. This chapter explains why a large model is split, the five ways to cut it, what each cut costs in memory and communication, and how to judge a token budget. It ends with the 20-tokens-per-parameter rule and why it does not settle V4.1's 45 trillion tokens.

**Can you answer these three questions?** If you can, skip this chapter.

1. Name the five ways a training job can be split across GPUs, and say what each one divides.
2. In BF16 mixed-precision training with Adam, why does one parameter need 16 bytes of model state, and what do ZeRO stages 1, 2 and 3 share out among data-parallel replicas?
3. What does Chinchilla's 20-tokens-per-parameter rule imply for V4.1's 552-billion-parameter backbone, and why is that number not a verdict on its 45-trillion-token run?

If an answer is missing, read on; each term is defined where it first appears. [Chapter 5](05-the-machine.md) explains GPU memory, and [chapter 4](04-the-transformer.md) describes the layers whose activations are counted here.

## The problem

A team has a cluster and a model to train: many GPUs, and a model around the size of V4.1's 552-billion-parameter backbone. Before writing a training loop, the team must answer three questions: which numbers does each GPU hold, which numbers must travel to another GPU, and how long does a step take? This chapter gives the first two answers.

A training step in memory has four parts. The **weights** are the model's learned numbers. The **gradients**, computed in the backward pass, say how each weight should change. The **optimiser state** is what the update rule remembers: for Adam, a momentum and a variance per parameter, plus an FP32 master copy of the weights. The **activations** are the forward pass's intermediate values, kept because the backward pass needs them again. [ZeRO, §3](https://arxiv.org/html/1910.02054v3#S3) gives this breakdown; the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) calls the first three the model state.

The model state is large before any activation. In standard BF16 mixed precision with Adam, each parameter needs 2 bytes for its BF16 weight, 2 for its BF16 gradient, 4 for the FP32 master weight, 4 for momentum and 4 for variance: 16 bytes in all ([ZeRO, §3.1](https://arxiv.org/html/1910.02054v3#S3.SS1)). For 552 billion parameters that is 8.832 TB (calculated). V4.1 uses Muon for its matrix parameters and other rules elsewhere ([chapter 18](18-optimisers.md)), so this is not V4.1's own training account; it is the standard dense estimate, and it shows the scale. At 80 GB per GPU, the state alone would fill more than 110 GPUs (calculated); the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) uses 80 GB H100s for its examples.

Activations grow with the batch and, for attention, with the square of the sequence length ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). V4.1 trains on sequences of up to 1,048,576 tokens ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). One copy of a token's 5,120-number hidden state for a million tokens is 10.7 GB in BF16 at one layer boundary (calculated, [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)); V4.1's residual stream carries four copies ([chapter 13](13-the-residual-stream.md)), making 43.0 GB at one boundary and 1.72 TB if one were kept at each of the 40 layers (calculated, [chapter 20](20-splitting-the-model-across-gpus.md)). One long sequence can exceed a GPU without a single weight in sight.

Three problems follow, and the chapter takes them in order:

- **The state does not fit.** Weights, gradients and optimiser state together are far larger than one GPU. Data parallelism, the simplest way to use more GPUs, makes a full copy on every replica and saves nothing.
- **The activations do not fit either.** They grow with batch size and sequence length, fastest at long context.
- **Each cut costs communication.** Keeping less on each GPU means moving more between GPUs. That is affordable only when hidden behind arithmetic or carried by a fast link.

## How it works

Figure 6.1 maps the five cuts: the batch, the layers, the matrices inside a layer, the experts inside a layer, and the sequence. Most large runs use several at once. The sections below take them in turn, then turn to sharing state, recomputation and overlap, and close with the training budget.

### What has to fit in memory

The 16-byte rule for model state is worth setting out line by line, because each line is a separate claim on memory. The table assumes BF16 weights and gradients, an FP32 master copy and Adam's two FP32 moments: the accounting of [ZeRO, §3.1](https://arxiv.org/html/1910.02054v3#S3.SS1), applied to V4.1's 552-billion-parameter backbone.

| Part of the state | Bytes per parameter | For 552 billion parameters | When it is held |
|---|---|---|---|
| Weight, BF16 | 2 | 1.104 TB | Throughout |
| Gradient, BF16 | 2 | 1.104 TB | From its backward pass to the update |
| Master weight, FP32 | 4 | 2.208 TB | Throughout |
| Momentum, FP32 | 4 | 2.208 TB | Throughout |
| Variance, FP32 | 4 | 2.208 TB | Throughout |
| **Model state** | **16** | **8.832 TB** | |

*Standard BF16 mixed-precision Adam accounting from [ZeRO, §3.1](https://arxiv.org/html/1910.02054v3#S3.SS1), applied to the 552 billion backbone parameters reported in [V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1). All totals are calculated in decimal units, where 1 TB = 10¹² bytes. Activations, temporary buffers and fragmentation are excluded. V4.1's optimiser mix differs; see [chapter 18](18-optimisers.md).*

This table is a lower bound, not a memory plan. Training libraries also keep flat all-reduce buffers, kernel workspaces and a cache of freed blocks. The [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) notes that CUDA kernels alone can occupy 1 to 2 GB, and [ZeRO, §3.2](https://arxiv.org/html/1910.02054v3#S3.SS2) reports out-of-memory failures with over 30% of memory still free. FP32 gradient accumulation adds 4 bytes per parameter ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). A real plan starts above 16 bytes and leaves room to work.

Activations behave differently. Their size tracks the shape of the work: tokens in flight, layer width, the values the backward pass must keep, and sequence length. The model state is fixed once the model is chosen; activations change with batch size and sequence length, which is why they dominate at long context. Attention adds a term that grows with the square of the sequence length unless the implementation avoids storing the score matrix.

At one layer boundary, a million V4.1 tokens of 5,120 numbers each take 10.7 GB in BF16 (calculated); the residual stream's four copies take that to 43.0 GB. That is one boundary of one sequence, while a step passes many micro-batches through all 40 layers.

### Five cuts through one model

Each cut answers a different question. Data parallelism asks which batch a GPU works on. Pipeline parallelism asks which layers it owns. Tensor parallelism asks which slice of each matrix it multiplies. Expert parallelism asks which experts it stores. Context parallelism asks which stretch of the sequence it holds.

![Figure 6.1. Five panels show how one training job is split across GPUs. Panel a, data parallelism, has four identical replicas on GPUs 0 to 3, each with a different batch slice; a double-ended arrow is labelled gradients all-reduced once a step. Panel b, pipeline parallelism, puts layer groups 0 to 9, 10 to 19, 20 to 29 and 30 to 39 on GPUs 0 to 3, with arrows and the caption the batch is cut into micro-batches; activations cross each cut. Panel c, tensor parallelism, draws weight matrix W as four coloured column strips W0 to W3, one per GPU, leading through × X to an output-slices box labelled Y0 to Y3: a column split computes side-by-side output slices; a following row-split matrix forms partial sums that are all-reduced inside the layer. Panel d, expert parallelism, puts experts E0 to E7 in pairs on GPUs 0 to 3; the caption says tokens are all-to-all to the experts they chose, and the results return. Panel e, context parallelism, splits a sequence into four coloured quarters on GPUs 0 to 3, with a dashed arrow and the caption attention reads keys and values made on other GPUs. A footer gives tensor × data = 8 × 64 = 512 GPUs and says the drawing is not to scale.](figures/06-1-five-cuts.svg)

*Figure 6.1. The five ways to split a training job. Data, pipeline, tensor, expert and context cuts can be combined.*

| Way | What is divided | Each GPU holds | What crosses |
|---|---|---|---|
| Data | The batch | A whole replica, with its own share of the batch | Gradients, once a step |
| Pipeline | Layers, in stages | A few consecutive layers | Activations at each stage boundary |
| Tensor | Each matrix, in slices | A slice of every matrix in its layers | Partial results, inside each layer |
| Expert | The experts of each MoE layer | Some experts, plus any dense parts | Tokens to the experts they chose, and back |
| Context | The sequence, in stretches | A stretch of every sequence | Keys and values from other stretches |

*Sources for the table: [Megatron-LM, §2.1](https://arxiv.org/html/2104.04473v5#S2.SS1) for data and [§2.2](https://arxiv.org/html/2104.04473v5#S2.SS2) for pipeline, [Shoeybi et al., §3](https://arxiv.org/html/1909.08053v4#S3) for tensor, [GShard, §2.1](https://arxiv.org/html/2006.16668v1#S2.SS1) and [Switch Transformers, §2.1](https://arxiv.org/html/2101.03961v3#S2.SS1) for expert, and the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) for context.*

The cuts combine. Shoeybi et al. trained an 8.3-billion-parameter model on 512 GPUs with eight-way tensor parallelism inside each group and 64-way data parallelism across groups ([Megatron-LM, §5.1](https://arxiv.org/html/1909.08053v4#S5.SS1)). Narayanan et al. then combined tensor, pipeline and data parallelism ([Megatron-LM, §1](https://arxiv.org/html/2104.04473v5#S1)). The degrees multiply: 8 × 64 = 512. A million-token sequence adds context parallelism; a sparse model adds expert parallelism. DeepSeek's V4 training framework is described in [V4 report, §3.4](https://arxiv.org/html/2606.19348v1#S3.SS4); [chapter 20](20-splitting-the-model-across-gpus.md) takes up V4.1's changes.

Which cuts are needed depends on what is too large. A state that does not fit calls for pipeline, tensor or ZeRO splitting. Activations that do not fit call for context or tensor splitting, smaller micro-batches, or recomputation. The cluster's links decide how large each degree can usefully be.

### Data parallelism and the cost of copies

In data parallelism, each GPU or group holds a complete replica and works on a different slice of the batch. Every replica computes its own loss and backward pass; at the end of the step the replicas add their gradients and take the same update. The addition is an **all-reduce**: every GPU finishes with the same summed gradient ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). In symbols, a replica holds 16Ψ bytes of state, with no division by the data-parallel degree *N*_d.

Data parallelism raises throughput and batch size but does not shrink the state. It needs at least one sequence or micro-batch per replica, so batch size caps the number of replicas that can each receive a sample ([Megatron-LM, §3.3](https://arxiv.org/html/2104.04473v5#S3.SS3)). When the target batch is smaller than the number of GPUs, the extra GPUs need another cut. **Gradient accumulation** is the other lever: a GPU runs several micro-batches, sums their gradients, and performs one optimiser step, increasing the effective batch without more memory at the cost of sequential work ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

The all-reduce is the cost. With *K* gradient values, a ring all-reduce sends each GPU's values around a ring in chunks, adding as they go and then passing the sums around again. A GPU sends and receives about 2*K* values in the large-*N* limit, independent of the number of GPUs, while each round trip adds latency ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). It can start layer by layer as the backward pass produces gradients, with small gradients packed into larger buckets, so that transfer hides behind arithmetic ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

When a layer itself cannot fit on one GPU, data parallelism reaches its limit. Sharding the state among replicas is ZeRO; sharding the layer's arithmetic is tensor parallelism; sharding its depth is pipeline parallelism.

### Tensor, context and expert cuts

**Tensor parallelism** cuts inside a layer. In *Y* = *XW*, splitting the columns of *W* gives each GPU a slice of the output columns; those slices are not summed. Splitting the rows of *W* splits the inner dimension, with the input split to match: each GPU forms a partial sum, and the partial sums are added. Shoeybi et al. split the feed-forward layer's first matrix by columns and its second by rows, and split attention by heads; they report two all-reduces in the forward path and two in the backward path of a transformer layer ([Megatron-LM, §3](https://arxiv.org/html/1909.08053v4#S3)). Weights, gradients, optimiser state and much activation are divided across the GPUs. The cost is that partial sums must be combined inside every layer, on the critical path. Tensor parallelism is therefore usually kept within a machine, where links are fast; performance falls across nodes ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook); [Megatron-LM, §5.4](https://arxiv.org/html/2104.04473v5#S5.SS4)).

**Sequence parallelism** splits the activations that tensor parallelism leaves full, along the sequence, without splitting the weights again ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

**Context parallelism** splits the sequence itself. Each GPU takes a stretch of every sequence. Most operations are token by token, so a stretch is enough for them; attention is the exception, because a query in one stretch may need keys and values made in an earlier stretch. The GPUs exchange those values. One arrangement, **ring attention**, passes chunks of keys and values around a ring while each GPU computes attention on the chunk it already has, so transfer overlaps with arithmetic ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). After the backward pass the context group's gradients are summed. This cut becomes necessary at long context: V4.1 moves from 64K to 1M-token sequences partway through training ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)), and its compressed attention adds its own bookkeeping to the exchange ([chapter 20](20-splitting-the-model-across-gpus.md)).

**Expert parallelism** cuts a mixture-of-experts layer by its experts. A sparse model has many feed-forward networks in each layer, and a router sends each token to a few of them. Expert parallelism places different experts on different GPUs; each GPU runs the experts it holds for the tokens routed to them and sends the results back. This is not an all-reduce: the traffic is many different packets, gathered into an **all-to-all** ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). Only the MoE layers are sharded this way; attention and the other dense parts are replicated unless another cut applies. GShard trained a sparse model of over 600 billion parameters on 2,048 TPU v3 accelerators, with its MoE layers sharded across devices ([GShard, §2.1](https://arxiv.org/html/2006.16668v1#S2.SS1)). Switch Transformers routed each token to one expert and trained models of up to a trillion parameters with near-constant computation per token ([Switch Transformers, §2.1](https://arxiv.org/html/2101.03961v3#S2.SS1); [abstract](https://arxiv.org/abs/2101.03961)).

Expert parallelism is also why the gap between total and active parameters opens. V4.1 has one shared expert and 384 routed experts per layer, with six routed experts active for each token ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). The 552-billion backbone count includes all the experts; a token does arithmetic through only a few. Memory and communication follow the total, while arithmetic per token follows the active part.

### Pipeline cuts and micro-batches

Pipeline parallelism puts consecutive layers on different GPUs, called **stages**. A stage owns a run of layers and nothing else; with 40 layers and four stages, each could own ten. The batch is cut into **micro-batches**, which go through the stages in order. A stage can start the next micro-batch's forward pass while the previous one is handled by the next stage.

The state is divided by the number of stages, but activation memory is not divided in the same way. Each GPU holds its share of the layers and keeps activations for the micro-batches in flight. With *p* stages in an all-forward, all-backward schedule, all *m* micro-batches are in flight, so a stage holds *m* micro-batches' worth of activations for its *p* times smaller share of layers: *m* ÷ *p* of an unsplit model's activations. The 1F1B schedule bounds the micro-batches in flight to at most *p*; with *p* in flight and a *p* times smaller share of layers, a stage's activation memory is about the same total as an unsplit model's ([Megatron-LM, §2.2.1](https://arxiv.org/html/2104.04473v5#S2.SS2.SSS1); [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

Figure 6.2 draws a four-stage, eight-micro-batch 1F1B schedule. A forward pass takes one time unit and a backward pass two; grey cells are idle. The first stage works through four forward passes and waits while the backward wave travels back up the pipeline. The last stage waits for the first forward pass to arrive and again at the end while the final backward passes drain. These ramps are the **pipeline bubble**: the time when a stage has nothing useful to do.

![Figure 6.2. A 1F1B pipeline schedule for four stages and eight micro-batches, in time units where a forward pass is 1 unit and a backward pass is 2. Four rows, stage 0 to stage 3, start at time 0. Blue cells numbered 1 to 8 are forward passes; green cells numbered 1 to 8 are backward passes; grey hatched cells are idle. Every row has 9 idle units. Stage 0 waits 6 units after its fourth forward pass and 1 before each of its last three backward passes; stage 3 waits 3 at the start and 6 at the end. Ideal work is 8 × (1 + 2) = 24 units; elapsed time is 33; the bubble is 9 of 24, or 37.5% of ideal time, and useful work is 24 of 33, or 72.7% of elapsed time. A time axis runs from 0 to 33, and the sums are repeated in a panel below.](figures/06-2-pipeline-bubble.svg)

*Figure 6.2. A 1F1B schedule for four stages and eight micro-batches. The grey ramps are the pipeline bubble.*

The bubble is set by the ratio of stages to micro-batches. With *p* stages and *m* micro-batches, it is *p* − 1 forward passes and *p* − 1 backward passes against ideal work of *m* pairs: a fraction (*p* − 1)/*m* of the ideal time ([Megatron-LM, §2.2.1](https://arxiv.org/html/2104.04473v5#S2.SS2.SSS1)). For four stages and eight micro-batches that is 3/8, or 37.5%; since the bubble is added on top of the ideal, useful work is 24 of 33 units, 72.7% of elapsed time. More micro-batches shrink the bubble, but the step's token count is fixed: more micro-batches means smaller ones, and a micro-batch too small makes each matrix multiplication less efficient. Giving each GPU several non-adjacent chunks of layers divides the bubble by the number of chunks while adding that factor in communication ([Megatron-LM, §2.2.2](https://arxiv.org/html/2104.04473v5#S2.SS2.SSS2)).

Pipeline parallelism is attractive across machines because the only traffic is the activation at each cut, sent point to point once per micro-batch in each direction, far less than the per-layer all-reduces of tensor parallelism ([Megatron-LM, §5.4](https://arxiv.org/html/2104.04473v5#S5.SS4)). The price is the bubble and scheduling complexity. DeepSeek's pipeline schedules, which pair forwards and backwards to shorten idle time, are described in [chapter 20](20-splitting-the-model-across-gpus.md).

### ZeRO stages and the memory arithmetic

**ZeRO**, the Zero Redundancy Optimizer, starts from data parallelism and removes state that replicas needlessly duplicate. Instead of every replica holding all the optimiser state, gradients and weights, the replicas share the state out; each GPU keeps only its shard and gathers what it needs to compute ([ZeRO, §4.1](https://arxiv.org/html/1910.02054v3#S4.SS1)). The three stages are cumulative. **Stage 1** shares out the optimiser state. **Stage 2** adds the gradients. **Stage 3** adds the parameters themselves ([ZeRO, §5](https://arxiv.org/html/1910.02054v3#S5)).

Write Ψ for the number of parameters and *N*_d for the data-parallel degree. Without ZeRO each replica holds 16Ψ bytes. At stage 1 the 12Ψ bytes of optimiser state become 12Ψ/*N*_d, so each GPU holds 4Ψ + 12Ψ/*N*_d: the BF16 weights and gradients stay, and the optimiser state shrinks. At stage 2 the gradients are shared out too; each GPU still needs full weights for the forward pass, so the cost is 2Ψ + 14Ψ/*N*_d. At stage 3 the weights are partitioned as well, leaving 16Ψ/*N*_d, gathered layer by layer when needed ([ZeRO, §5.1](https://arxiv.org/html/1910.02054v3#S5.SS1), [§5.2](https://arxiv.org/html/1910.02054v3#S5.SS2), [§5.3](https://arxiv.org/html/1910.02054v3#S5.SS3)).

| Stage | What is shared out | Bytes per parameter on each GPU | Memory for 10 billion parameters, *N*_d = 64 |
|---|---|---|---|
| None | Nothing | 16 | 160 GB |
| Stage 1, P_os | Optimiser state | 4 + 12/*N*_d = 4.1875 | 41.875 GB |
| Stage 2, P_os+g | Optimiser state and gradients | 2 + 14/*N*_d = 2.21875 | 22.1875 GB |
| Stage 3, P_os+g+p | Optimiser state, gradients and parameters | 16/*N*_d = 0.25 | 2.5 GB |

*Calculated from the formulas in [ZeRO, §5](https://arxiv.org/html/1910.02054v3#S5), for a hypothetical dense model of 10 billion parameters trained in BF16 mixed precision with Adam and a 64-way data-parallel group. Activations, temporary buffers and fragmentation are excluded. The figures show the trend, not V4.1's actual training memory.*

Figure 6.3 puts the same example beside the components. The activation bar stays at 20 GB in every column because ZeRO shards model state and nothing else. Even at stage 3, the illustrative GPU holds 2.5 GB of state and 20 GB of activations. Stages 1 and 2 keep total communication close to plain data parallelism; stage 3 adds about 50% more traffic, since parameters are gathered for the forward pass and again for the backward pass ([ZeRO, §5.3](https://arxiv.org/html/1910.02054v3#S5.SS3); [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). Pipeline divides state by the number of stages and leaves activation much as it was; tensor divides state and much activation of each split matrix; context divides activation along the sequence.

![Figure 6.3. A stacked bar chart of memory per GPU for an illustrative 10-billion-parameter model in BF16 mixed-precision Adam, with 64 data-parallel replicas and 20 GB of activations per GPU. Five bars share a scale from 0 to 180 GB. No split and plain data parallel both total 180 GB: 20 GB of weights in blue, 20 GB of gradients in light blue, 120 GB of Adam state in orange and 20 GB of activations in green. ZeRO stage 1 totals 61.875 GB, with 1.875 GB of optimiser state left; stage 2 totals 42.1875 GB; stage 3 totals 22.5 GB, with 2.5 GB of state and the same 20 GB of activations. Four cards state what each cut divides: data parallel, the batch (no memory saved per GPU); pipeline, layers and state but not activations; tensor, matrix slices, state and much activation; context, the sequence and activation. Notes give 16 bytes per parameter, call activations illustrative, and exclude buffers.](figures/06-3-memory-per-gpu.svg)

*Figure 6.3. Where a GPU's training memory goes, for an illustrative 10-billion-parameter model with 64 data-parallel replicas. ZeRO shrinks model state but not activations.*

ZeRO's stages apply to the state, not to activation memory; they are combined with the other cuts, recomputation and smaller micro-batches. The names P_os, P_os+g and P_os+g+p are the paper's ([ZeRO, §5](https://arxiv.org/html/1910.02054v3#S5)). DeepSeek's optimiser mix changes the bytes: Muon keeps momentum, not Adam's variance, for the matrices it updates ([chapter 18](18-optimisers.md)). The shape of the table stays the same; the multipliers change.

### Collectives and overlap

The cuts rest on a small set of communication operations. A **collective** is an operation in which every GPU in a group takes part and ends with a result. A pipeline's point-to-point send is not a collective: one stage sends an activation to the next.

| Operation | What each GPU starts with | What it ends with | Where it appears |
|---|---|---|---|
| All-reduce | Its own full tensor | The sum of every GPU's tensor | Data-parallel gradients |
| Reduce-scatter | Its own full tensor | One reduced slice per GPU | ZeRO gradients |
| All-gather | One slice per GPU | Every slice | ZeRO parameters; context keys and values |
| All-to-all | A separate packet for every GPU | The packets addressed to it | Expert routing |
| Send and receive | An activation for the next stage | The same activation | Pipeline cuts |

*Standard distributed-training operations, described in the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and [ZeRO, §5](https://arxiv.org/html/1910.02054v3#S5).*

An all-reduce can be built from a reduce-scatter and an all-gather. In a ring all-reduce, each GPU divides its tensor into chunks and passes one chunk to its neighbour. Each chunk is added to the neighbour's copy as it goes round; after enough hops every GPU holds the fully reduced value for one chunk. Then the reduced chunks circulate again so that every GPU collects all of them. In the bandwidth-limited case each GPU sends and receives about twice the tensor's size, whatever the number of GPUs, while the number of hops grows with the group and adds latency ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

**Overlap** makes these operations affordable. Data-parallel all-reduces can start on each layer's gradients as the backward pass reaches them, with many small gradients grouped into a bucket for one large message. In ZeRO stage 3, the next layer's parameters can be all-gathered while the current layer computes. Ring attention fetches the next chunk while the current chunk's attention is computed. A pipeline has other micro-batches to run when one stage waits. These move the same traffic off the critical path ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

Overlap hides time; it does not remove bytes. If a layer has too little arithmetic to cover its communication, or the link is slow, the transfer shows up in the step time. Tensor-parallel all-reduces sit inside every layer, so they are harder to hide than the once-per-step gradient sum. This is behind the rule that tensor parallelism stays within a machine while pipeline and data parallelism can span machines ([Megatron-LM, §5.4](https://arxiv.org/html/2104.04473v5#S5.SS4); [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

### Recompute instead of store

The forward pass saves activations for the backward pass. **Activation recomputation**, also called checkpointing, gives some memory back by throwing activations away and working them out again. The forward pass keeps only the inputs to a few blocks; during the backward pass it takes the nearest saved input, runs the block's forward pass again, and uses the refreshed intermediates to compute gradients. The cost is extra arithmetic; the saving is memory ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)).

Checkpointing every layer is the simple version: keep one activation per layer boundary, and repeat one layer's forward pass per layer in the backward pass. That saves almost all within-layer activation memory and adds close to a full forward pass to the step; the playbook puts the time cost at up to 30 to 40% ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). Selective versions recompute less. FlashAttention recomputes its attention scores and stores only a few values, and V4's report describes a framework that marks individual tensors for recomputation instead of whole modules ([V4 report, §3.4.4](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS4)); [chapter 20](20-splitting-the-model-across-gpus.md) covers it.

The best number of checkpoints follows from their memory. For a stage of *l* layers, let *A*_input be the activation memory of one layer's input and *A*_intermediate the memory of the intermediates a layer would otherwise keep. With *c* checkpoints the memory is *c*·*A*_input + (*l*/*c*)·*A*_intermediate, least when *c* = √(*l*·*A*_intermediate/*A*_input). Megatron-LM's authors found checkpointing every one or two layers usually close to optimal ([Megatron-LM, §3.5](https://arxiv.org/html/2104.04473v5#S3.SS5)). The formula leaves out the rising cost of the extra compute.

Recomputation changes the arithmetic a step performs without changing the model's mathematics. The usual estimate of training cost, 6*ND* for *N* parameters and *D* tokens, counts useful forward and backward arithmetic; recomputation adds hardware operations on top. That is why throughput can be reported as model FLOPs utilisation, which ignores recomputation, or hardware FLOPs utilisation, which includes it ([Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)). For long context, the memory freed is often worth the extra passes.

### Scaling laws and the token budget

Fitting a step into memory is half of planning a run. The other half is choosing how many parameters to train and on how many tokens. Empirical **scaling laws** describe how loss falls as either grows. Kaplan et al. found a power-law fall in loss with parameter count, dataset size and compute, and concluded that larger models are more sample-efficient. For a fixed compute budget, their fit gave model size growing as *C*⁰·⁷³ and data as *C*⁰·²⁷ ([Kaplan et al., §1.1](https://arxiv.org/html/2001.08361v1#S1.SS1), [§6](https://arxiv.org/html/2001.08361v1#S6)).

Chinchilla revisited the allocation with more than 400 models from 70 million to over 16 billion parameters, trained on 5 billion to 500 billion tokens. Three fits agreed that parameters and tokens should grow in roughly equal proportion: the exponents in its Table 2 lie between 0.46 and 0.54 ([Chinchilla, abstract](https://arxiv.org/abs/2203.15556), [Table 2](https://arxiv.org/html/2203.15556v1#S3.T2)). The model that tested the prediction, Chinchilla, had 70 billion parameters and 1.4 trillion tokens: 20 tokens per parameter. It matched Gopher's compute and did better on most evaluations ([Chinchilla, Table 1](https://arxiv.org/html/2203.15556v1#S1.T1), [§4](https://arxiv.org/html/2203.15556v1#S4)). The projections in Table 3 keep the ratio near 20: its 1-billion entry pairs 20.2 billion tokens, and its 520-billion entry pairs 11.0 trillion ([Chinchilla, Table 3](https://arxiv.org/html/2203.15556v1#S3.T3)).

The 20-tokens-per-parameter rule is a rule of thumb, not a law of nature. Chinchilla's fit covered dense Transformers of 70 million to 16 billion parameters, trained for less than one epoch. It tested large scale with only two runs, Chinchilla and Gopher, assumed a power-law frontier, and noted concavity that could mean it overestimates the best model size ([Chinchilla, §5](https://arxiv.org/html/2203.15556v1#S5)). It targets pre-training loss for fixed compute, not inference cost or downstream use. Later work has left the frontier deliberately: Llama 3's authors trained their smaller models much longer than compute-optimal for better models at the same inference budget, and trained their 405-billion-parameter flagship on 15.6 trillion tokens, 38.5 per parameter (calculated, [Llama 3, §1](https://arxiv.org/html/2407.21783v3#S1)).

Against that background, the check on V4.1 looks simple. It reports 45 trillion training tokens ([V4.1 report, abstract](https://arxiv.org/abs/2609.19969)) and a 552-billion-parameter backbone ([§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). Twenty tokens per parameter would give 20 × 552 billion = 11.04 trillion tokens, so the run is 45 ÷ 11.04 = 4.08 times that (calculated). Read the other way, 45 trillion ÷ 552 billion = 81.5 tokens per backbone parameter (calculated).

It is not a dense model, and the rule does not deliver a verdict. V4.1 is a mixture of experts: each layer has one shared expert and 384 routed experts, and each token uses six of the routed experts. The report puts the activated parameters at about 8 billion in prefill and 16 billion in decode ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). The 552 billion count is what the model must store and train; the 8 or 16 billion is what a token's arithmetic passes through. Read against the active count, the run uses thousands of tokens per active parameter; the reader's check works out the ratios. But the active count is not the *N* of Chinchilla's fit either: it is not a count of dense parameters, it changes between reading and writing, and routing sets how many experts each token sees. No dense fit establishes a token budget for that arrangement; the report says a scaling ladder over parameters and data guided its runs but publishes neither budgets nor results ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). The 4.08× is a fact about a naive dense comparison, not a finding that 45 trillion is wrong.

DeepSeek-V3 shows how far the two counts can separate: 671 billion total parameters, 37 billion activated per token, 14.8 trillion training tokens ([DeepSeek-V3, abstract](https://arxiv.org/abs/2412.19437)). The dense rule would call that 22 tokens per total parameter, close to 20, but 400 per active parameter. V4.1 also trains on multimodal data and sequences of up to a million tokens, and the report cites input-heavy workloads as the motivation for its design with few activated parameters ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)). An architecture built around many stored experts and few active ones changes the terms of the trade-off, but does not turn this into an arithmetic test to pass or fail.

The accounting can be collected in one place. Ψ is the number of parameters, *N*_d the data-parallel degree, *p* the number of pipeline stages, *m* the number of micro-batches, *t*_f and *t*_b the times for one micro-batch's forward and backward passes on a stage, *l* the number of layers in a stage, *A*_input and *A*_intermediate activation memory sizes, and *c* the number of checkpoints.

```text
Model state (BF16 mixed precision, Adam):
  weights 2Ψ + gradients 2Ψ + master 4Ψ + momentum 4Ψ + variance 4Ψ = 16Ψ bytes

ZeRO, N_d data-parallel replicas:
  stage 1  4Ψ + 12Ψ/N_d
  stage 2  2Ψ + 14Ψ/N_d
  stage 3  16Ψ/N_d

Pipeline, p stages and m micro-batches:
  bubble / ideal = (p - 1)/m
  ideal = m(t_f + t_b),   elapsed = (m + p - 1)(t_f + t_b)

Recompute, l layers and c checkpoints:
  memory = c·A_input + (l/c)·A_intermediate
  least at c = sqrt(l·A_intermediate / A_input)

Token budget:
  tokens per parameter = D/N
  20 × 552B = 11.04T;   45T / 11.04T = 4.08
  45T / 552B = 81.5;   45T / 16B = 2,812.5
```

The block is a summary, not a memory plan. It leaves out activations from the state formulas, temporary buffers and fragmentation, the time cost of recomputation, network time that overlap may or may not hide, and variation between stages. Its 45T / 16B comparison is with a dense rule, not a definition of model size.

## The reader's check

Test Chinchilla's rule against V4.1's run. Work out the tokens 20 per parameter would give the 552-billion backbone, how many times 45 trillion exceeds it, and the tokens per parameter on the total and active counts.

You need:

- V4.1's pre-training corpus: 45 trillion tokens ([abstract](https://arxiv.org/abs/2609.19969)).
- V4.1's backbone: 552 billion parameters ([§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)).
- V4.1's activated parameters: about 8 billion in prefill, 16 billion in decode ([§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).
- Chinchilla's rough frontier: 20 tokens per parameter for dense Transformers ([§4](https://arxiv.org/html/2203.15556v1#S4)).

Try it before reading on.

| Comparison | Working | Result |
|---|---|---|
| Dense rule for the backbone | 20 × 552B | 11.04T tokens |
| Run against that rule | 45T ÷ 11.04T | **4.08×** |
| Tokens per backbone parameter | 45T ÷ 552B | 81.5 |
| Tokens per active parameter, decode | 45T ÷ 16B | 2,812.5 |
| Tokens per active parameter, prefill | 45T ÷ 8B | 5,625 |
| Dense rule for 16B active | 20 × 16B | 0.32T tokens |

*Calculated from the reported values above. The ratios are rounded; 4.08× is 45 ÷ 11.04 = 4.076 rounded to three significant figures.*

The backbone comparison gives 11.04 trillion tokens as the dense rule's budget and 4.08 times that for the actual run (calculated); the run uses 81.5 tokens per backbone parameter, about four times 20. Against the active counts, 45 trillion is 2,812.5 tokens per parameter at decode (140.6 times the 0.32 trillion that 20 per active parameter would allow) and 5,625 at prefill (281.25 times 0.16 trillion) (calculated). The inputs are reported; none of the divisions is.

The arithmetic is exact and the interpretation is not. Chinchilla's rule says a dense 552-billion-parameter Transformer would be compute-optimal at about 11 trillion tokens. V4.1 is sparse: six of 384 routed experts plus one shared expert are active in each layer, so a token's arithmetic passes through 8 or 16 billion parameters while all 552 billion must be stored and trained ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). The 4.08× marks how far the run lies beyond the naive dense frontier; it does not show that the run used too many or too few tokens. Its scaling-ladder results are not published ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)).

**A second check.** A pipeline has four stages and eight micro-batches. With equal forward and backward times, find the bubble's fraction of ideal time and the share of elapsed time that is useful work. Then take the illustrative 10-billion-parameter model in Figure 6.3, with 16 bytes of state per parameter and a 64-way data-parallel group, and find the model-state memory per GPU at ZeRO stages 1, 2 and 3.

The bubble is (*p* − 1)/*m* = 3/8 = 37.5% of ideal computation time. Elapsed time is ideal plus bubble, 11/8 of ideal, so useful work is 8/11 = 72.7% of elapsed time. The state is 16 × 10 billion = 160 GB before ZeRO. At *N*_d = 64: stage 1 is 4 × 10 + 12 × 10 ÷ 64 = 40 + 1.875 = 41.875 GB; stage 2 is 2 × 10 + 14 × 10 ÷ 64 = 20 + 2.1875 = 22.1875 GB; stage 3 is 16 × 10 ÷ 64 = 2.5 GB (all calculated). Both exclude activations; adding the illustrative 20 GB gives 61.875, 42.1875 and 22.5 GB.

## What this chapter leaves out

- **The real cluster and the real split.** No GPU count, memory per GPU, network, wall-clock time or power figure for V4.1 is used here; DeepSeek does not publish them. The arithmetic describes the size of the problem, not a measured step. [Chapter 20](20-splitting-the-model-across-gpus.md) takes up the reported split and the nearest open recipes; [chapter 21](21-the-pre-training-run.md) follows the run.
- **One optimiser and one precision.** The 16-byte accounting assumes BF16 mixed precision with Adam, with FP32 master weights, momentum and variance. V4.1 uses Muon for matrix parameters and other rules elsewhere ([chapter 18](18-optimisers.md)), and its training formats and optimiser state are not fully disclosed. The 10-billion-parameter example is illustrative; it is not V4.1's memory budget.
- **Idealised pipelines and memory.** The bubble formula assumes every stage takes the same time and ignores communication, warm-up and variation between steps. The memory formulas leave out temporary buffers, fragmentation, kernel workspaces and the extra time that recomputation costs.
- **No verdict on the token budget.** The 20-to-1 rule comes from dense Transformers and does not cover routed experts, multimodal tokens or a CED architecture with long-context training. The report describes a scaling ladder but publishes neither its settings nor its results, so this chapter cannot say why 45 trillion was chosen.
- **Routing and load balance.** This chapter treats expert parallelism as one cut. How tokens choose experts, how balance is maintained and what happens when an expert fills belong to [chapter 12](12-experts.md) and [chapter 20](20-splitting-the-model-across-gpus.md).

## Next

Part I ends here. A model's state, its activations and its cuts now have a budget. The next question is smaller and sharper: why does a long session need so much stored state at all? [Chapter 7](07-smaller-entries.md) begins Part II by following one entry for one token, from multi-query attention to MLA.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), abstract, §1, §2.1, §4.1, §4.2.1, §4.2.2 | 552B backbone, 8B and 16B active, 384 routed experts with 6 active, 45T tokens, 1M sequences, scaling ladder | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.4, §3.4.4 | V4 training framework and fine-grained activation recomputation | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), abstract | 671B total and 37B active parameters, 14.8T tokens | `deepseek2024v3` |
| [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Memory accounting, parallelism, ZeRO, recomputation, overlap, collectives | `tazi2025ultrascale` |
| [Chinchilla](https://arxiv.org/abs/2203.15556), abstract, §1, §3.1 to §3.4, §4, §5, Tables 1 to 3 | 20 tokens per parameter, 400 models, equal scaling, limitations | `hoffmann2022chinchilla` |
| [Kaplan et al.](https://arxiv.org/abs/2001.08361), §1.1, §6 | Power-law scaling; parameter-first compute allocation | `kaplan2020scaling` |
| [Megatron-LM: tensor parallelism](https://arxiv.org/abs/1909.08053), abstract, §3, §5.1 | Intra-layer matrix split; two all-reduces per layer; 8.3B on 512 GPUs; eight-way tensor and 64-way data arrangement | `shoeybi2019megatron` |
| [Megatron-LM: pipeline parallelism](https://arxiv.org/abs/2104.04473), §1, §2.1, §2.2, §3.3, §3.5, §5.4 | Data and pipeline parallelism, 1F1B, bubble formula, interleaving, checkpoint count, tensor versus pipeline | `narayanan2021megatron` |
| [ZeRO](https://arxiv.org/abs/1910.02054), §3, §4.1, §5, §5.1 to §5.3 | 16 bytes per parameter, stage formulas, communication cost | `rajbhandari2019zero` |
| [GShard](https://arxiv.org/abs/2006.16668), abstract, §2.1, §2.2 | Experts sharded across devices; 600B model on 2,048 TPU v3 accelerators | `lepikhin2020gshard` |
| [Switch Transformers](https://arxiv.org/abs/2101.03961), abstract, §2.1 | One-expert routing; sparse computation; trillion-parameter models | `fedus2021switch` |
| [Llama 3](https://arxiv.org/abs/2407.21783), §1 | Training smaller models beyond compute-optimal; 405B on 15.6T tokens | `grattafiori2024llama3` |
