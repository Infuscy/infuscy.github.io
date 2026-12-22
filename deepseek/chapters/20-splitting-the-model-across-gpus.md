# 20. Splitting the model across GPUs

*Part IV, Pre-training. First draft, 20 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 19](19-kernels.md) followed each step of training down to the kernels that run it on a GPU. But DeepSeek-V4.1-Flash-1214 is far too large for one GPU. Its 763 billion parameters fill 510 GB even in the compact formats of the released files ([chapter 16](16-the-whole-model.md)), and training needs several times that. So the model is split across many GPUs, each holding a part and passing its results to the others. This chapter recaps the usual ways to split a model, then takes the parts of V4.1 that need something else. DeepSeek's training code isn't public, so NVIDIA's port stands in as the nearest open version.

**New to this?** Read [chapter 6](06-training-on-many-machines.md) first. It explains in more depth why a model has to be split, and the five ways to do it.

**Already know how a model is split across GPUs?** Skip to [Muon needs whole matrices](#muon-needs-whole-matrices), then go to [the blueprint page](#the-blueprint-page).

## The problem

Three things rule out training V4.1-Flash on one GPU, and the third makes the usual answers harder to apply:

- **The training state is too large.** Each parameter needs its weight, its gradient and the optimiser's running averages. NVIDIA's recipe for fine-tuning V4.1-Flash keeps 10 bytes for each parameter it trains, about 117 GB on each of 64 GPUs ([NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash)). [The reader's check](#the-readers-check) works it out.
- **The sequences are long.** V4.1 trains on sequences of up to a million tokens ([V4.1 report, §3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)). For one such sequence, mHC's four copies of 5,120 numbers per token take 43 GB in BF16 at every layer (calculated).
- **Some parts don't split the usual way.** V4 already trained with Muon, which works on whole matrices, and with mHC's four copies ([chapter 18](18-optimisers.md), [chapter 13](13-the-residual-stream.md)). V4.1 adds layers that share a cache, 196.6 billion parameters of Engram tables in just two layers, and a vision encoder ([chapter 10](10-fewer-layers-that-store.md), [chapter 14](14-engram.md), [chapter 15](15-images.md)).

What does DeepSeek say? It described V3's arrangement in detail, and V4's training framework is built on it ([V4 report, §3.4](https://arxiv.org/html/2606.19348v1#S3.SS4)). The V4.1 report describes how each new part is trained across GPUs ([V4.1 report, §3.1](https://arxiv.org/html/2609.19969v1#S3.SS1)). But it gives no sizes and names no hardware. DeepSeek's changelog says only that V4.1-Flash was "jointly trained on NVIDIA and Ascend 950DT GPUs" ([Change Log](https://api-docs.deepseek.com/updates/)). The nearest open code is NVIDIA's port of V4.1 to its Megatron-LM framework, an open pull request ([Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)).

## How it works

The first two subsections recall the ways to split a model, and how DeepSeek combined them for V3. The next six take the parts that need something else, one at a time: Muon's whole matrices, mHC's four copies, layers that share a cache, long sequences, Engram's tables and the vision encoder. The last one describes NVIDIA's open version.

### Five ways to split

Large runs combine several ways of splitting a model. Each lets a GPU hold less, and each adds its own traffic between GPUs.

- **Data parallelism.** Each GPU, or group of GPUs, holds a whole **replica** of the model and trains on its own share of the batch. After the backward pass the replicas add up their gradients, so that all of them take the same step.
- **Pipeline parallelism.** Runs of consecutive layers go to different GPUs, called **stages**. The batch is cut into **micro-batches** that pass from stage to stage. A stage idles while the first micro-batches fill the pipeline and the last ones drain it. These idle stretches are called **bubbles**.
- **Expert parallelism.** Each GPU holds some of each layer's experts. Every token's numbers travel to the GPUs that hold its experts, and the results travel back ([chapter 19](19-kernels.md)).
- **Context parallelism.** Each GPU holds a contiguous stretch of every sequence. Attention reads entries made from earlier tokens, so some of them have to come from other GPUs.
- **Tensor parallelism.** Each matrix is split across GPUs, which exchange partial results inside every layer ([Megatron-LM](https://arxiv.org/abs/1909.08053)).

With data parallelism alone, every replica would keep the same state. **ZeRO** removes that waste ([ZeRO, §1](https://arxiv.org/html/1910.02054v3#S1)). Its first stage shares out the optimiser's state among the replicas, its second the gradients and its third the parameters. With Adam in mixed precision, the first stage brings that memory down to about a quarter, and the second to about an eighth, without adding traffic. The third divides it by the number of replicas, for 50% more traffic.

Megatron-LM's authors showed how to combine data, pipeline and tensor parallelism across thousands of GPUs. Their interleaved pipeline schedule raised throughput by 10% or more ([Narayanan et al.](https://arxiv.org/abs/2104.04473)).

| Way | Each GPU holds | What travels | V3 | Megatron's V4.1 recipe |
|---|---|---|---|---|
| Data | A share of the batch | Gradients, once a step | ZeRO's first stage | 8 replicas, with the optimiser's state shared out |
| Pipeline | A run of layers | Activations at each cut, for every micro-batch | 16 stages | 1 stage |
| Expert | Some of each layer's experts | Tokens to their experts and back, in every layer | 64 GPUs on 8 machines | 64 GPUs |
| Context | A stretch of each sequence | Attention entries made on other GPUs | Not mentioned | 16 GPUs |
| Tensor | A slice of each matrix | Partial results, in every layer | Not used | Not used |

*V3's column is reported, in V3 §3.2. Megatron's column is NVIDIA's choice, from its recipe for 128 GB300 GPUs ([recipe](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/mxfp8_THD64K_128GPU_TP1PP1EP64CP16.yaml#L332-L337)), where 8 replicas of the dense layers, on 16 GPUs each, make the 128 (calculated).*

### V3's arrangement

V3 trained on 2,048 NVIDIA H800 GPUs, 8 to a machine ([V3 report, §3.1](https://arxiv.org/html/2412.19437v2#S3.SS1)). Inside a machine, the GPUs share NVLink at 160 GB/s. Machines talk over InfiniBand at 50 GB/s ([§3.2.2](https://arxiv.org/html/2412.19437v2#S3.SS2.SSS2)). DeepSeek's own framework, **HAI-LLM**, split the model into 16 pipeline stages. It spread each layer's experts over 64 GPUs on 8 machines, and shared out the optimiser's state with ZeRO's first stage ([§3.2](https://arxiv.org/html/2412.19437v2#S3.SS2)). It saved enough memory elsewhere to do without tensor parallelism.

Sending tokens to experts on other machines took about as long as the arithmetic itself ([§3.2.1](https://arxiv.org/html/2412.19437v2#S3.SS2.SSS1)). V3 made that affordable in two ways:

- **A new schedule.** V3's pipeline schedule, **DualPipe**, feeds micro-batches in from both ends of the pipeline at once. Each GPU pairs one micro-batch's forward pass with another's backward pass. So the traffic of each hides behind the arithmetic of the other.
- **A limit.** Each token went to at most 4 machines, which bounded the slow traffic between them ([§3.2.2](https://arxiv.org/html/2412.19437v2#S3.SS2.SSS2)). V4 removed that limit ([chapter 12](12-experts.md)).

DualPipe also leaves shorter bubbles than **1F1B**, the common schedule in which each stage alternates one forward and one backward pass ([DualPipe](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md?plain=1#L26-L36)). The price is twice the parameters on each GPU. V3 judged that a small cost, because its experts were spread over so many GPUs ([§3.2.1](https://arxiv.org/html/2412.19437v2#S3.SS2.SSS1)). V4 kept DualPipe and adjusted it for mHC ([V4 report, §3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2)).

### Muon needs whole matrices

ZeRO was designed for optimisers like AdamW, which update each number on its own. So a matrix can be cut anywhere, and its pieces updated on different GPUs. Muon doesn't allow that. Its update orthogonalises the whole gradient matrix with Newton-Schulz iterations ([chapter 18](18-optimisers.md)), so one GPU must hold all of a matrix ([V4 report, §3.4.1](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS1)). V4 shares out whole matrices instead, in two ways:

- **Dense parameters.** Only a capped number of GPUs share them. A **knapsack algorithm** assigns whole matrices to those GPUs, so that each carries about the same load. Each GPU's bucket is padded to the size of the largest. That keeps the **reduce-scatter** regular, the step that sums the gradients and hands each GPU its share. With at most five matrices on each GPU, the padding typically costs under 10% more memory. Beyond the cap, the extra data-parallel groups compute the same updates again, spending arithmetic to save memory.
- **Experts.** Each expert is optimised on its own. The down matrices of all experts in all layers are laid end to end, then the up matrices, then the gate matrices. The whole is padded so that it divides evenly with no matrix cut in two. There are so many experts that no cap is needed, and the padding is negligible.

On each GPU, neighbouring matrices of the same shape are merged, so that their Newton-Schulz iterations run as one batch. Those iterations stay stable in BF16. So the experts' gradients are rounded to BF16, stochastically, before they're summed across replicas. That halves their traffic. To avoid adding in low precision, the sum doesn't use the usual tree or ring. An all-to-all hands each GPU the pieces it owns, and each GPU adds them in FP32.

Which GPU gets which matrix? Megatron-LM's port uses a greedy rule for the knapsack ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/optimizer/layer_wise_optimizer.py#L251-L272)). It sorts the matrices by the estimated cost of their Newton-Schulz iterations, largest first, and gives each to the GPU with the least work so far. Then it pads every GPU's share to the size of the largest.

Take five matrices of 42, 34, 12, 12 and 12 million numbers on two GPUs, with size standing in for cost. They split as 42 and 12 against 34, 12 and 12. The first GPU holds 54 million and the second 58. So the first is padded by 4 million, 3.6% of the 112 million (calculated).

### Four copies at every cut

mHC keeps four copies of each token's 5,120 numbers ([chapter 13](13-the-residual-stream.md)). Wherever the model is cut between pipeline stages, all four must cross. That's 20,480 numbers per token instead of 5,120, or 40,960 bytes in BF16 (calculated). The copies also add to the activations kept for the backward pass. [Chapter 13](13-the-residual-stream.md) described V4's answers, which held mHC's cost to 6.7% of the time of a pipeline stage ([V4 report, §3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2)).

One of those answers is **recomputation**. Most states between layers, and all normalised inputs, are worked out again in the backward pass instead of being kept.

V4 built a finer tool for choosing what to recompute ([§3.4.4](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS4)). Usually, a whole module either keeps its outputs or recomputes them. V4's framework lets a developer mark single tensors instead. It traces the whole computation with TorchFX and finds the smallest part of the graph that rebuilds each marked tensor. It runs that part just before the gradient that needs it. The marked tensor's memory is freed, and the rebuilt tensor takes over the same storage, so nothing is copied.

V4.1's Single-Pass mHC adds a small item at each cut. Each sublayer uses input weights worked out by the sublayer before it. So the first sublayer after a cut needs the 4 weights made before the cut, in FP32: 16 bytes per token. Megatron's port sends exactly these, the copies as one tensor 20,480 numbers wide and the 4 weights beside it ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/state.py#L243-L249), [code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/state.py#L104-L119)).

### Layers that share a cache

In V4, every layer built its own cache, so no attention state had to cross a cut. In V4.1, a Full layer builds a store and index keys that later layers borrow. A Reindex layer borrows the keys to make its own choice, and a Reuse layer borrows the latest choice ([chapter 10](10-fewer-layers-that-store.md)). Wherever a cut falls between a layer and the layer it borrows from, the borrowed state must cross. V4.1 handles this with three designs ([V4.1 report, §3.1.2](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS2)):

- **Shadow indexers.** Every stage that needs a shared indexer gets a light replica that can run. A single owner keeps the shared parameters, optimises them and saves them in checkpoints. The replicas' parameters are synchronised and their gradients summed, so that all of them stay equal.
- **Payload extensions.** When a source and its consumer sit on different stages, the borrowed state rides with the copies on the existing point-to-point path. That includes both tensors to compute with and the integer choices. It's divided among the context-parallel GPUs, so that none of it is duplicated, and its gradients flow back.
- **Shared state by micro-batch.** Several micro-batches are in flight at once, each with its own shared state. A runtime tracks each one through the forward pass, recomputation and the backward pass, and frees it once its last consumer is done. It also tells each layer where its sources are, so that attention doesn't depend on the layout of the pipeline.

The report adds light changes to the optimiser, checkpointing, warm-up and graph tracing, without details. What does a shadow indexer hold? The report doesn't say which parameters, but the released weights give a hint. Only the 4 layers that build a store have the weights that make index keys. The Reindex layers have only their own index queries and head weights ([chapter 10](10-fewer-layers-that-store.md)).

Megatron-LM's port has no shadow indexers. It sends across each cut whatever a later layer still needs, by a rule that looks ahead from the cut ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/state.py#L62-L82)). Each layer's sources are the nearest ones at or below it ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/transformer/experimental_attention_variant/csa2.py#L397-L404)). For every long-range layer after the cut:

1. If the layer that built its store lies before the cut, the store crosses.
2. If, in addition, the layer is a Reindex layer, the index keys cross too.
3. If the layer whose choice it reuses lies before the cut, that choice crosses.
4. If the layer is a Reindex layer and layer 20, which picks the candidate pool, lies before the cut, the pool crosses.

Up to the last Engram layer, the token numbers cross as well, because Engram hashes them. Gradients flow back through the store, and through the index keys when the indexer has its own loss. The integer choices and pools never carry gradients ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/state.py#L131-L153)).

Figure 20.1 applies the rule to an illustrative split into four stages of 10 layers. After layer 9, layer 8's store and choice cross, with the token numbers for Engram's layer 14: 43,544 bytes per token. After layer 19, only the copies and their weights cross, 40,976 bytes, because layer 20 builds a new store. After layer 29, layer 20's store, keys and pool cross with layer 28's choice, 52,500 bytes (calculated).

![Figure 20.1. The 40 layers of DeepSeek-V4.1-Flash-1214 in an illustrative split into four stages of 10 layers, cut after layers 9, 19 and 29. Layers 0 and 1 keep only a window, layers 2, 8, 14 and 20 are Full, layers 24, 28, 32 and 36 are Reindex and the rest are Reuse, with Engram at layers 1 and 14. Under the layers, a bar for each of the 39 places a cut could fall shows the bytes per token that cross it on top of the copies and input weights: none or almost none after layers 0, 1, 7, 13 and 19, 2,560 or 2,568 after the encoder's other layers, 9,476 to 11,524 after layers 20 to 35, and 3,072 after layers 36 to 38. At the bottom, what crosses each of the three cuts. After layer 9: the 4 copies, the 4 input weights, the token number, layer 8's store and layer 8's choice, 43,544 bytes. After layer 19: the copies and the input weights, 40,976 bytes. After layer 29: the copies, the input weights, layer 20's store, index keys and candidate pool, and layer 28's choice, 52,500 bytes. Floating-point items send gradients back, integers don't.](figures/20-1-cuts.svg)

*Figure 20.1. What crosses each cut between pipeline stages, in an illustrative split. DeepSeek's own split isn't public.*

Where is it cheap to cut? Just before a Full layer, at layers 2, 8, 14 and 20, nothing borrowed is still needed. The decoder has no such place after layer 20. Every cut from just after layer 20 to just before layer 36 carries at least 50,452 bytes per token. That's 23% more than the cut before layer 20 (calculated).

These sizes assume that the borrowed store is divided among the context-parallel GPUs, as V4.1 describes. Megatron's port does this only with an option that is off by default ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/config.py#L108-L113)). Without it, every context-parallel GPU sends the whole store. With it, the store is cut into shards after its last consumer on a stage, and gathered again by its first consumer on the next ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/transformer/experimental_attention_variant/csa_utils/csa2_shared_state.py#L101-L107)).

### Splitting long sequences

With context parallelism, each GPU holds a contiguous stretch of s tokens. V4's compressed attention made two problems for it ([V4 report, §3.4.3](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS3)):

- **Uneven counts.** Training sequences are packed from several documents, each compressed on its own in groups of m tokens. Any leftover tokens at a document's end are dropped. So the number of entries varies from GPU to GPU, and is usually below s/m.
- **Split groups.** A group can straddle two GPUs.

V4 solves both in two stages, which Figure 20.2 shows with small numbers. First, each GPU sends its last m uncompressed entries to the next GPU. That GPU compresses them with its own s tokens into a fixed s/m + 1 slots, some of them padding. That's the most whole groups that s + m tokens can hold (calculated).

Second, an all-gather gives every GPU every slot. A merged select-and-pad step then packs the real entries into `cp_size` × s/m slots, where `cp_size` is the number of GPUs. All the padding goes to the end.

Which entries may each query see? For HCA and for the indexer, that follows from fixed rules. For CSA's sparse attention, the indexer's choice lists them.

![Figure 20.2. Three GPUs hold 8 tokens each of a packed sequence made of three documents, of 7, 9 and 8 tokens. Each document is compressed on its own in pairs, so tokens 6 and 15 are dropped as leftovers, and the pair of tokens 7 and 8 straddles the first two GPUs. In stage 1, each GPU receives the last 2 tokens of the GPU before it, and each makes a fixed 5 slots, holding 3, 4 and 4 entries and the rest padding. In stage 2, an all-gather gives every GPU all 15 slots, and select-and-pad keeps the 11 entries in order in 12 slots, with the padding at the end.](figures/20-2-context.svg)

*Figure 20.2. V4's two stages of context parallelism for compressed attention, with small illustrative numbers.*

V4.1 changes the numbers. Its encoder's long-range layers compress groups of 2, and groups no longer overlap as they did in V4's CSA ([chapter 8](08-fewer-entries.md)). Its decoder's layers keep one entry per token, so a decoder entry never straddles two GPUs. But every layer also reads a window of the last 128 tokens, which may lie on the GPU before.

Megatron's port covers both needs at once. It sends each GPU the last 128 rows of hidden states from its neighbour, the larger of the window and the span of one group ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/transformer/experimental_attention_variant/csa_utils/cp_utils.py#L381-L408)).

Long sequences also shift the balance between the ways of splitting. V4 had grown its sequences in steps, from 4K through 16K and 64K to a million tokens ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). V4.1 kept its batch at 100.6 million tokens while its sequences grew from 64K to a million, at 34 trillion tokens into the run ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

Taking 64K as 65,536, that's about 1,535 sequences a step at first, and about 96 at a million (calculated). If the GPUs and the tokens on each stay the same, each sequence then has to be spread over 16 times as many GPUs (calculated).

### Dividing the Engram tables

Engram's two tables hold 196.6 billion parameters, 202.8 GB in FP8 with their scales ([chapter 14](14-engram.md)). V4.1 splits them by rows across dedicated groups of GPUs, whose size it calls the **engram parallel size** ([V4.1 report, §3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)). The size of the group trades memory on each GPU against how many GPUs each lookup has to reach. Each group holds one replica of the tables. The optimiser's state for each piece is shared out again, among the GPUs that hold replicas of that piece.

The rows a token needs depend only on the tokens, so they can be fetched early ([chapter 14](14-engram.md)). Before a pipeline stage starts on the step's micro-batches, it starts fetching the rows for its whole local batch. In the backward pass, the rows' gradients are held until the rest of the model has finished. Then they're sent to the GPUs that own the rows. Both transfers overlap with the vision encoder's work, as Figure 20.3 shows below.

Rows travel in FP8 with their scales, which go straight into the next multiplication. Sinkhorn balancing divides the rows and columns 11 times in each update. It keeps one scale for each row and column instead of rewriting the whole table every time. One kernel normalises the rows while summing the columns ([chapter 18](18-optimisers.md)).

How much travels? Each token reads 24 rows from each table, 8 heads times 3 run lengths, of 256 numbers each ([chapter 14](14-engram.md)). For both tables, that comes to 12,288 numbers per token. In FP8, with one scale for every 32 numbers, that's 12,672 bytes, before repeated rows in a batch are merged (calculated).

Megatron's recipe shards both tables over all 128 of its GPUs, independently of the 64-way split of the experts. Early fetches and late gradients are switched on ([config](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/engram_config.json#L16-L20)). Each GPU then holds 1.54 billion of the tables' parameters (calculated). The early fetch merges repeated requests in each batch ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L79-L80)). The late gradients reach the rows' owners before the replicas are summed ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L98-L99)).

The number of shards must divide the number of GPUs that hold replicas of a stage. The factor left over is the number of replicas of each table ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L64-L66)). The README also advises keeping each shard group inside one NVLink domain ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L138-L145)).

The port has a static backend too, which the recipe doesn't use. It sends fixed blocks instead ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L117-L121)), about (shards + 23)/24 times the rows requested: 1.29 times for 8 shards and 3.6 for 64.

NVIDIA's fine-tuning recipe gives each table's rows to owners among the same 64 GPUs. It never gathers a whole table, and returns each row's gradient to its owner ([NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash)). With context parallelism, Engram gathers only the integer token history that its hashes need, then looks up the local tokens.

### The vision encoder's own turn

With a pipeline, the vision encoder would sit on the first stage, next to the embedding. Kimi K2.5's report explains the trouble. Pictures vary in number and size, so that stage's work and memory swing from batch to batch. The usual fix, a custom layout with fewer layers on that stage, rules out reusing the layout tuned for text ([Kimi K2.5, §4.5.1](https://arxiv.org/html/2602.02276v2#S4.SS5.SSS1)).

V4.1 follows recent systems that keep the encoder apart ([V4.1 report, §3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)). Its encoder, 411.8 million parameters ([chapter 15](15-images.md)), is replicated outside the language model's parameters. Each step then runs in three phases:

1. The encoder's forward pass, with the pictures' work balanced across GPUs.
2. The language model's forward and backward passes, in the layout of text-only training.
3. The encoder's backward pass, with the pictures' work balanced again.

Figure 20.3 shows how V4.1 fills the phases. Engram's rows are fetched during the first, and its gradients sent back during the last ([§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)).

![Figure 20.3. Two timelines, not to scale. At the top, one training step in three phases. In the first, the GPUs run the vision encoder's forward pass while the network fetches Engram's rows for the whole batch. In the second, they run the language model's forward and backward passes over all the micro-batches, with the traffic between GPUs hidden behind the arithmetic. In the third, they run the encoder's backward pass while Engram's gradients return to the GPUs that own the rows. At the bottom, the encoder's contrastive stage: the pictures' forward pass, the text's forward pass while the picture features are all-gathered, the text's gradient, the text's backward pass while the text features are all-gathered, the pictures' gradient and their backward pass.](figures/20-3-step.svg)

*Figure 20.3. One training step in three phases, and the encoder's contrastive stage, as V4.1's report describes them.*

Does keeping the encoder apart pay? V4.1 gives no measurements, but others do:

- **Kimi K2.5** calls its version the **Decoupled Encoder Process**. It spreads the pictures' forward pass evenly over all GPUs and keeps only the encoder's outputs, which go to the first pipeline stage. It recomputes the encoder just before its backward pass. It reports multimodal training at 90% of the efficiency of text alone ([Kimi K2.5, §4.5.1](https://arxiv.org/html/2602.02276v2#S4.SS5.SSS1)).
- **LongCat-Flash-Omni** separates its encoders in a similar way, and keeps over 90% of text-only throughput ([LongCat-Flash-Omni, §5](https://arxiv.org/html/2511.00279v2#S5)).
- **DistTrain** is what V4.1 cites for the mismatch between the encoder and the language model. Its authors first trained every part with one layout. They saw **MFU**, the share of the GPUs' peak arithmetic doing useful work, as low as 20%. Separating the parts took it to 54.7% for a 72B model on 1,172 GPUs ([DistTrain, §1](https://arxiv.org/html/2408.04275v4#S1)).

Before it joins the language model, the encoder is trained with a contrastive loss over a full batch of pictures and captions ([chapter 15](15-images.md)). Every GPU then needs the features from every other, so both kinds are all-gathered across the replicas.

V4.1 hides both gathers ([§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)). The text's gradient needs only the gathered picture features, and the pictures' gradient only the gathered text features. So the picture features are gathered during the text's forward pass, and the text features during the text's backward pass. The lower part of Figure 20.3 shows both.

Loading the pictures can be a problem too. A single long sequence dense with pictures can exhaust the input, processors and memory of one machine while it loads. So the pictures of each sequence are shared out evenly among the GPUs that hold its parts, and each picture is loaded once.

Loading then stays hidden behind the arithmetic whenever ρ < (B_IO/B_GPU)·C. Here ρ is the raw bytes per token and C the arithmetic per token. B_IO and B_GPU are the bandwidths of the file system and the GPU. The length of the sequence cancels out. DeepSeek notes that storage limits only small models with little arithmetic per token, such as those trained for ablations.

### The nearest open version

NVIDIA's port of V4.1 to Megatron-LM is the nearest thing to DeepSeek's training code ([Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)). Its README calls it a draft for training the text model. It leaves out the vision encoder, the drafter and FP4 training ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L1-L5)). Its benchmark recipe runs on 128 GB300 GPUs with no pipeline ([recipe](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/mxfp8_THD64K_128GPU_TP1PP1EP64CP16.yaml#L3-L11)):

- **Dense layers.** There are 8 replicas, each spread over 16 GPUs by context.
- **Experts.** There are 2 replicas, split 64 ways.
- **Engram's tables.** There's one set, split 128 ways.

So each GPU holds 6 of every layer's 384 experts, 8.49 billion expert parameters, and 4,096 tokens of each 64K sequence (calculated).

Each replica runs 32 micro-batches a step, 16.8 million tokens in all. The recipe reports 871.3 TFLOP/s per GPU and 16.186 seconds a step, about 1.04 million tokens a second (calculated). That was on mock data, with the experts forced into balance ([recipe](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/mxfp8_THD64K_128GPU_TP1PP1EP64CP16.yaml#L8-L21)).

NVIDIA closed its tracking issue for V4 on 15 December 2026. The core of V4's text training is in Megatron-LM's main branch, with vision and FP4 training left as follow-ups ([issue #4468](https://github.com/NVIDIA/Megatron-LM/issues/4468)).

Two of NVIDIA's documentation pages add tested layouts. Megatron Bridge pre-trains V4-Flash, not V4.1, on 64 GB200 GPUs with 4 pipeline stages interleaved 4 ways ([Megatron Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/deepseek/deepseek-v4.html)). NeMo AutoModel fine-tunes V4.1-Flash on 64 GB200 GPUs with the experts split 64 ways. Its page lists pipeline and tensor parallelism and million-token training as unsupported. It also says its fine-tuning doesn't reproduce the report's optimiser for Engram ([NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash)).

## The blueprint page

This page shows how V4.1-Flash is split for training: the settings that decide what crosses between GPUs, the values DeepSeek reports, the order of steps in one training step, the formulas, what crosses each cut, the open recipes, and what changed since V4. DeepSeek's own sizes aren't public, so the recipes are NVIDIA's. The settings come from `config.json` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `num_hidden_layers` | 40 | Layers to divide among the pipeline stages | In the code |
| `hidden_size` | 5120 | Numbers in each copy of a token | In the code |
| `hc_mult` | 4 | Copies that cross every cut, 20,480 numbers per token | In the code |
| `kv_source_layer_ids` | [2, 8, 14, 20] | Layers whose store later layers borrow | In the code |
| `index_source_layer_ids` | [2, 8, 14, 20, 24, 28, 32, 36] | Layers that make a choice. Those not in the list above borrow index keys | In the code |
| `candidate_source_layer_id` | 20 | The layer whose candidate pool the Reindex layers borrow | In the code |
| `candidate_topk_blocks` | 2048 | Blocks in each token's pool, 8,192 bytes as 32-bit integers | In the code |
| `index_topk` | 512 | Entries in each choice, 2,048 bytes per token as 32-bit integers | In the code |
| `head_dim` | 512 | Numbers in each store entry | In the code |
| `index_head_dim` | 128 | Numbers in each index key | In the code |
| `sliding_window` | 128 | The window, so the tokens each GPU needs from the one before | In the code |
| `max_position_embeddings` | 1048576 | The longest sequence, which context parallelism divides | In the code |
| `n_routed_experts` | 384 | Experts to divide, 6 per GPU in a 64-way split | In the code |
| `engram_layer_ids` | [1, 14] | Layers that need the token numbers | In the code |
| `engram_num_embeddings` | [384006168, 384016682] | Rows to divide among Engram's GPUs | In the code |

*In the code, from `text_config` in `config.json` ([file](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The bytes assume BF16 for floating-point state and 32-bit integers for choices, as in Megatron's port.*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| V3's GPUs | 2,048 NVIDIA H800s, 8 to a machine | V3 §3.1 |
| V3's links | NVLink at 160 GB/s inside a machine, InfiniBand at 50 GB/s between machines | V3 §3.2.2 |
| V3's split | 16 pipeline stages, experts over 64 GPUs on 8 machines, ZeRO's first stage, no tensor parallelism | V3 §3.2 |
| V3's traffic to experts | About as long as the arithmetic, with each token sent to at most 4 machines | V3 §3.2.1, §3.2.2 |
| Padding of Muon's buckets | Under 10% of memory, with at most 5 matrices on a GPU | V4 §3.4.1 |
| Experts' gradients | Rounded to BF16 stochastically for half the traffic, and summed in FP32 after an all-to-all | V4 §3.4.1 |
| mHC's cost | 6.7% of the time of an overlapped 1F1B pipeline stage | V4 §3.4.2 |
| Batch | 100.6 million tokens, fixed throughout | V4.1 §4.2.2 |
| Sequences | 64K from the start, a million from 34 trillion tokens | V4.1 §4.2.2 |
| Engram's tables | Split by rows over groups of the engram parallel size, kept and fetched in FP8 | V4.1 §3.1.3 |
| Hardware | NVIDIA and Ascend 950DT GPUs | Change Log, 14 December 2026 |

*Status: reported, in the sections given. DeepSeek gives no sizes for V4.1's split, no count of GPUs and no measurements of its training framework.*

### Order of steps

Status: the loading of pictures, the three phases and Engram's fetches and returns are reported, in V4.1 §3.1.1 and §3.1.3. The pipeline and the optimiser follow V4 §3.4 and V3 §3.2, and the final sharing of weights follows ZeRO. How V4.1 orders its micro-batches, and when it sums its gradients, aren't stated.

1. **Load.** Share out the pictures of each long sequence evenly among the GPUs that hold its parts, and load each picture once.
2. **Fetch Engram's rows.** Before its micro-batches start, each stage starts fetching the rows for its whole local batch from the GPUs that own them.
3. **Encoder forward.** Run the vision encoder, replicated on every GPU, with the pictures balanced across GPUs. The fetches of step 2 run meanwhile.
4. **Language model forward and backward.** Run the micro-batches through the pipeline with DualPipe's overlap. At each cut, send the copies, the 4 input weights and whatever borrowed state a later stage needs. Send gradients back for the floating-point parts. Inside each stage, send tokens to their experts and back, and pass the edges of each sequence between context-parallel GPUs.
5. **Hold Engram's gradients.** Keep the rows' gradients until the backward pass of the rest of the model ends, then send them to the GPUs that own the rows.
6. **Encoder backward.** Run the encoder's backward pass, while step 5's transfers run.
7. **Sum the gradients across replicas.** The dense ones go into each GPU's bucket of whole matrices. The experts' are sent in BF16 by an all-to-all, and added in FP32.
8. **Update.** Run Muon on the matrices each GPU owns, repeated in the groups beyond the cap, and Sinkhorn balancing on the Engram rows. Then share the new weights with every replica.

### Formulas

This chapter's sizes and rules as formulas:

```text
Bytes that cross a cut, for each token (Megatron's port, long sequences):
copies = 4 × 5,120 × 2 = 40,960                 every cut, BF16
input weights = 4 × 4 = 16                      every cut, FP32
token number = 8                                every cut before layer 14, for Engram
store = 512 × 2 / m                             m = 2 up to layer 19, 1 from layer 20
index keys = 128 × 2 / m                        if layer 20 is before and a Reindex after
choice = 512 × 4 = 2,048                        if a Reuse layer past the cut reuses it
pool = 2,048 × 4 + 4 = 8,196                    if layer 20 is before and a Reindex after

V4's two stages of context parallelism, s tokens a GPU, groups of m:
slots = s/m + 1                                 the most groups that s + m tokens hold
gathered = cp_size × (s/m + 1)                  after the all-gather
kept = cp_size × s/m                            after select-and-pad, padding last

Loading pictures stays hidden while (V4.1 §3.1.1):
N·ρ/B_IO < N·C/B_GPU                            N tokens of ρ bytes and C arithmetic each
ρ < (B_IO/B_GPU)·C                              the same, with N cancelled

Pipeline bubbles with PP stages (V3 §3.2.1):
1F1B:  (PP − 1)·(F + B)                         F, B: forward and backward of a chunk
DualPipe:  (PP/2 − 1)·(F&B + B − 3W)            W: backward for the weights alone

Training state in NVIDIA's fine-tuning recipe:
bytes = P × (2 + 2 + 2 × 2 + 2) = 10·P          weight, gradient, 2 moments, remainder
per GPU = 10 × 748.5 billion / 64               117.0 GB (calculated)

Engram in Megatron's port:
rows per GPU = rows / shards                    3.0 million of each table for 128
sent / asked ≈ (shards + 23)/24                 static backend, 24 rows a token a table
```

F&B is a forward and a backward chunk run overlapped. DualPipe also keeps twice the parameters on each GPU, and activations for PP + 1 micro-batches against 1F1B's PP.

### What crosses each cut

| Crosses, per token | After layer 9 | After layer 19 | After layer 29 | Gradient back |
|---|---|---|---|---|
| 4 copies, BF16 | 40,960 | 40,960 | 40,960 | Yes |
| 4 input weights, FP32 | 16 | 16 | 16 | Yes |
| Token number, for Engram | 8 | 0 | 0 | No |
| Store, BF16 | 512, layer 8's | 0 | 1,024, layer 20's | Yes |
| Index keys, BF16 | 0 | 0 | 256, layer 20's | Only with the indexer's loss |
| Choice of 512, 32-bit | 2,048, layer 8's | 0 | 2,048, layer 28's | No |
| Candidate pool and its count, 32-bit | 0 | 0 | 8,196, layer 20's | No |
| Total bytes | 43,544 | 40,976 | 52,500 | |

*Calculated, by Megatron's rule ([code](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/megatron/core/models/deepseek_v41/state.py#L62-L82)) applied to 1214's layout, for sequences of 16,384 tokens or more, with the store divided among the context-parallel GPUs. The split into four stages of 10 layers is illustrative. Packed sequences also send their offsets, a few numbers for each micro-batch.*

### The open recipes

| Recipe | GPUs | How it splits | What it reports |
|---|---|---|---|
| Megatron-LM, V4.1 benchmark | 128 GB300 | 8 replicas, context 16, experts 64, Engram 128, no pipeline, 64K sequences | 871.3 TFLOP/s a GPU, 16.186 s a step, on mock data |
| NeMo AutoModel, V4.1 fine-tuning | 64 GB200 | Experts 64, Engram rows over 64 owners, dense parameters fully sharded | About 117 GB of training state a GPU |
| NeMo AutoModel, the same on H100 | 128 H100 | Experts 64, each sharded over 2 GPUs, Engram rows over 128 owners | Peak memory 58.4 GiB a GPU |
| Megatron Bridge, V4-Flash pre-training | 64 GB200 | 4 pipeline stages interleaved 4 ways, experts 16, 16 dense replicas | 189.69 TFLOP/s a GPU, in FP8 MX |

*Status: as each project states it, in the files and pages linked. None of these is DeepSeek's layout.*

### Changed since V4

| | With V4 | With V4.1 |
|---|---|---|
| State at a pipeline cut | The 4 copies, since each layer kept its own cache | Also stores, index keys, choices and pools, with shadow indexers |
| Groups across context-parallel GPUs | Groups of 4 in CSA, which overlap, and of 128 in HCA | Groups of 2 in the encoder and single entries in the decoder, without overlap ([chapter 8](08-fewer-entries.md)) |
| Engram | None | Tables split by rows, fetched early, gradients sent back late, in FP8 |
| Vision | None | An encoder kept apart, three phases a step, and hidden gathers in its contrastive stage |
| Pre-training sequences | From 4K through 16K and 64K to 1M | 64K from the start, 1M from 34 trillion tokens |
| Muon and mHC | Whole-matrix buckets, recomputation and an adjusted DualPipe | The same, with light changes to the optimiser |

*Status: reported, from V4 §3.4 and §4.2.2 and from V4.1 §3.1 and §4.2.2.*

## The reader's check

How much memory does each GPU need for the training state in NVIDIA's fine-tuning recipe for V4.1-Flash? And how many 80 GB GPUs would that state alone fill? You need:

- The recipe trains everything except the drafter and the path for pictures. [Chapter 16](16-the-whole-model.md) counts 763,205,315,794 parameters in all, 14,225,362,530 in the drafter and 485,268,480 in the path for pictures.
- Each trained parameter keeps a BF16 weight, a BF16 gradient, Adam's two moments in BF16, and a 16-bit remainder that gives the weight the precision of FP32.
- The recipe spreads this state evenly over 64 GPUs.

Try it before reading on.

| | Value |
|---|---|
| Trained parameters | 748,494,684,784 |
| Bytes for each | 2 + 2 + 2 × 2 + 2 = 10 |
| Training state | 7.48 TB |
| On each of 64 GPUs | 117.0 GB |
| GPUs of 80 GB, for the state alone | 94 |

The trained parameters are 763,205,315,794 − 14,225,362,530 − 485,268,480 = 748,494,684,784, the 748 billion NVIDIA reports. At 10 bytes each, they take 7,484,946,847,840 bytes, or 7.48 TB. A 64th of that is 116.95 GB, NVIDIA's figure of about 117 GB (calculated).

On 80 GB GPUs, 7.48 TB fills 93.6 of them. So at least 94 are needed before a single activation is stored (calculated). NVIDIA's version for 80 GB H100s uses 128. DeepSeek trains most parameters with optimisers that keep one running average, not Adam's two ([chapter 18](18-optimisers.md)). How it stores its state isn't public.

**A second check.** What crosses a cut after layer 15, for each token, in bytes? Apply Megatron's rule. Use the layer map of [chapter 10](10-fewer-layers-that-store.md) and the sizes on [the blueprint page](#the-blueprint-page).

Layers 16 to 19 borrow layer 14's store. It's made in groups of 2, so it crosses at 512 bytes per token. They also reuse layer 14's choice, 2,048 bytes. None of them is a Reindex layer, so no index keys cross. Layer 20 builds a new store, so nothing older is needed beyond it. Engram's last layer is 14, so the token numbers stay behind.

With the copies and their weights, the total is 40,960 + 16 + 512 + 2,048 = 43,536 bytes per token. That's 4.25 times the 10,240 of a single copy (calculated).

## What isn't public

- **DeepSeek's training framework.** V3 names HAI-LLM, and the Fire-Flyer paper describes HaiScale, DeepSeek's library for data, pipeline, tensor and expert parallelism ([Fire-Flyer, §V-B](https://arxiv.org/html/2408.14158v2#S5.SS2)). Neither has been released. DualPipe is open, but as an example that each model has to adapt ([DualPipe](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md?plain=1#L47)).
- **How V4.1 was split.** How many GPUs hold one replica, and in how many pipeline stages? How large are the expert, context and Engram groups, and the micro-batches? Where does the cap on ZeRO for Muon lie? The open recipes are NVIDIA's choices for its own hardware, not DeepSeek's.
- **The hardware.** The changelog's sentence doesn't say how many GPUs of each kind were used, which work ran on which, or whether a single run used both. [Chapter 21](21-the-pre-training-run.md) covers the time and the cost, which DeepSeek hasn't published either.
- **The shadow indexers.** Which parameters do they copy, how often are their replicas synchronised, and how are their gradients summed? Megatron's port sends the index keys across the cut instead, so no open code shows how shadow indexers work.
- **Measurements for V4.1.** The report gives no throughput, utilisation or overhead for any of its additions. The only figures are V4's, 6.7% of a pipeline stage for mHC and under 10% of memory for padding Muon's buckets. The knapsack algorithm and the balancing of pictures are described only in words.

## Next

The split decides what each GPU holds and what it sends. [Chapter 21](21-the-pre-training-run.md) follows the run itself, from the first step to the last. The batch stays fixed at 100.6 million tokens, while the sequences grow from 64K tokens to a million. The chapter also looks at the loss spikes that can interrupt a run.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §3.1, §3.1.1, §3.1.2, §3.1.3, §4.2.2 | The encoder's three phases and hidden gathers, loading pictures, shadow indexers, payload extensions and shared state, Engram's split, and the batch and sequence lengths | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.4, §3.4.1, §3.4.2, §3.4.3, §3.4.4, §4.2.2 | Muon's whole-matrix buckets, mHC's cost, context parallelism for compressed attention, recomputation of single tensors, and V4's sequence lengths | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §3.1, §3.2, §3.2.1, §3.2.2 | V3's cluster, its split, DualPipe and the limit of 4 machines | `deepseek2024v3` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The only statement on the hardware | `deepseek2026changelog` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | NVIDIA's open port: the rule for what crosses a cut, sharding by context, the greedy knapsack, the edge exchange, Engram's shards and backends, and the GB300 recipe | `megatron2026v41` |
| [DeepSeek-V4 training support (issue #4468)](https://github.com/NVIDIA/Megatron-LM/issues/4468) | The state of V4's training in Megatron-LM | `megatron2026issue4468` |
| [DeepSeek-V4.1-Flash (NeMo AutoModel documentation)](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash) | The 748 billion trained parameters, 10 bytes each, 117 GB a GPU, Engram's row owners, and what it doesn't support | `nvidia2026automodel` |
| [DeepSeek V4 (Megatron Bridge documentation)](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/deepseek/deepseek-v4.html) | A tested pipeline layout for pre-training V4-Flash | `nvidia2026bridge` |
| [DualPipe](https://github.com/deepseek-ai/DualPipe) | Its bubbles and memory against 1F1B, and the note that each model must adapt it | `deepseek2025dualpipe` |
| [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054), §1 | The three stages and what each saves | `rajbhandari2019zero` |
| [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) | Tensor parallelism | `shoeybi2019megatron` |
| [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) | Combining the ways of splitting, and the interleaved schedule | `narayanan2021megatron` |
| [Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://arxiv.org/abs/2408.14158), §V-B | HaiScale, DeepSeek's earlier library for splitting models | `an2024fireflyer` |
| [DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models](https://arxiv.org/abs/2408.04275), §1 | MFU of 20% with one layout, and 54.7% with the parts separated | `zhang2024disttrain` |
| [LongCat-Flash-Omni Technical Report](https://arxiv.org/abs/2511.00279), §5 | Over 90% of text-only throughput with the encoders separated | `longcat2025omni` |
| [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276), §4.5.1 | Why the encoder shouldn't sit on the first stage, the Decoupled Encoder Process and its 90% | `kimi2026k25` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json` | `deepseek2026v41flash1214` |
