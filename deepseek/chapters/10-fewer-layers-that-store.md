# 10. Fewer layers that store: CSA2

*Part II, A smaller memory. First draft, 15 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 8](08-fewer-entries.md) gave a long-range layer a store and an indexer. [Chapter 9](09-reading-with-half-the-network.md) split the network into an encoder and a decoder. This chapter shrinks the cache in a third way: layers share. DeepSeek-V4.1-Flash-1214 has 38 long-range layers, but it builds only 4 stores and runs only 8 indexers. The last 4 indexers search just a small pool that an earlier layer picked out. V4.1's report calls the design **Compressed Sparse Attention 2**, or CSA2.

**New to this?** Read [chapter 8](08-fewer-entries.md) first, for stores, index keys and the indexer, and [chapter 9](09-reading-with-half-the-network.md) for the encoder and the decoder.

**Already know cross-layer sharing?** Skip to [Three jobs](#three-jobs) and to [A smaller pool for later searches](#a-smaller-pool-for-later-searches), the part that differs most from earlier designs. Then go to [the blueprint page](#the-blueprint-page).

## The problem

A cache can be made smaller in three ways, and their effects multiply:

- **Smaller entries.** [Chapter 7](07-smaller-entries.md) shrank a token's keys and values for all heads to one latent.
- **Fewer entries along the sequence.** Chapter 8 merged neighbouring tokens.
- **Fewer layers with entries of their own.** This is the way that's left.

V4.1's report names all three. It notes that none of the earlier designs it compares works on all of them ([§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)).

On the second, V4.1 went backwards. V4 merged every 4 tokens in some layers and every 128 in the others. V4.1 merges every 2 tokens in its 18 long-range encoder layers, and doesn't merge at all in its 20 decoder layers (chapter 8). What if each of those 38 layers kept its own store? Every token would add 29 entries: half an entry in each of 18 layers, and a whole one in each of 20. With its index key, an entry takes 356 bytes (chapter 8). That makes 10,324 bytes per token, 2.9 times the 3,514 of V4-Flash.

The indexers' work grows too. Each one scores every entry in its store for every new token (chapter 8). With an indexer in each of the 38 layers, a session of a million tokens would mean scoring 30.4 million entries for each new token. At 4,096 multiplications per entry, that's 124.6 billion. It's 78 times what the 38 layers spend reading the 640 entries in each of their views.

So reading is already bounded. Storing and choosing are what grow with the session.

## How it works

Figure 10.1 shows where this section ends up: each of V4.1's 40 layers, with the job it does.

![Figure 10.1. The job of each of V4.1's 40 layers, drawn as a column of 40 rows with layer 0 at the bottom. Layers 0 and 1 keep only a window. In the encoder, layers 2, 8 and 14 are Full: each builds a store with an entry for every 2 tokens and makes its own choice, and the 5 layers above each of them reuse both. In the decoder, layer 20 is Full and builds a store with an entry for every token, which all 20 decoder layers read. Layers 24, 28, 32 and 36 are Reindex: each makes a choice of its own from layer 20's store, scoring only the candidate pool that layer 20 builds. In the decoder, the 3 layers above each Full or Reindex layer reuse its choice. In all, 2 layers keep only a window, 4 are Full, 4 are Reindex and 30 are Reuse.](figures/10-1-layer-jobs.svg)

*Figure 10.1. The job of each layer, the store it reads and the choice it uses.*

### Sharing across layers before V4.1

Sharing keys and values between layers is older than V4.1. **Cross-Layer Attention**, or CLA, came from MIT in 2024. Only some of its layers make keys and values, and the others read the cache of a layer before them ([§2.2](https://arxiv.org/html/2405.12981v1#S2.SS2)). Sharing between pairs of neighbouring layers halved the cache of models with 1 and 3 billion parameters. Their perplexity changed by under 1%. Sharing among 3 or more layers gave a slightly worse trade-off than sharing between pairs and changing the size of the heads ([§4](https://arxiv.org/html/2405.12981v1#S4)). Chapter 9's YOCO went further, with one store for the whole upper half.

Sparse attention adds a second thing to share: the indexer's **choice**, the entries it keeps for a new token. Three papers from 2026 share it:

- **HySparse**, from Xiaomi in February, puts several sparse layers after each layer with full attention. They take both its cache and its choice of tokens ([§3.1](https://arxiv.org/html/2602.03560v1#S3.SS1)). Each sparse layer still keeps a window of its own, 128 tokens long. The authors found a separate cache for that window essential ([§3.3](https://arxiv.org/html/2602.03560v1#S3.SS3)). In a model of 49 layers and 80 billion parameters, 5 layers used full attention, and the cache was nearly 10 times smaller ([§4.2](https://arxiv.org/html/2602.03560v1#S4.SS2)).
- **IndexCache**, from Z.ai and Tsinghua University in March, starts from V3.2's sparse attention. A few layers keep their indexer. Each of the others reuses the choice of the nearest earlier layer that has one ([§3](https://arxiv.org/html/2603.12201v1#S3)). A model of 30 billion parameters kept 1 indexer in 4. It read a prompt of 200K tokens 1.82 times as fast, and wrote 1.48 times as fast ([§4.2](https://arxiv.org/html/2603.12201v1#S4.SS2)). Every layer still kept its own cache.
- **You Only Index Once**, or YOIO, from Microsoft Research and Tsinghua University in June, adds one indexer to YOCO. The whole upper half then shares one store and one choice ([§2](https://arxiv.org/html/2606.06467v1#S2)). At 128K tokens, it wrote tokens about 7.6 times as fast as an ordinary Transformer ([§3.4](https://arxiv.org/html/2606.06467v1#S3.SS4)).

Why can layers share a choice? The tokens that matter change little from one layer to the next. Earlier studies found that neighbouring layers put most of their attention on the same tokens, and IndexCache builds on that ([§2.2](https://arxiv.org/html/2603.12201v1#S2.SS2)).

Training helps the layers adapt. With 1 indexer in 4, IndexCache's trained model scored within half a point of the original, both on its long-context average and on its general one ([§4.4](https://arxiv.org/html/2603.12201v1#S4.SS4)). Each kept indexer had learned from the attention of all the layers that reuse its choice. That matters. In a test with 1 indexer in 2, leaving this out cost 1.8 points on the long-context average.

V4.1's report sums up what each of these designs leaves out. Reusing a choice saves no storage. One choice for a whole network limits quality. And the hybrids keep layers of full attention ([§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)). CSA2 shares both stores and choices, "with cache sharing and index reuse decoupled". So a layer can share a store without sharing a choice.

### Three jobs

Each long-range layer of V4.1 has one of three jobs, which the report calls modes. They're fixed in the design ([§2.3.1](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS1)). In all three, the layer makes its own query and its own window entry. It attends over its window and 512 entries of a store, as in chapter 8. The jobs differ in where the store comes from, and in who makes the choice of those 512 entries:

- **Full.** The layer builds its own store and index keys, runs its own indexer over the whole store, and makes its own choice. This is chapter 8's layer, and V4's CSA layer.
- **Reindex.** The layer reads the most recent store and its index keys. It runs an indexer with its own index queries and head weights, and makes a fresh choice from the borrowed keys.
- **Reuse.** The layer reads the most recent store, and the most recent choice made from it by a Full or Reindex layer below. It has no indexer at all.

| | Full | Reindex | Reuse |
|---|---|---|---|
| Query and window entry | Makes | Makes | Makes |
| Store entries | Makes | Borrows | Borrows |
| Index keys | Makes | Borrows | Not needed |
| Index queries and head weights | Makes | Makes | Not needed |
| Choice of 512 entries | Makes | Makes | Borrows |

*What each job makes and what it borrows. Reported, in §2.3.1.*

The code doesn't name the jobs. Instead, `config.json` has two lists. `kv_source_layer_ids` holds the layers that build a store, and `index_source_layer_ids` the layers that run an indexer. A layer in both lists is Full. A layer only in the second is Reindex, and a long-range layer in neither is Reuse.

How does a layer get the right store? Each source hands its result up the stack in a single slot, which the next source of the same kind overwrites. So the most recent store or choice is the one from the nearest source at or below the layer ([`SharedAttentionRuntime`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1169)).

The released weights agree. Only the 4 layers that build a store have a compressor and the weights that make index keys. Only the 8 that choose have the weights for index queries ([weight index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model.safetensors.index.json)).

### The layer map

The layout in Figure 10.1 follows a simple pattern ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)):

- Layers 0 and 1 keep only a window.
- The encoder's other 18 layers form 3 groups of 6, starting at layers 2, 8 and 14. In each group, the first layer is Full, and the other 5 reuse its store and its choice.
- The decoder's 20 layers form 5 groups of 4. Layer 20 is Full, and its store serves all 20. The groups that start at layers 24, 28, 32 and 36 begin with a Reindex layer. In every group, the other 3 layers reuse the choice of the group's first layer.

That makes 2 layers with only a window, 4 Full, 4 Reindex and 30 Reuse. The network keeps 4 stores and makes 8 choices for each token, and 30 of its 38 long-range layers run no indexer at all.

The encoder's stores are made at three depths, each from the input of the layer that builds it. The decoder's store is made from the encoder's output (chapter 9). The report doesn't say why only the decoder has Reindex layers. Without them, its 20 layers would share a single choice, much as in YOIO.

### What sharing saves in the cache

Three stores have an entry for every 2 tokens, and one has an entry for every token. That makes 2.5 entries per token instead of 29, 11.6 times fewer:

| Cache per token | Entries | Bytes |
|---|---|---|
| V4-Flash | 5.41 | 3,514 |
| V4.1, if every long-range layer kept its own store | 29 | 10,324 |
| V4.1 as built | 2.5 | 890 |

*Calculated: V4-Flash's row as in chapter 8's reader's check, and V4.1's with chapter 8's 356 bytes per entry, index key included. The 3,514 and the 890 are also reported ([Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)).*

The report puts V4.1's cache at about a quarter of V4-Flash's. The layout alone divides it by 2.16. In V4's number formats, V4.1's 4 stores would take 1,630 bytes per token, as the reader's check shows. Storing entries in 4-bit numbers divides it by 1.83 more ([chapter 11](11-fewer-bits.md)). On top of the stores, each of the 40 layers keeps its own window, which doesn't grow with the session (chapter 9).

Sharing also removes weights. A Reuse layer has no compressor and no indexer, and a Reindex layer has only part of an indexer. Against a network in which all 38 long-range layers were Full, that saves 292.9 million weights. Next to the 552 billion of the backbone ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)), that's only 0.05%. So sharing is about the cache and the scoring, not the size of the model.

### A smaller pool for later searches

After sharing, 8 indexers are left. The 3 in the encoder each score their own store. The 5 in the decoder all score layer 20's store, which has an entry for every token. At a million tokens, each of the 5 scores more than a million entries for every new token. The entries are the same each time, and only the queries differ. Couldn't the later indexers search less?

A paper from March 2026, **HISA**, attacked the cost of scoring within one layer. Its indexer searches in two stages. It first scores each block of positions through a single key, the average of the block's index keys, and keeps the best blocks. Then it scores single positions, but only inside those blocks ([§4.1](https://arxiv.org/html/2603.28458v5#S4.SS1)). It needs no training, and it raised V3.2's throughput 1.65 times on prompts of 128K tokens ([§5.2](https://arxiv.org/html/2603.28458v5#S5.SS2)).

V4.1's **Hierarchical Sparse Indexer** makes sure of that, by working across layers ([§2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2)). Layer 20, the decoder's Full layer, scores every entry of its store as usual and takes its own 512 from all of them. Then it uses the same scores once more:

1. It cuts the positions into blocks of 8.
2. It gives each block the score of its best position.
3. It keeps 2,048 blocks. One is always the block that holds the newest position, which may be only partly filled but holds the most recent tokens ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L603)). The other 2,047 are those with the highest scores.

The kept blocks hold up to 16,384 positions, the **candidate pool**. Layers 24, 28, 32 and 36 score only the positions in the pool. Each uses its own queries and picks its own 512. Figure 10.2 shows the steps, drawn small.

![Figure 10.2. How the candidate pool is built, drawn small: 93 positions in 12 blocks of 8, the last only partly filled, a pool of 4 blocks and choices of 4 positions, where a session of a million tokens has 131,072 blocks, a pool of 2,048 and choices of 512. Top row: layer 20 scores every position, darker for a higher score, and chooses its 4 best. Middle row: each block gets the score of its best position, and the pool keeps the newest block and the 3 other blocks with the highest scores. Bottom row: layer 24 scores only the positions in the pool, with queries of its own, and chooses its own 4. Two of them match layer 20's choice, and two don't.](figures/10-2-candidate-pool.svg)

*Figure 10.2. Building the candidate pool, and searching it, drawn small.*

The pool has four useful properties:

- **Nothing new is stored.** The pool comes from scores that layer 20 works out anyway. HISA keeps an extra key for every block. The price is that layer 20 still scans its whole store.
- **Later searches stop growing.** A Reindex layer scores at most 16,384 positions, whether the session holds 20,000 tokens or a million. At a million tokens, the pool keeps 2,048 of 131,072 blocks, about 1.6% of the store.
- **Short sessions are untouched.** Up to 16,384 tokens, the pool holds every position, so the Reindex layers search exactly as they would without it. SGLang's description of V4.1 notes the same ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)).
- **Layer 20's own choice is always in the pool.** A block's score is that of its best position, so a block that holds any of layer 20's 512 outranks every block that holds none of them. At most 512 blocks hold them, and the pool keeps 2,048.

The pool was added only in post-training. The restriction was applied in the same way during training as at inference, so the later indexers learned to search the pool they would get ([§2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2)).

### What sharing saves in scoring

Here are the entries scored for one new token during decode, when all 40 layers run:

| Session | Every long-range layer with its own indexer | CSA2 without the pool | CSA2 as built |
|---|---|---|---|
| 1,000 tokens | 29,000 | 6,500 | 6,500 |
| 16,384 tokens | 475,136 | 106,496 | 106,496 |
| 100,000 tokens | 2,900,000 | 650,000 | 315,536 |
| 1,048,576 tokens | 30,408,704 | 6,815,744 | 2,686,976 |

*Calculated. A store with an entry for every 2 tokens holds half as many entries as the session has tokens.*

Figure 10.3 draws the same counts for every length. Sharing alone cuts the scoring 4.5 times, from 38 indexers to 8. The pool cuts it up to 2.5 times more, and both together 11.3 times at a million tokens. In multiplications, that's 11.0 billion for each new token instead of 124.6 billion.

![Figure 10.3. Entries scored for one new token, against the length of the session, on axes that grow 10 times per step, from 1,000 tokens to about a million. With an indexer in each of the 38 long-range layers, the count grows from 29,000 to 30.4 million. With CSA2's 8 indexers but no pool, it grows from 6,500 to 6.8 million. With the pool, it is the same up to 16,384 tokens, then grows more slowly, to 2.7 million at a million tokens.](figures/10-3-entries-scored.svg)

*Figure 10.3. Entries scored for each new token, with and without sharing and the pool.*

What's left is mostly full scans. At a million tokens, the encoder's 3 indexers do 58.5% of the remaining scoring, layer 20 does 39.0%, and the 4 Reindex layers only 2.4%. Without the pool, the Reindex layers would do 61.5% of it. Even so, at a million tokens, scoring still costs 6.9 times what the main attention spends on reading.

### Training with shared layers

The jobs are part of the model from pre-training ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)), and V4.1 trained with sparse attention from the start (chapter 8). The report doesn't say how an indexer learns to choose for the layers that reuse its choice. IndexCache and YOIO both train each indexer against the average attention of all the layers it serves ([IndexCache §3.2](https://arxiv.org/html/2603.12201v1#S3.SS2), [YOIO §2.2](https://arxiv.org/html/2606.06467v1#S2.SS2)).

Sharing also complicates training on many machines. A large model is trained as a pipeline, with groups of layers on different machines. So a store or a choice may be needed on a machine other than the one that made it. The report describes three pieces of the training system for this ([§3.1.2](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS2)):

- **Shadow indexers.** Each machine that needs a shared indexer has a light copy of it. One owner trains and saves the shared weights. The copies are kept in step by syncing the weights and adding up their gradients.
- **Extra data between stages.** The intermediate results and choices that later layers need are sent along with the data that already passes from one machine to the next.
- **Shared-state management.** Each shared store or choice is kept until its last user is done, and then freed.

[Chapter 20](20-splitting-the-model-across-gpus.md) covers how the layers are split across machines.

### Running the model

Reuse layers are cheap to run. In DeepSeek's inference system, each of them runs as 15 GPU kernels during prefill and 11 during decode ([§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)). [Chapter 19](19-kernels.md) covers the kernels.

The reference code doesn't save the pool's work. Each Reindex layer scores the whole store, then masks the positions outside the pool before choosing ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L576)). The choices come out the same, but no work is saved, much as chapter 9 found for the replay.

The saving needs a kernel that scores only the pool. vLLM uses one from DeepGEMM, DeepSeek's library of GPU kernels. On NVIDIA GB300 GPUs, it made a Reindex layer's scoring 1.2 times as fast at 8K tokens, and 14 to 23 times as fast at 512K. Writing as a whole sped up by 3 to 6% ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).

## The blueprint page

This page shows which layers of DeepSeek-V4.1-Flash-1214 build a store, which run an indexer and which reuse a choice. It also shows how the decoder's later indexers are limited to a pool. What happens inside a Full layer is on [chapter 8](08-fewer-entries.md)'s blueprint page, and the number formats are in [chapter 11](11-fewer-bits.md).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `kv_source_layer_ids` | 2, 8, 14, 20 | Full layers, which build a store and its index keys | In the code |
| `index_source_layer_ids` | 2, 8, 14, 20, 24, 28, 32, 36 | Layers that run an indexer: the Full and the Reindex layers | In the code |
| `index_topk` | 512 | Entries in each choice | Reported |
| `candidate_source_layer_id` | 20 | The layer that builds the candidate pool | In the code |
| `candidate_topk_blocks` | 2,048 | Blocks in the pool | Reported |
| `candidate_block_size` | 8 | Positions in each block | Reported |

The report describes the same layout in words ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). A layer is long-range when its value in `compress_ratios` is above 0 (chapter 8).

### Layer map

| Layers | Half | Job | Store it reads | Choice it uses |
|---|---|---|---|---|
| 0 and 1 | Encoder | Window only | None | None |
| 2, 8 and 14 | Encoder | Full | Its own | Its own, from the whole store |
| 3 to 7, 9 to 13 and 15 to 19 | Encoder | Reuse | That of the Full layer below | That of the Full layer below |
| 20 | Decoder | Full, and builds the pool | Its own | Its own, from the whole store |
| 21 to 23 | Decoder | Reuse | Layer 20's | Layer 20's |
| 24, 28, 32 and 36 | Decoder | Reindex | Layer 20's | Its own, from the pool |
| 25 to 27, 29 to 31, 33 to 35 and 37 to 39 | Decoder | Reuse | Layer 20's | That of the Reindex layer below |

*Status: reported in §4.2.1, with the layer numbers in the code.*

### Weights by job

| Job | Layers | Weights beyond those every layer has | Numbers per layer |
|---|---|---|---|
| Full, merging pairs | 2, 8 and 14 | `compressor.wkv`, `compressor.wgate`, `compressor.norm`, `indexer.wq_b`, `indexer.weights_proj`, `indexer.wk`, `indexer.k_norm` | 10,715,776 |
| Full, not merging | 20 | The same, without `compressor.wgate` | 8,094,336 |
| Reindex | 24, 28, 32 and 36 | `indexer.wq_b`, `indexer.weights_proj` | 5,406,720 |
| Reuse, or window only | The other 32 | None | 0 |
| **All 40** | | | **61,868,544** |

*Names: in the code, from the checkpoint's [weight index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model.safetensors.index.json). Counts: calculated, with chapter 8's shapes.*

A Reindex layer has its own index queries and head weights. It has no `indexer.wk` or `indexer.k_norm`, because it scores layer 20's index keys. If all 38 long-range layers were Full, these weights would number 354,770,688.

### Order of steps

Status: reported in [§2.3.1](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS1) and [§2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2), with the details from [`Indexer`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L488), [`select_candidate_blocks`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L584) and [`Attention`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L614) in `inference/model.py`. The steps follow one new token at position *t* during decode, when all 40 layers run. While a prompt is read, the encoder runs them for every token. Layer 20 makes its store entries for every token too, but otherwise the decoder runs them only for the last 128 (chapter 9).

1. **Window only.** Layers 0 and 1 attend over their windows (chapter 7).
2. **Full, in the encoder.** Layer 2 runs chapter 8's steps 1 to 10. It hands up its store, its index keys and its choice.
3. **Reuse.** Layers 3 to 7 each make a query and a window entry. Each attends over its window and the 512 entries of layer 2's store that layer 2 chose.
4. **The other encoder groups.** Layers 8 to 19 repeat steps 2 and 3, with layers 8 and 14 in Full mode.
5. **Full, in the decoder.** Layer 20 makes its store entry and index key from layer 19's output (chapter 9). It scores every entry and chooses 512 from all of them.
6. **Pool.** Layer 20 splits its store into blocks of 8 positions and gives each block the highest score among its positions. It keeps the block that holds position *t* and the 2,047 others with the highest scores, or every block if there are fewer. It hands up the pool with its choice.
7. **Reuse.** Layers 21 to 23 attend with layer 20's choice.
8. **Reindex.** Layer 24 makes its index queries and head weights (chapter 8's steps 6 and 7). It scores only the positions in the pool, against layer 20's index keys, chooses 512 of them and attends. It hands up its choice.
9. **The other decoder groups.** Layers 25 to 39 repeat steps 7 and 8, with layers 28, 32 and 36 in Reindex mode.

### Formulas

The same steps again. `I20` is layer 20's score for each position (chapter 8's step 8). `q` and `w` are chapter 8's index queries and head weights, and `k20` are layer 20's index keys:

```text
block b   = positions 8b to 8b + 7 of layer 20's store
s_b       = the highest I20_j for j in block b
pool_t    = the block holding t, and the 2,047 other blocks with the highest s_b
I_l,j     = Σ_h w_l,h · max(0, q_l,h · k20_j)      for j in pool_t only, l = 24, 28, 32, 36
S_l,t     = the 512 values of j with the highest I_l,j
```

### What is stored

| Store | Read by layers | Entries per token | Bytes per token |
|---|---|---|---|
| Layer 2's | 2 to 7 | 0.5 | 178 |
| Layer 8's | 8 to 13 | 0.5 | 178 |
| Layer 14's | 14 to 19 | 0.5 | 178 |
| Layer 20's | 20 to 39 | 1 | 356 |
| **All 4** | | **2.5** | **890** |

*Calculated, with chapter 8's 356 bytes per entry, index key included. The total is also reported ([Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)).*

Each of the 40 layers also keeps its own window of 128 entries, whose size doesn't depend on the session (chapter 9).

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Layers that build a store | 41 of 43 | 4 of 40 |
| Layers that run an indexer | 21 | 8 |
| Layers that reuse a choice | None | 30 |
| Indexers limited to a pool | None | 4 |
| Cache per token | 3,514 bytes | 890 bytes |

*Status: in the code of both releases, with the cache sizes also reported.*

## The reader's check

Draw V4.1's layer map from `config.json`, then work out what its stores would take per token in V4's number formats. You need:

- `compress_ratios`: 0 for layers 0 and 1, 2 for layers 2 to 19, and 1 for layers 20 to 39.
- `kv_source_layer_ids`: 2, 8, 14, 20. `index_source_layer_ids`: 2, 8, 14, 20, 24, 28, 32, 36.
- V4's entry of 584 bytes and its index key of 68 bytes (chapter 8).

Try it before reading on.

| Job | Rule | Layers | Count |
|---|---|---|---|
| Window only | Ratio 0 | 0 and 1 | 2 |
| Full | In both lists | 2, 8, 14, 20 | 4 |
| Reindex | Only in the second list | 24, 28, 32, 36 | 4 |
| Reuse | Ratio above 0, in neither list | The other 30 | 30 |

| Part | Working | Bytes per token |
|---|---|---|
| The 3 encoder stores | 3 × (584 + 68) ÷ 2 | 978 |
| The decoder's store | 584 + 68 | 652 |
| **All 4** | | **1,630** |

V4-Flash needs 3,514, which is 2.16 times as much. So the layout alone more than halves the cache. Chapter 11's smaller entries, 356 bytes instead of 652, bring it down to the published 890.

**A second check.** Count the entries scored for one new token in a session of 100,000 tokens. The 3 encoder indexers score 50,000 each, layer 20 scores 100,000, and the 4 Reindex layers score 16,384 each. That makes 315,536. Without the pool, it would be 650,000. With an indexer in every long-range layer, it would be 2,900,000.

## What isn't public

- **How the layout was chosen.** The report compares no other layouts. Why do the encoder's groups have 6 layers and the decoder's 4? Why does only the decoder have Reindex layers, and why are there 4 stores? It doesn't say.
- **How a shared indexer learns to choose for other layers.** IndexCache and YOIO train each indexer against the attention of all the layers it serves. V4.1's report doesn't say whether it does the same. It doesn't describe the training of its indexers at all (chapter 8).
- **What the pool costs in quality.** There are no results with and without it. The report gives no data, length or schedule for its post-training, and no reason for 2,048 blocks of 8.
- **Which weights the training system shares.** §3.1.2 describes shadow copies of shared indexer weights on each machine, without naming the weights.
- **What sharing saves in DeepSeek's service.** Apart from the kernel counts, the report gives no measurements.

## Next

The layout alone brings the cache from V4-Flash's 3,514 bytes per token to 1,630. [Chapter 11](11-fewer-bits.md) shows how V4.1 stores each entry in 4-bit numbers, which brings it to 890.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.3, §3.1.2, §3.2, §4.2.1, Figure 1 | CSA2, the three jobs, the layout, the pool, training and kernels, the 890 bytes | `deepseek2026v41` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, how the code assigns the jobs, which weights each layer has | `deepseek2026v41flash1214` |
| [Cross-Layer Attention](https://arxiv.org/abs/2405.12981) | Sharing keys and values between neighbouring layers | `brandon2024cla` |
| [HySparse](https://arxiv.org/abs/2602.03560) | Sharing a cache and a choice, and keeping each layer's window | `gao2026hysparse` |
| [IndexCache](https://arxiv.org/abs/2603.12201) | Reusing a choice across layers, and training for it | `bai2026indexcache` |
| [HISA](https://arxiv.org/abs/2603.28458) | Scoring blocks before positions, within one layer | `xu2026hisa` |
| [You Only Index Once](https://arxiv.org/abs/2606.06467) | One store and one choice for YOCO's upper half | `sun2026yoio` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | The pool in short sessions | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Measured speed of scoring only the pool | `vllm2026v41` |
