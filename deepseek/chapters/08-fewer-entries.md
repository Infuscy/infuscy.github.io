# 8. Fewer entries: compressed sparse attention

*Part II, A smaller memory. First draft, 15 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 7](07-smaller-entries.md) made each entry small. This chapter makes entries fewer, and lets each new token read only a few hundred of them. DeepSeek got there in three steps. NSA was trained from the start to read only some of its entries. V3.2 added a small scorer that picks which ones. V4 merged neighbouring tokens into one entry before storing it. In DeepSeek-V4.1-Flash-1214, a new token reads at most 640 entries in each layer, however long its session is.

**New to this?** Read [chapter 7](07-smaller-entries.md) first, for entries and heads, and [chapter 4](04-the-transformer.md) for RoPE.

**Already know DSA and V4's compressed attention?** Skip to [V4.1: smaller groups, simpler merges](#v41-smaller-groups-simpler-merges), then go to [the blueprint page](#the-blueprint-page). Its position settings hold a surprise: V4.1's code applies one of them more widely than its own comment explains.

## The problem

At the end of chapter 7, V4.1's entry was down to 512 numbers. Two costs were left, and both grow with the session.

The first is storage. The longest session that V4.1 accepts has 1,048,576 tokens. If every layer stored an entry for each of them, that would take 21.5 GB, even at 1 byte per number.

The second is reading. To write its next token, the model compares the queries of its 64 heads with every stored entry. Then it adds up the entries it wants (chapter 7, steps 6 to 8).

Each comparison takes 512 multiplications. So one entry costs 64 × 512 = 32,768 multiplications to compare, and as many again to collect. In a session of 100,000 tokens, that's 6.6 billion multiplications per layer, and 262 billion across the 40 layers. And that's for a single new token.

The rest of the model costs far less. V4.1 uses 16 billion of its parameters for each token it writes ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)), and each takes part in one multiplication. So at 100,000 tokens, attention would cost 16 times as much as everything else. At a million, it would take 2.7 trillion multiplications, about 170 times as much.

Shorter sessions suffer too. The authors of NSA, a design described below, estimated the share of attention at 64K tokens. It takes 70 to 80% of the time spent writing each token ([§1](https://arxiv.org/html/2502.11089v2#S1)).

Both costs have the same way out, because a token rarely needs every earlier one. Attention tends to give most of its weight to a few entries. NSA starts from that, and this chapter covers three ways to use it:

| Idea | What a new token reads | What it saves | Used in |
|---|---|---|---|
| A window | The most recent tokens only | Storage and reading, but it forgets the rest | NSA, V4, V4.1 |
| Choosing | The entries a small scorer rates highest | Reading | NSA, V3.2, V4, V4.1 |
| Merging | Entries that each stand for several tokens | Storage and reading | NSA, V4, V4.1 |

*NSA is DeepSeek's research design from February 2025. The other three are released models.*

V4.1 uses all three, and the rest of this chapter takes them in that order.

## How it works

Figure 8.1 shows where this section ends up: what one new token reads in one layer of V4.1. The squares stand for a session of only 40 tokens, so that each one can be seen.

![Figure 8.1. What one new token reads in a V4.1 layer that merges pairs of tokens, not to scale. A row of 40 tokens stands for the session, with the new token last. Above it, 20 merged entries each cover 2 tokens, and the indexer gives each one a score, drawn as a bar. The 4 entries with the highest scores are chosen, standing for 512. The last 8 tokens stand for the window of 128, which is read in full. The new token reads the window and the chosen entries, 640 entries in the real model.](figures/08-1-what-one-token-reads.svg)

*Figure 8.1. What one new token reads, with 4 chosen entries standing for 512 and 8 window tokens for 128.*

### Keeping the last few tokens

The simplest way to read less is to forget. In a **sliding window**, each layer looks at only the last W tokens. Mistral 7B, published in 2023, used a window of 4,096 ([§2](https://arxiv.org/html/2310.06825v1#S2)). On sequences of 32K tokens, its authors report a cache 8 times smaller, with no loss in quality.

The cache never holds more than W entries per layer. The entry for token i goes into slot i mod W, the remainder when i is divided by W. There it overwrites the entry from W tokens earlier.

Older tokens aren't entirely lost. Each layer passes on what it has read, so information can travel another W tokens with every layer. Across Mistral's 32 layers, that's up to 131,072 tokens in theory. But it's a relay, and each step can drop details.

V4.1 keeps a window in every layer, but a short one: the last 128 tokens. It isn't there to reach far. It gives each token its close neighbours in full detail, while the other two ideas reach further back. The windows of all 40 layers take a fixed 2.7 MB for each session, however long it is.

### Choosing what to read

**Sparse attention** means that each new token reads only some of the stored entries. But which ones? That has to be decided cheaply, before any of them is read.

DeepSeek's first published design was NSA, Native Sparse Attention, from February 2025. It gives each head three branches, and mixes their results with weights worked out from the token ([§3.2](https://arxiv.org/html/2502.11089v2#S3.SS2)):

- **Compressed.** Blocks of 32 tokens, with a new one starting every 16, are each summarised into one key and one value. That gives an overview of the whole session.
- **Selected.** 16 blocks of 64 tokens are read in full: the first, the 2 latest, and the 13 that score highest in the compressed branch.
- **Window.** The last 512 tokens are read.

"Native" means trained that way from the start. Earlier methods made a finished model sparse afterwards. NSA's authors argue that this pulls a model away from what it learned ([§2.2](https://arxiv.org/html/2502.11089v2#S2.SS2)). Their own model has 27 billion parameters and was trained with NSA from the start. On average across their tests, it matched or beat the same model with full attention.

It was also much faster. At 64K tokens, its attention ran 9.0 times faster when processing a sequence, and 6.0 times faster when learning from one. Writing a token needed 11.6 times less data from memory ([§5](https://arxiv.org/html/2502.11089v2#S5)).

Why does the window get a branch of its own? Recent tokens are the easiest thing to learn from. Mixed in with the rest, they can take over, and then the other branches never learn ([§3.3.3](https://arxiv.org/html/2502.11089v2#S3.SS3.SSS3)).

DeepSeek-V3.2 took a simpler route, and later models build on it. Its DeepSeek Sparse Attention, or DSA, keeps an entry for every token and adds a small scorer, the **lightning indexer**. For each new token, the indexer scores every earlier one. The main attention then reads only the 2,048 entries with the highest scores ([V3.2 report, §2.1](https://arxiv.org/html/2512.02556v1#S2.SS1)).

The indexer is a small attention of its own. It has 64 heads, each with a query of 128 numbers. For this, every token also stores an **index key** of 128 numbers.

To score an earlier token, each head compares its query with that token's index key. Negative results are set to zero, a step called ReLU that V3.2 chose for speed. Then each head's result is multiplied by a weight that the new token sets for that head, and all heads are added up.

That's 64 × 128 = 8,192 multiplications per earlier token. Reading an entry costs far more. V3.2's main attention has 128 heads, and each compares 576 numbers and collects 512. That makes 139,264 multiplications, 17 times as many. The indexer also works in FP8, at 1 byte per number ([chapter 5](05-the-machine.md)).

### Teaching the indexer

How does the indexer learn what to choose? Whether a token is among the top 2,048 is a yes-or-no decision. The usual training signal says how wrong the model's next token was. It can't tell the indexer which of the tokens it left out it should have chosen. So V3.2 trains the indexer separately, to predict where the main attention puts its weight ([§2.1.1](https://arxiv.org/html/2512.02556v1#S2.SS1.SSS1)).

V3.2 started from a finished model, DeepSeek-V3.1-Terminus, and added the indexer in two stages:

1. **Warm-up.** Attention stays full, and everything except the indexer is frozen. For each token, the main attention's weights are added up over all its heads and scaled to a sum of 1. That's the target: how much this token draws on each earlier one. Softmax turns the indexer's scores into weights as well, and these learn to match the target. A quantity called KL divergence measures the gap. This took 1,000 steps of 16 sequences of 128K tokens, 2.1 billion tokens in all.
2. **Sparse training.** The main attention switches to the 2,048 chosen entries, and the whole model trains. The indexer keeps learning towards the same target, now only over the entries it chose. Its loss trains only the indexer, and the usual loss trains only the rest. This took 15,000 steps of 480 sequences of 128K tokens, 943.7 billion tokens.

V4 and V4.1 don't say how their indexers learn ([What isn't public](#what-isnt-public)).

### Merging neighbours

V3.2 reads 2,048 entries per token, but it still stores one for every token, and its indexer still scores them all. DeepSeek-V4 cuts both by merging: every m tokens become one entry before anything is stored ([V4 report, §2.3.1](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS1)). The report calls this compression, and m is the **compression ratio**.

A merge is a weighted average, with its own set of weights for each of the 512 numbers. Each token makes two lists of 512 from its vector: a candidate entry, and a list of scores. Number by number, softmax turns the scores of the m tokens into weights that add up to 1. The merged entry takes that mixture of their candidates. Here's a small example, with m = 2 and lists of 3 numbers:

| | Number 1 | Number 2 | Number 3 |
|---|---|---|---|
| Token A's candidate | 6 | 0 | 4 |
| Token B's candidate | 2 | 8 | 0 |
| Weights for A and B | ¾ and ¼ | ¼ and ¾ | ½ and ½ |
| Merged entry | 5 | 6 | 2 |

*Softmax turns two scores that differ by about 1.1 into weights of ¾ and ¼.*

The first number comes mostly from token A and the second mostly from token B. So the merged entry can keep from each token what its scores mark as worth keeping. In V4.1, the candidates and the scores come from two matrices of 5,120 × 512 numbers, learned with the rest of the model. The merged entry is then normalised with RMSNorm, like any other entry.

V4 merges in two kinds of layer ([§2.3.1](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS1), [§2.3.2](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS2)):

- **Compressed Sparse Attention**, or CSA, merges every 4 tokens and then uses a lightning indexer to choose 512 entries. Each token makes two candidates, each with its own list of scores. One pair is for the entry of its own group, the other for the entry after it. So each entry draws on 8 tokens, its own 4 and the 4 before. The indexer's keys come from a second, smaller merge of the same kind.
- **Heavily Compressed Attention**, or HCA, merges every 128 tokens, without overlap, and doesn't choose. Every entry is read. Even a million tokens make only 8,192 of them.

In both, each place in a group also has a learned bias, added to its scores: 8 places in CSA and 128 in HCA.

Figure 8.2 shows which tokens feed each entry, in V4 and in V4.1.

![Figure 8.2. Which tokens feed each entry, for the first 16 tokens of a session. V4.1 with m = 1: one entry per token. V4.1 with m = 2: one entry per pair. V4's CSA, with m = 4: each entry draws on 8 tokens, its own 4 and the 4 before, so neighbouring entries overlap. V4's HCA, with m = 128: one entry for the first 128 tokens, of which 16 are shown. A dot marks the position each entry is given, which is that of the first token in its group.](figures/08-2-which-tokens-feed-an-entry.svg)

*Figure 8.2. Which tokens feed each entry.*

Both kinds of layer also keep the window of the last 128 tokens. Why is it needed? A merged entry can only be read once all its tokens have arrived. Without a window, a token couldn't see its own neighbours. vLLM's write-up on V4 gives an example. In an HCA layer, the token at position 100 can't see any merged entry at all, because the first one covers positions 0 to 127 ([vLLM](https://vllm.ai/blog/2026-04-24-deepseek-v4#implementation-details-why-the-short-sliding-window-is-needed)). The V4 report adds that recent tokens usually matter most ([§2.3.3](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS3)).

DeepSeek-V4-Flash has 43 layers. The first 2 have only a window ([§4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1)). This book calls the other 41 long-range layers. They alternate, starting with CSA, which makes 21 CSA layers and 20 HCA layers ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)).

### V4.1: smaller groups, simpler merges

V4.1 keeps the shape of CSA and drops HCA. Its version, CSA2, merges fewer tokens and merges them more simply ([V4.1 report, §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)):

- Every long-range layer reads 512 chosen entries. No layer reads a whole store.
- The 18 long-range layers in the first half of the network merge every 2 tokens. The 20 in the second half don't merge at all: m = 1, one entry per token ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).
- Groups no longer overlap, and the learned biases for places in a group are gone.
- Index keys no longer come from a second merge. Each is worked out from its merged entry, with 512 numbers squeezed to 128.
- The indexer has 32 heads instead of 64.

Why change the merge and the index keys? The report gives one reason: it makes the model simpler to build and faster to train.

Merging fewer tokens keeps more detail, but stores more entries. V4.1 makes up the difference elsewhere. Only 4 of its 40 layers build stores, and the others share them ([chapter 10](10-fewer-layers-that-store.md)). The stores are kept in FP4, at half a byte per number ([chapter 11](11-fewer-bits.md)).

### What one new token reads

Back to Figure 8.1. In a V4.1 layer that merges pairs, a new token reads two sets of entries. From the window come the last 128 tokens, each in full. From the store come the 512 merged entries that the indexer scores highest. One softmax runs over all 640, together with the sink described below. How much that saves depends on the length of the session:

| Session | 1,000 tokens | 100,000 tokens | 1,048,576 tokens |
|---|---|---|---|
| Entries in the store | 500 | 50,000 | 524,288 |
| Entries the indexer scores | 500 | 50,000 | 524,288 |
| Entries read | 628 | 640 | 640 |

*Calculated, for one layer with m = 2. A short session has fewer than 512 merged entries, and all of them are read.*

The reading stops growing. The scoring doesn't. The indexer spends 32 heads × 128 = 4,096 multiplications on each entry, 16 times less than reading it. But at a million tokens, it scores all 524,288 entries. That's 2.1 billion multiplications, 51 times what the main attention spends on its 640. In a layer that doesn't merge, scoring costs twice as much again.

Chapter 10 shows how V4.1 brings that down. Most layers reuse another layer's choice, and later layers search only where an earlier one found something.

### The sink

With only 640 entries in view, a head may find nothing it needs. But softmax weights always add up to 1, so the head has to take something anyway.

StreamingLLM, a study from 2023, found how trained models deal with this. They park unneeded weight on the first few tokens of the text, which every later token can see ([§3.1](https://arxiv.org/html/2309.17453v4#S3.SS1)). A window that drops those tokens breaks the model, and keeping just 4 of them beside the window repairs it. The authors call these tokens **attention sinks**.

V4 builds the sink in. Each head has one learned score, its sink, which joins the softmax as if it were one more entry. But nothing is collected from it, and the weight it takes is dropped ([V4 report, §2.3.3](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS3)). So a head's weights on real entries can add up to less than 1, even close to 0.

The report credits both StreamingLLM and OpenAI's gpt-oss models for the idea. In V4.1, the sinks are 64 numbers per layer, the `attn_sink` of chapter 7.

### Positions for merged entries

Chapter 7 put position into the last 64 of the 512 numbers, with RoPE. A merged entry stands for several tokens, so which position does it get? V4 and V4.1 give it the position of the first token in its group: entry j gets position j × m ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L753)). The merge happens before the rotation, so the candidates carry no position of their own. In V4, the learned biases told the merge where each token sat in its group. V4.1 does without them.

### Positions up to a million tokens

RoPE rotates the 64 position numbers as 32 pairs, each at its own speed ([chapter 4](04-the-transformer.md)). The fastest pair turns a full circle every 6.3 tokens, and each one after it turns more slowly than the one before. By how much depends on a value called the base. In V4.1's long-range layers, the base is 160,000. So each pair turns about 1.45 times more slowly than the one before, and the slowest takes 691,307 tokens to turn once.

A model only learns the angles it meets in training. For most of its pre-training, V4.1 read sequences of 64K tokens. It moved to a million only for the last 11T of its 45T tokens ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). In 65,536 tokens, the slowest pair turns less than a tenth of a circle. Positions further on would show the model angles it had rarely or never seen.

**YaRN**, published in 2023, is a standard way to handle this ([§3.2](https://arxiv.org/html/2309.00071v2#S3.SS2)). It looks at how many times each pair turns within the training length:

- Pairs that turn more than 32 times have met every angle many times over, so they keep their speed.
- Pairs that turn less than once are slowed by a fixed factor, here 16. A million tokens then turns them no further than 65,536 tokens did before.
- Pairs in between get a blend of the two.

In V4.1's long-range layers, that leaves 16 pairs as they were, slows 7 by 16 times and blends 9 (Figure 8.3). And 65,536 × 16 = 1,048,576, exactly the longest session V4.1 accepts.

![Figure 8.3. How many tokens each of the 32 position pairs in V4.1's long-range layers takes to turn once, on a log scale. Before YaRN, this runs from 6.3 tokens for pair 0 to 691,307 for pair 31. Pairs 0 to 15 turn more than 32 times within the training length of 65,536 tokens and are left as they were. Pairs 25 to 31 turn less than once and are slowed 16 times, so the slowest takes 11 million tokens per turn. Pairs 16 to 24 are blended.](figures/08-3-position-pairs.svg)

*Figure 8.3. The 32 position pairs before and after YaRN.*

YaRN has a second part, a temperature that scales up every score before the softmax ([§3.4](https://arxiv.org/html/2309.00071v2#S3.SS4)). DeepSeek-V3.2's code applies it. With V3.2's factor of 40, it multiplies the scores by 1.87 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/inference/model.py#L536)). The code of V4 and V4.1 leaves it out. Neither report mentions YaRN at all. It appears only in the settings and the code.

The base differs between layers. The 2 layers with only a window use 10,000 and no YaRN, since they never look more than 128 tokens back. Every long-range layer uses 160,000, set by `compress_rope_theta`. A comment in the code gives a reason. A merged entry stands for several tokens, so the positions of merged entries are further apart ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L85)).

That doesn't explain everything. V4.1 also uses 160,000 in the 20 layers that don't merge. And in every long-range layer, the [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L681) uses it for the queries and the window entries as well, not only for merged entries.

### Training with sparse attention

V4 read its first 1T tokens with full attention. It switched to sparse attention once its training sequences reached 64K tokens, after a short stage to warm up the indexer ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). V4.1 had no stage of full attention at all. It trained with sparse attention from its first step, at 64K tokens ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). That's the idea behind NSA, applied to a run of 45T tokens. [Chapter 21](21-the-pre-training-run.md) covers the run.

## The blueprint page

The window, the merge and the indexer of one attention layer of DeepSeek-V4.1-Flash-1214 are on this page. The query, the entry and the output are on [chapter 7's](07-smaller-entries.md#the-blueprint-page). [Chapter 10](10-fewer-layers-that-store.md) says which layers build a store and which borrow one, and [chapter 11](11-fewer-bits.md) gives the number formats.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `sliding_window` | 128 | Tokens each layer keeps in full | Reported |
| `index_n_heads` | 32 | Heads of the indexer | Reported |
| `index_head_dim` | 128 | Numbers in each indexer query and index key | Reported |
| `index_topk` | 512 | Merged entries each token reads | Reported |
| `qk_rope_head_dim` | 64 | Numbers that carry position in each entry, query and index key | In the code |
| `rope_theta` | 10,000 | Base for positions in the 2 window-only layers | In the code |
| `compress_rope_theta` | 160,000 | Base for positions in every long-range layer | In the code |
| `max_position_embeddings` | 1,048,576 | Longest session | In the code |

The reported values are in [V4.1 §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), which also gives each layer its compression ratio. The setting `compress_ratios` lists them:

| Layers | Compression ratio | Status |
|---|---|---|
| 0 and 1 | None: a window only | Reported |
| 2 to 19 | 2 | Reported |
| 20 to 39 | 1 | Reported |
| The 3 layers of the drafter | None: a window only | In the code |

The drafter is in [chapter 28](28-dspark-drafting-ahead.md). YaRN's settings sit together in `rope_scaling`:

| Setting in `rope_scaling` | Value | What it sets |
|---|---|---|
| `rope_type` | yarn | The method |
| `original_max_position_embeddings` | 65,536 | The training length the stretch starts from |
| `factor` | 16 | How much the slowest pairs are slowed |
| `beta_fast` | 32 | Pairs that turn more often than this within 65,536 tokens keep their speed |
| `beta_slow` | 1 | Pairs that turn less often than this are slowed in full |

*Status: in the code. The 2 window-only layers don't use YaRN.*

### Weights

These are the weights of layer 2, which merges pairs, builds its own store and runs its own indexer.

| Weight | From and to | Numbers |
|---|---|---|
| `compressor.wkv` | 5,120 → 512 | 2,621,440 |
| `compressor.wgate` | 5,120 → 512 | 2,621,440 |
| `compressor.norm` | 512 | 512 |
| `indexer.wq_b` | 1,280 → 32 × 128 | 5,242,880 |
| `indexer.weights_proj` | 5,120 → 32 | 163,840 |
| `indexer.wk` | 512 → 128 | 65,536 |
| `indexer.k_norm` | 128 | 128 |
| **Total** | | **10,715,776** |

*Names and shapes: in the code. Counts: calculated.*

That adds 8% to the 126.6 million weights in chapter 7's table. `compressor.wkv` makes the candidates and `compressor.wgate` the scores. Layer 20 doesn't merge, so it has no scores to make and no `compressor.wgate`. That leaves it with 8,094,336 weights. The indexer's queries start from the same 1,280 numbers as the main queries, so the indexer needs no narrow middle of its own.

### Order of steps

Status: in the code, from [`Compressor`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L429), [`Indexer`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L488) and `Attention` in `inference/model.py`. The steps are for one token at position *t* in layer 2, where m = 2. They start from its vector *x*, 5,120 numbers, and from *u*, the 1,280 numbers of chapter 7's step 1.

1. **Window.** Make the token's entry and put it in slot *t* mod 128 of the window (chapter 7, steps 4 and 5).
2. **Candidate and scores.** Multiply *x* by `compressor.wkv` to get a candidate of 512 numbers, and by `compressor.wgate` to get 512 scores. If *t* is the first token of its pair, hold both and go to step 6.
3. **Merge.** The pair is complete. It becomes entry *j*, where *j* is *t* ÷ 2 rounded down, covering tokens 2*j* and 2*j* + 1. For each of the 512 numbers, apply softmax to the pair's two scores and mix the two candidates with the weights. Apply RMSNorm (`compressor.norm`).
4. **Index key.** Multiply the merged entry by `indexer.wk` to get 128 numbers, and apply RMSNorm (`indexer.k_norm`). Rotate the last 64 for position 2*j*, and store the key in FP4.
5. **Store the entry.** Rotate the last 64 numbers of the merged entry for position 2*j* and store it in FP4. Step 4 comes first because the index key is made from the entry before it's rotated.
6. **Index queries.** Multiply *u* by `indexer.wq_b` to get 32 queries of 128. Rotate the last 64 of each for position *t* and round them to FP4.
7. **Head weights.** Multiply *x* by `indexer.weights_proj` to get one weight per indexer head, and divide them by 64, which is √128 × √32.
8. **Score.** Take every entry whose pair is complete. For each head, take the dot product of its query with the entry's index key, and set it to 0 if it's negative. Multiply it by the head's weight, and add up over the 32 heads.
9. **Choose.** Keep the 512 entries with the highest scores, or all of them if there are fewer.
10. **Attend.** Run chapter 7's steps 6 to 10 over the window's entries and the chosen ones together, with one softmax that includes each head's sink.

In layer 20, where m = 1, step 2 makes only the candidate and step 3 only normalises it.

### Formulas

The same steps again. Here, `*` multiplies two lists number by number, `rot(t, v)` rotates the last 64 numbers of `v` for position `t`, and `round4` rounds to FP4:

```text
c_t   = x_t · Wc,   z_t = x_t · Wg                     512 each
e_j   = RMSNorm(Σ softmax(z) * c)                      over tokens 2j and 2j+1
k_j   = round4(rot(2j, RMSNorm(e_j · Wk)))             128, stored
ê_j   = round4(rot(2j, e_j))                           512, stored

q_h   = round4(rot(t, (u · WqI)_h))                    32 × 128
w_h   = (x_t · Ww)_h / 64                              32
I_j   = Σ_h w_h · max(0, q_h · k_j)                    every j with 2j + 1 ≤ t
S_t   = the 512 values of j with the highest I_j
view  = window entries of tokens t − 127 to t, and ê_j for every j in S_t
```

### What is stored

| Layer type | Model | Compression ratio | Bytes per entry, with index key | Bytes per token |
|---|---|---|---|---|
| Every token, with indexer | V3.2 | 1 | 656 + 132 | 788 |
| CSA | V4-Flash | 4 | 584 + 68 | 163 |
| HCA | V4-Flash | 128 | 584 | 4.6 |
| CSA2, m = 2 | V4.1-Flash | 2 | 288 + 68 | 178 |
| CSA2, m = 1 | V4.1-Flash | 1 | 288 + 68 | 356 |

*Layouts: in the code, and in [FlashMLA's notes](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L137) for V4-Flash's 584 bytes. Bytes per token: calculated, for one layer that stores. Each window adds a fixed 128 entries per layer: 584 bytes each in V4-Flash, 528 in V4.1.*

The index keys are 128 numbers. V3.2 stores them in FP8 with one 4-byte scale, which makes 132 bytes. V4-Flash and V4.1 store them in FP4. That's 64 bytes, and a 1-byte scale for every run of 32 brings it to 68.

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Layers that read a long-range store | 41 of 43 | 38 of 40 |
| Compression ratios | 4 and 128 | 2 and 1 |
| Tokens feeding each entry | 8 in CSA, overlapping, and 128 in HCA | 2 or 1, no overlap |
| Learned biases for places in a group | Yes | No |
| Index keys made from | A second merge of the token vectors | The merged entry |
| Indexer heads | 64 | 32 |
| Layers that read every entry in their store | 20 | None |
| Sparse attention in pre-training | After 1T tokens of full attention | From the first step |

*Status: in the code, except the last row, which is reported.*

## The reader's check

Rebuild the cache of DeepSeek-V4-Flash, in bytes per token. It takes three facts from [its released files](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L279):

- Of its 43 layers, 2 keep only a window, which has a fixed size and doesn't count here. Of the other 41, 21 merge every 4 tokens and 20 merge every 128.
- Each merged entry holds 448 numbers in FP8, at 1 byte each, with a 1-byte scale for every run of 64. The other 64 numbers, which carry position, are in BF16, at 2 bytes each.
- The 21 layers that merge 4 tokens also store an index key: 128 numbers in FP4, at half a byte each, with a 1-byte scale for every run of 32.

Try it before reading on.

| Part | Working | Bytes |
|---|---|---|
| Entry | 448 + 448 ÷ 64 + 64 × 2 | 583 |
| Index key | 128 ÷ 2 + 128 ÷ 32 | 68 |
| 21 layers, one entry per 4 tokens | 21 × (583 + 68) ÷ 4 | 3,417.75 |
| 20 layers, one entry per 128 tokens | 20 × 583 ÷ 128 | 91.09 |
| All 41 | | **3,508.84** |

[Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1) gives 3,514 bytes per token, about 5 more. Where do they come from? From the way an entry is laid out in memory. DeepSeek's notes for FlashMLA, its attention code for GPUs, give V4's entry as 584 bytes. The 7 scales are stored in 8 bytes, and the eighth is padding ([FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L137)). With 584:

| Part | Working | Bytes |
|---|---|---|
| 21 layers | 21 × (584 + 68) ÷ 4 | 3,423 |
| 20 layers | 20 × 584 ÷ 128 | 91.25 |
| All 41 | | **3,514.25** |

That matches the published 3,514.

**Where the saving came from.** V4-Flash's cache is 13.7 times smaller than V3.2's, and merging did most of it:

| From V3.2 to V4-Flash | Effect on the cache |
|---|---|
| Entries stored per token, over all layers, 61 to 5.41 | ÷ 11.3 |
| Bytes per stored entry with its index key, 788 to 650 | ÷ 1.21 |
| Together | ÷ 13.7 |

*Calculated. 5.41 is 21 ÷ 4 + 20 ÷ 128, and 650 is 3,514.25 ÷ 5.41.*

**A second check.** The V4 report compares its cache with that of a common design: grouped-query attention with 8 groups, heads of 128 numbers and BF16. At a million tokens, V4's cache is about 2% of that ([§2.3.4](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS4)). With V4-Flash's 43 layers, the common design stores 43 × 8 × 2 × 128 × 2 = 176,128 bytes per token. And 3,514 is 2.0% of it.

## What isn't public

- **Why the long-range layers use a base of 160,000**, and why V4.1 also uses it in layers that don't merge. The code's comment explains it only for merged entries.
- **How YaRN fits into training.** Neither report mentions it. V4.1 trained at 64K tokens and moved to a million at 34T tokens, which matches a factor of 16. The report doesn't say when the stretch was switched on, or why YaRN's temperature was left out.
- **How V4 and V4.1 train their indexers.** Only V3.2 describes a method. V4's report mentions a warm-up stage for the indexer without saying how it works, and V4.1's says only that sparse attention was trained from the start.
- **How the sizes were chosen:** the window of 128, the 512 entries read, merging 2 tokens and 1 after V4's 4 and 128, and the indexer's 32 heads.

## Next

A new token now reads at most 640 entries in each layer, however long the session. But every token of a prompt still has to pass through all 40 layers, and an agent reads far more than it writes. [Chapter 9](09-reading-with-half-the-network.md) shows how V4.1 reads most of a prompt with half of its layers.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.3.1 to §2.3.4, §4.2.1, §4.2.2 | CSA, HCA, the window, the sink, the 2% comparison, training | `deepseek2026v4` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.3, §4.2.1, §4.2.2, Figure 1 | CSA2, V4.1's sizes and training, V4-Flash's cache | `deepseek2026v41` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, weights, order of steps | `deepseek2026v41flash1214` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4's layers and merge, for the comparison and the reader's check | `deepseek2026v4flash` |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | V4's entry of 584 bytes | `deepseek2025flashmla` |
| [DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556), §2.1 | DSA and how its indexer was trained | `deepseek2025v32` |
| [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) | YaRN's temperature in V3.2 | `deepseek2025v32exp` |
| [Native Sparse Attention](https://arxiv.org/abs/2502.11089) | Sparse attention trained from the start | `yuan2025nsa` |
| [DeepSeek V4 in vLLM](https://vllm.ai/blog/2026-04-24-deepseek-v4) | Why the window is needed | `vllm2026v4` |
| [Mistral 7B](https://arxiv.org/abs/2310.06825) | The sliding window | `jiang2023mistral` |
| [StreamingLLM](https://arxiv.org/abs/2309.17453) | Attention sinks | `xiao2023streaming` |
| [YaRN](https://arxiv.org/abs/2309.00071) | Stretching positions | `peng2023yarn` |
