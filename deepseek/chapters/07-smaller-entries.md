# 7. Smaller entries: from multi-query attention to MLA

*Part II, A smaller memory. First draft, 15 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

As a model reads, it stores a record of every token, and in a long session that record can outgrow the GPU it runs on. This chapter is about the size of one entry in that record. It follows DeepSeek from 2,048 numbers per entry in DeepSeek-V1 67B to 512 in DeepSeek-V4.1-Flash-1214, and shows what each step saves and what it costs.

**New to this?** Read from the top. The chapter uses queries, keys and values from [chapter 4](04-the-transformer.md) and number formats from [chapter 5](05-the-machine.md), and recalls each one where it's first needed.

**Already know MLA?** Start at [the blueprint page](#the-blueprint-page). It flags a step that V4's report describes and V4.1's code leaves out.

## The problem

An agent is fixing a bug. It has opened source files, run the tests and read the logs, and its session now holds 100,000 tokens, about the length of a short novel. To write its next word, the model has to take all of that into account.

It doesn't read the session again for every word. When a token first arrives, each layer of the network works out two lists of numbers for it:

- a **key**, which later tokens compare themselves with to decide how much this token matters to them
- a **value**, which is what they take from this token if it does

Each new token brings a third list, its **query**, and compares it with the keys of the tokens before it. A token's key and value never change once they've been worked out, so the model stores them and looks them up. That store is the **KV cache**: K for keys, V for values. In this book, what one layer stores for one token is called an **entry**.

Entries add up. DeepSeek-V1 67B, where this story starts, stores 389,120 bytes for each token, counted over all 95 of its layers. At that rate the agent's session takes 38.9 GB. An H100, a common data-centre GPU, has [80 GB of memory](https://jax-ml.github.io/scaling-book/gpus/#summary-of-gpu-specs). Two such sessions would nearly fill it, with the model itself still to load.

Later DeepSeek models need far less:

| Model | Cache per token | 100,000 tokens | 1,048,576 tokens |
|---|---|---|---|
| DeepSeek-V1 67B, 2023 | 389,120 bytes | 38.9 GB | 408 GB |
| DeepSeek-V3.2, 2025 | 48,068 bytes | 4.8 GB | 50.4 GB |
| DeepSeek-V4-Flash, April 2026 | 3,514 bytes | 351 MB | 3.7 GB |
| DeepSeek-V4.1-Flash, September 2026 | 890 bytes | 89 MB | 933 MB |

*The bytes per token are reported, in [Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1). The totals are calculated. Some of them show what a layout would need, not a session anyone could run: V1 stopped at 4,096 tokens, and of these four only V4 and V4.1 accept a million.*

On V4.1-Flash the agent's session fits in 89 MB. This chapter and the four after it explain how.

### Why storage now matters more than calculation

Holding the cache in GPU memory is only the first cost. Caches are also saved to ordinary memory and SSDs, so that the next request in a session doesn't have to read everything again, and they are moved between machines. The V4.1 report counts all of these as limits on what a system can serve: GPU memory for the caches in use, SSDs and ordinary memory for the saved ones, and the links between them for moving caches around ([§1](https://arxiv.org/html/2609.19969v1#S1)).

Calculation used to be the bigger worry, because every new token was compared with every earlier one. Sparse attention, the subject of [chapter 8](08-fewer-entries.md), removed most of those comparisons. The storage stayed.

### Four numbers to multiply

The cache needed for each token of a session is a product of four numbers:

> **layers that store** × **entries per token** × **numbers per entry** × **bytes per number**

For V1 67B that's 95 × 1 × 2,048 × 2 = 389,120 bytes.

Because the four multiply, so do the savings: halve any two, and the cache shrinks to a quarter. The V4.1 report names the first three as the directions open to a designer ([§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)) and deals with number formats separately ([§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)). Part II takes them one at a time:

| | V1 67B | V4.1-Flash | Covered in |
|---|---|---|---|
| Numbers per entry | 2,048 | 512 | This chapter |
| Entries per token | 1 | 0.625 on average: 0.5 in three storing layers, 1 in the fourth | Chapter [8](08-fewer-entries.md) |
| Layers that store | All 95 | 4 of 40 | Chapters [9](09-reading-with-half-the-network.md) and [10](10-fewer-layers-that-store.md) |
| Bytes per number | 2 | Just over ½ | Chapter [11](11-fewer-bits.md) |

*V4.1's four numbers give 720 bytes. The other 170 of its 890 are a small search key stored with each entry (chapter 8). All 40 of its layers also keep the last 128 tokens in full. That takes a fixed 2.7 MB, however long the session gets, so it isn't part of the 890.*

## How it works

Figure 7.1 shows the whole route. One square stands for 64 numbers, and each group of squares is one entry: everything that one layer stores for one token.

![Figure 7.1. One entry under five designs, drawn to scale with one square for every 64 numbers. A key and value per head: 256 squares. Shared in 8 groups, as in DeepSeek-V1 67B: 32 squares. Shared by all heads: 4 squares. MLA, as in DeepSeek-V2, V3 and V3.2: 9 squares, one of them a separate position key. One entry for both jobs, as in DeepSeek-V4 and V4.1: 8 squares, with position inside the last one.](figures/07-1-entry-sizes.svg)

*Figure 7.1. One entry under each design, to scale.*

### A key and a value for every head

Attention is divided into **heads** that work side by side. Each has its own queries, keys and values, so each can learn to look for something different. V1 67B has 64 heads, and each of its queries, keys and values is 128 numbers long.

In the plainest design, **multi-head attention**, every head stores its own key and value. One entry is then 64 heads × 2 lists × 128 numbers = 16,384 numbers, the large block in Figure 7.1. In BF16, a format that uses 2 bytes per number, that's 32,768 bytes per token in every layer.

### Sharing keys and values

V1 67B doesn't store that much, because its heads share. Noam Shazeer proposed the extreme version of this in 2019: keep all the queries, but let every head use the same key and the same value ([§3](https://arxiv.org/html/1911.02150v1#S3)). This is **multi-query attention**. The heads still ask different questions, but they all read the same notes. An entry drops to 256 numbers, 64 times smaller.

The cost is quality. Shazeer's own tests showed a slight loss. DeepSeek found a larger one when it trained three models of about 7 billion parameters. They were alike except for this choice and the number of layers, which was adjusted to keep their sizes equal ([V2 report, Appendix D.1](https://arxiv.org/html/2405.04434v5#A4.SS1)):

| Test, % correct | One key and value for all heads | One for each of 8 groups | One for every head |
|---|---|---|---|
| BBH | 33.2 | 35.6 | 37.0 |
| MMLU | 37.9 | 41.2 | 45.2 |
| C-Eval | 30.0 | 37.7 | 42.9 |
| CMMLU | 34.6 | 38.4 | 43.5 |

*Four sets of test questions. [Chapter 29](29-measuring-the-model.md) covers what such scores can and can't show.*

The middle column is **grouped-query attention**, a compromise published in 2023 ([§2.2](https://arxiv.org/html/2305.13245v3#S2.SS2)). The heads are split into groups, and each group shares one key and one value. Its authors found quality close to the full design. In DeepSeek's test it lands about halfway.

V1 67B uses 8 groups of 8 heads, so its entry is 8 groups × 2 lists × 128 numbers = 2,048 numbers. That's the 2,048 in the formula above and the second row of Figure 7.1.

Sharing is a straight trade. The fewer keys and values a model keeps, the smaller its cache and the weaker its results.

### Storing a summary instead

DeepSeek-V2 found a way around that trade in 2024, with **Multi-head Latent Attention**, or MLA.

Start with how much a key and a value can say. V2 has 128 heads, so a full set of keys and values for one token is 32,768 numbers in each layer. But every one of them is calculated from the same 5,120 numbers: the token's vector, the list that stands for the token as it enters the layer. The matrices that do this are the same for every token. (A matrix is a grid of learned numbers that turns one list into another.) So the 32,768 numbers can't say anything about the token that wasn't already in the 5,120. Storing the vector itself, and working out keys and values from it when they're needed, would already be 6.4 times smaller.

MLA goes further. It squeezes the 5,120 numbers to 512 and stores only those ([V2 report, §2.1.2](https://arxiv.org/html/2405.04434v5#S2.SS1.SSS2)). Three matrices do the work:

1. **Squeeze.** The token's vector, 5,120 numbers, becomes the entry, 512 numbers. Only this is stored.
2. **Expand to keys.** The entry becomes a key of 128 numbers for each of the 128 heads.
3. **Expand to values.** The entry becomes a value of 128 numbers for each head.

The matrices are learned along with the rest of the model, so training decides what the 512 numbers keep. The paper calls the squeezed list a *latent* vector, which is where the name comes from.

The difference from multi-query attention is that each head still gets a key and a value of its own. They just have to come from the same 512 numbers.

### Leaving it packed

An entry stored this way is small, but it has to be expanded before it can be used. For each new token, that would mean expanding the entries of all 100,000 tokens before it, in every layer. For the keys of one head in one layer, that's 512 × 128 = 65,536 multiplications per entry, or 6.6 billion to get through the session once. The next token would need all of it again.

Changing the order of the multiplications avoids all of it. A small example shows how. Say an entry holds 2 numbers, (2, 1), and a matrix with the rows (1, 0), (3, 1) and (0, 2) expands it to a key of 3 numbers. The new token's query is (1, 1, 2). To compare two lists, multiply them number by number and add up the results. This is called a dot product, and the total is the score.

![Figure 7.2. Two routes to the same score. Route 1 expands the entry (2, 1) into the key (2, 7, 2) and compares it with the query (1, 1, 2), giving 13. This has to be repeated for every stored entry. Route 2 folds the matrix into the query, giving (4, 5), and compares that with the entry (2, 1), also giving 13. The folding is done once for each new token.](figures/07-2-two-routes.svg)

*Figure 7.2. Two routes to the same score.*

- **Route 1: expand the entry.** Each row of the matrix is compared with the entry, which gives the key (2, 7, 2). Comparing that with the query gives 1×2 + 1×7 + 2×2 = 13.
- **Route 2: fold the matrix into the query.** The query is compared with each column of the matrix, which gives (4, 5). Comparing that with the entry as it was stored gives 4×2 + 5×1 = 13.

The two always agree, because in a chain of matrix multiplications it doesn't matter which neighbouring pair is done first. What differs is the work. Route 1 expands every stored entry again for each new token. Route 2 folds once per new token, then uses the entries exactly as they're stored.

Values get the same treatment at the other end. Instead of adding up expanded values, each head adds up the entries themselves and expands the total once.

Route 2 isn't free. Each comparison now covers 512 numbers rather than 128, four times as many. So the better route depends on the job. A model that writes one token at a time is far better off folding. A model that reads a whole prompt at once can expand each entry a single time and use it for every token that follows, so there route 1 does less work. DeepSeek-V3.1-Terminus switched between them: route 1 for training and for reading prompts, route 2 for writing ([V3.2 report, Appendix A](https://arxiv.org/html/2512.02556v1#A1)).

Route 2 also shows what MLA comes down to. Every head compares its query with the same 512 numbers and collects the same 512 numbers. That's multi-query attention again, with one wider entry for all the heads to share. DeepSeek calls it the multi-query mode of MLA.

This time quality held up. DeepSeek trained two pairs of models, of about 16 and 250 billion parameters. In each pair, one model used MLA and the other had a separate key and value for every head. MLA scored higher in 7 of the 8 comparisons, and in the larger pair it did so with 4% of the cache ([V2 report, Appendix D.2](https://arxiv.org/html/2405.04434v5#A4.SS2)).

### Where position goes

One part of the key can't be folded. [Chapter 4](04-the-transformer.md) introduced rotary position embedding, or **RoPE**: before a query meets a key, pairs of numbers in both are rotated by an angle that depends on the token's position, so that the comparison reflects how far apart the two tokens are. The rotation applies to the finished key, so it comes after the expansion, and it's different for every stored token. Folding it into the query would give a different query for each entry, and the saving would be gone.

So MLA handles position separately ([V2 report, §2.1.3](https://arxiv.org/html/2405.04434v5#S2.SS1.SSS3)). Each token gets a second, small key of 64 numbers, calculated straight from its vector, rotated once and stored that way. All the heads share it. Each head then makes two comparisons, one with the entry and one with the position key, and adds the two scores.

That brings an MLA entry to 512 + 64 = 576 numbers, the fourth row of Figure 7.1. V3 uses the same layout, which gives a first published number to rebuild: 61 layers × 576 numbers × 2 bytes = 70,272 bytes per token. DeepSeek's paper on V3's hardware lists [70.272 KB](https://arxiv.org/html/2505.09343v2#S2.T1).

### One entry for both jobs

DeepSeek-V4 makes route 2 the design itself. If a folded query can work directly with the entry, the matrices that expand entries into keys and values can be left out from the start. In V4, each head's query is 512 numbers long, the same as the entry, and is compared with the entry as it is. What the head collects is a mixture of those same entries. One list of 512 numbers is both key and value, for every head ([V4 report, §2.3.1](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS1)).

Seeing this as MLA with the expansion taken out is this book's reading. The V4 report calls it multi-query attention with a shared key and value, and never mentions MLA. But [V4-Flash's code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L437) describes the layer as Multi-head Latent Attention, and the V4.1 report calls the 512 numbers a latent ([§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)).

Position now fits inside the entry. With no matrix between the query and the entry, the entry itself can be rotated, so the separate position key isn't needed any more. V4 rotates the last 64 of the 512 numbers before storing them and leaves the other 448 alone ([V4 report, §2.3.3](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS3)). That's the last row of Figure 7.1.

This has a side effect. Since the entry is also the value, whatever a head collects includes numbers that were rotated to match the position of the token they came from. V4 corrects for this afterwards, by rotating the last 64 numbers of each head's result backwards by the position of the token that is asking. An entry stored at position 90 and read from position 100 ends up rotated by −10. Only the distance is left, which is what RoPE is there to provide.

### What the small entry costs

The price is paid in the parts that aren't stored. With 64 heads of 512 numbers, the queries for one token come to 32,768 numbers, and the results that the heads bring back come to another 32,768. Each is 6.4 times as wide as the token's own vector, which is 5,120 numbers in V4.1. Converting between the two with a single matrix would take 168 million weights in each direction, in every layer.

V4 and V4.1 bring that down in two ways. The figures here are V4.1's:

- **Queries go through a narrow middle.** The token's vector is squeezed to 1,280 numbers, and those are expanded to the full 32,768. That takes 48 million weights, 29% of the single matrix. MLA has done this since V2, where the aim was to save memory during training.
- **Results are projected in groups.** The 64 heads form 8 groups of 8. Each group has its own matrix, which squeezes the group's 4,096 numbers to 1,024. The 8 × 1,024 = 8,192 numbers are then combined into 5,120. That takes 75 million weights, 45% of the single matrix. Without the groups, the first of these two steps would need 268 million on its own.

Figure 7.3 puts the whole step together, with every width to scale. The entries in view are the stored ones that this token is allowed to look at, which [chapter 8](08-fewer-entries.md) covers. Everything in grey is gone once the token has been processed. All that stays is the thin green strip on the right.

![Figure 7.3. V4.1's attention step for one token, with widths to scale. The token's vector, 5,120 numbers, is squeezed to 1,280 and expanded to 64 queries of 512, or 32,768 numbers. Separately, the same vector becomes one entry of 512 numbers, which is stored. The queries are compared with the stored entries, and the heads bring back 64 results of 512, again 32,768 numbers. These are squeezed in 8 groups to 8,192 numbers and combined into 5,120.](figures/07-3-attention-step.svg)

*Figure 7.3. V4.1's attention step for one token, to scale.*

## The blueprint page

This page covers one attention layer of DeepSeek-V4.1-Flash-1214. All 40 layers have these shapes, and so do the 3 blocks of its drafting module ([chapter 28](28-dspark-drafting-ahead.md)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `hidden_size` | 5,120 | Numbers in a token's vector | Reported |
| `num_attention_heads` | 64 | Query heads | Reported |
| `num_key_value_heads` | 1 | One entry, shared by all the heads | In the code |
| `head_dim` | 512 | Numbers in the entry, and in each head's query and result | Reported |
| `qk_rope_head_dim` | 64 | How many of the 512 carry position ([chapter 8](08-fewer-entries.md)) | In the code |
| `q_lora_rank` | 1,280 | Narrow middle for the queries | Reported |
| `o_groups` | 8 | Groups of heads in the output | Reported |
| `o_lora_rank` | 1,024 | Numbers per group after the squeeze | Reported |

The reported values are in [V4.1 §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1). Don't work out the head width by dividing the hidden size by the number of heads, as is often done. That gives 80 here.

### Weights

| Weight | From and to | Numbers |
|---|---|---|
| `wq_a` | 5,120 → 1,280 | 6,553,600 |
| `q_norm` | 1,280 | 1,280 |
| `wq_b` | 1,280 → 64 × 512 | 41,943,040 |
| `wkv` | 5,120 → 512 | 2,621,440 |
| `kv_norm` | 512 | 512 |
| `attn_sink` | One per head ([chapter 8](08-fewer-entries.md)) | 64 |
| `wo_a` | 8 × (4,096 → 1,024) | 33,554,432 |
| `wo_b` | 8,192 → 5,120 | 41,943,040 |
| **Total per layer** | | **126,617,408** |

*Names and shapes: in the code. Counts: calculated.*

None of the matrices has a bias. `wkv`, the one that makes the entry, holds only 2% of the weights. The 4 layers that build a long-range store have a second matrix of the same shape, `compressor.wkv`, for the entries that go into it (chapters [8](08-fewer-entries.md) to [10](10-fewer-layers-that-store.md)).

### Order of steps

Status: in the code, from [`Attention.forward`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L766) in `inference/model.py`. The steps are for one token at position *t*. They start from its vector *x*, 5,120 numbers, already normalised. RMSNorm, RoPE and softmax are explained in [chapter 4](04-the-transformer.md).

1. **Squeeze the query.** Multiply *x* by `wq_a` to get 1,280 numbers, then apply RMSNorm (`q_norm`). The indexer in chapter 8 starts from the same 1,280 numbers.
2. **Expand it.** Multiply by `wq_b` to get 64 queries of 512.
3. **Rotate the queries.** Apply RoPE for position *t* to the last 64 numbers of each.
4. **Make the entry.** Multiply *x* by `wkv` to get 512 numbers, apply RMSNorm (`kv_norm`), then RoPE for position *t* to the last 64.
5. **Round and store it.** The entry goes into the layer's own window, which holds the last 128 tokens. Four of the layers also make entries for the long-range store, with `compressor.wkv` and a normalisation of its own (chapters 8 to 10). The formats are in [chapter 11](11-fewer-bits.md).
6. **Compare.** For each head, take the dot product of its query with every entry in view, and divide by √512.
7. **Turn scores into weights.** Apply softmax over each head's scores, with that head's `attn_sink` as one extra score.
8. **Collect.** Each head adds up the entries in view, using its own weights. The result is 64 lists of 512.
9. **Rotate back.** Undo the rotation for position *t* on the last 64 numbers of each result.
10. **Project.** Multiply each group of 8 heads, 4,096 numbers, by its own part of `wo_a` to get 1,024. Join the 8 groups and multiply by `wo_b` to get 5,120.

The same steps as formulas, where `rot(t, v)` rotates the last 64 numbers of `v` for position `t`:

```text
u    = RMSNorm(x · Wq_a)                           1,280
q_h  = rot(t, (u · Wq_b)_h)                        64 × 512
e_t  = round(rot(t, RMSNorm(x · Wkv)))             512, stored

s_hj = q_h · e_j / √512                            for every entry j in view
a_hj = exp(s_hj) / (exp(sink_h) + Σ_k exp(s_hk))

o_h  = rot(−t, Σ_j a_hj · e_j)                     64 × 512
p_g  = [o_h for the 8 heads in group g] · Wo_a,g   8 × 1,024
y    = [p_1 … p_8] · Wo_b                          5,120
```

The code also rounds the numbers going into each of the five matrices to FP8. The steps leave that out, because it changes the calculation and not the cache. Chapter 11 covers it.

### What is stored

| Design | Used in | Numbers per entry | Bytes per entry | Working |
|---|---|---|---|---|
| A key and value per head | For comparison | 16,384 | 32,768 | 64 × 2 × 128, at 2 bytes |
| Shared in 8 groups | V1 67B | 2,048 | 4,096 | 8 × 2 × 128, at 2 bytes |
| Shared by all heads | For comparison | 256 | 512 | 2 × 128, at 2 bytes |
| MLA | V3 | 576 | 1,152 | 512 + 64, at 2 bytes |
| MLA, mostly FP8 | V3.2 | 576 | 656 | 512 + 16 for scales, then 64 at 2 bytes |
| One entry, mostly FP8 | V4-Flash | 512 | 583 | 448 + 7 for scales, then 64 at 2 bytes |
| One entry, FP4 | V4.1-Flash, long-range store | 512 | 288 | 256 + 32 for scales |

*Layouts: in the code, except V3's, which is reported. Bytes: calculated. The indexers of the last three models keep a small key of their own next to these entries, of 132, 68 and 68 bytes (chapter 8). The entries in V4.1's short windows are in FP8 and take 528 bytes.*

FP8 uses 1 byte per number and FP4 half a byte. Both need scales, small multipliers shared by a run of numbers that bring them back to their real size (chapter 11).

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Numbers in a token's vector | 4,096 | 5,120 |
| Narrow middle for the queries | 1,024 | 1,280 |
| Heads, entry size and output groups | 64, 512 and 8 × 1,024 | The same |
| Each head's query normalised between steps 2 and 3 | Yes | **No** |
| The 64 position numbers in a stored entry | Kept in BF16 | Rounded with the rest |

*Status: in the code.*

The fourth row matters to anyone who works from the V4 report. It lists that normalisation as part of the design, there to keep the scores from growing out of control ([§2.3.3](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS3)). [V4-Flash's code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L498) has it. The code released with V4.1 doesn't, the separate serving code [switches it off](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/hugging_face/config.py#L45), and the V4.1 report doesn't mention the change.

## The reader's check

Rebuild the cache of DeepSeek-V3.2, in bytes per token. It takes a calculator and four facts from [its released files](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/194c67e12b1b0d6df0ef373ddcf215bc84027409/inference/model.py#L498):

- The model has 61 layers, and every layer stores something for every token.
- The 512-number entry is in FP8, at 1 byte per number. Each run of 128 numbers shares one 4-byte scale.
- The 64-number position key is in BF16, at 2 bytes per number.
- A third, small key of 128 numbers helps to choose which tokens are worth looking at. It belongs to the indexer in chapter 8. It's also in FP8, with one 4-byte scale.

Try it before reading on.

| Part | Working | Bytes |
|---|---|---|
| Entry | 512 + 4 × 4 | 528 |
| Position key | 64 × 2 | 128 |
| Indexer key | 128 + 4 | 132 |
| One layer | 528 + 128 + 132 | 788 |
| All 61 layers | 61 × 788 | **48,068** |

[Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1) gives 48,068 bytes per token for V3.2. The exact match also supports the layout itself, which the V3.2 report doesn't spell out.

**Where the saving came from.** V3.2's cache is 8.1 times smaller than V1 67B's, but MLA isn't the only reason:

| From V1 67B to V3.2 | Effect on the cache |
|---|---|
| Numbers per entry, 2,048 to 576 | ÷ 3.56 |
| Bytes per number including scales, 2 to 1.14 | ÷ 1.76 |
| Layers, 95 to 61 | ÷ 1.56 |
| The indexer's extra key, 656 to 788 bytes per layer | × 1.20 |
| Together | ÷ 8.1 |

MLA's own share is the first row. The rest comes from FP8 and from a network with fewer layers, less the cost of the indexer.

**A second check.** The V2 report puts its cut in the cache at 93.3% compared with V1 67B ([§1](https://arxiv.org/html/2405.04434v5#S1)), with each number stored in 6 bits on average ([§3.2.3](https://arxiv.org/html/2405.04434v5#S3.SS2.SSS3)). V2 has 60 layers and the same 576 numbers per entry. 60 × 576 × 6 ÷ 8 = 25,920 bytes per token, against 389,120. That's a cut of 93.3%.

## What isn't public

- **Why V4.1 stopped normalising each head's query.** The report does describe another change to the queries, this one in training: the optimiser now updates each head's query weights separately ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [chapter 18](18-optimisers.md)). It doesn't say whether the two are connected.
- **What the shared entry costs in quality, if anything.** Neither report compares it with MLA's separate keys and values.
- **How the widths were chosen:** 512 for the entry, 1,280 and 1,024 for the narrow middles.

## Next

An entry is down to 512 numbers. But if every layer still stored one for every token, a million-token session would take 21.5 GB on V4.1, even at 1 byte per number. [Chapter 8](08-fewer-entries.md) turns to the second number in the formula, and stores fewer entries.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.3, §2.4.4, §2.5, §4.2.1, Figure 1 | Cache per token, the three directions, V4.1's sizes | `deepseek2026v41` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, weights, order of steps | `deepseek2026v41flash1214` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | Second implementation, used to confirm the missing normalisation | `deepseek2026deepinfer` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.3 | The shared entry, rotating back, grouped output | `deepseek2026v4` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4's settings and code, for the comparison | `deepseek2026v4flash` |
| [DeepSeek-V3.2 report](https://arxiv.org/abs/2512.02556), Appendix A | The two modes of MLA | `deepseek2025v32` |
| [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) | Cache layout for the reader's check | `deepseek2025v32exp` |
| [Insights into DeepSeek-V3](https://arxiv.org/abs/2505.09343), Table 1 | V3's cache per token | `zhao2025insights` |
| [DeepSeek-V2 report](https://arxiv.org/abs/2405.04434), §1, §2.1, §3.2.3, Appendix D | MLA and both quality tests | `deepseek2024v2` |
| [DeepSeek-V1 report](https://arxiv.org/abs/2401.02954), §2.2 | Grouped-query attention in the 67B model | `deepseek2024llm` |
| [Multi-query attention](https://arxiv.org/abs/1911.02150) | Sharing one key and value | `shazeer2019mqa` |
| [Grouped-query attention](https://arxiv.org/abs/2305.13245) | Sharing in groups | `ainslie2023gqa` |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book) | GPU memory | `austin2025scaling` |
| [Su Jianlin on MLA](https://kexue.fm/archives/10091), in Chinese | Cross-check of the fold, read in [machine translation](https://rohin-garg.github.io/kexue-en/translations/translation_10091.html) | `su2024mla` |
