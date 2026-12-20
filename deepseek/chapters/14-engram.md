# 14. Engram: facts in a lookup table

*Part III, The rest of the network. First draft, 17 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

Before layers 1 and 14, DeepSeek-V4.1-Flash-1214 looks things up. **Engram** reads the last few tokens, turns them into row numbers in a large table, and adds what it finds to the four copies of the residual stream, each copy through a **gate** of its own. The two tables, one for each of those layers, hold 196.6 billion parameters, a quarter of the model's, yet each token reads only 48 of their rows. This chapter explains how tokens become row numbers and how the gate decides how much of each lookup to use. It covers what V4.1 changed from the design DeepSeek published, and why rows whose numbers are known before the model runs can wait in slower memory.

**New to this?** Read from the top. [Chapter 3](03-predicting-the-next-token.md) explains tokens, and [chapter 13](13-the-residual-stream.md) the four copies that Engram writes to.

**Already know Engram?** Start at [What V4.1 changed from the paper](#what-v41-changed-from-the-paper), or at [the blueprint page](#the-blueprint-page).

## The problem

Much of what a language model knows comes in fixed runs of tokens: a name like *Alexander the Great*, a phrase like *by the way*, an idiom, a line of boilerplate code. A Transformer has no way to look such a run up. Its first layers rebuild it with computation, combining the tokens step by step until one vector stands for the whole run. The Engram paper puts it this way: Transformers "lack a native primitive for knowledge lookup", so they imitate retrieval with computation ([abstract](https://arxiv.org/abs/2601.07372)).

Mixture of experts ([chapter 12](12-experts.md)) already leaves most parameters idle for any one token, but the experts a token does use compute with every one of their parameters. A table works differently: reading a row costs almost no arithmetic, and rows that aren't read cost nothing at all. The paper calls a table used this way **conditional memory**, a second kind of sparsity next to the experts' conditional computation ([abstract](https://arxiv.org/abs/2601.07372)).

A table of runs raises three problems:

- **Too many runs.** Even after merging tokens that differ only in case or accents, 1214 tells apart 99,092 kinds of token. That allows 9.8 billion pairs and 9.6 × 10¹⁹ runs of four (calculated). No table can give each its own row.
- **Ambiguity.** A run can mean different things in different texts, and runs that share a row mix their meanings. What the table returns has to be checked against the context ([Engram, §2.3](https://arxiv.org/html/2601.07372v2#S2.SS3)).
- **Size.** Tables large enough to matter take GPU memory that the rest of the model and its cache could use. Ideally they would live in slower, cheaper memory without slowing the model down ([§2.5](https://arxiv.org/html/2601.07372v2#S2.SS5)).

## How it works

DeepSeek published Engram in January 2026, with Xin Cheng as first author ([abstract](https://arxiv.org/abs/2601.07372)), together with reference code ([Engram code](https://github.com/deepseek-ai/Engram)). It works on short runs of tokens that end at the current token. A run of n tokens is an **n-gram**, and 1214 looks up the runs of 2, 3 and 4 tokens that end at each position. Runs start at 2 tokens, since a single token already has a vector of its own in the model's token embedding. Figure 14.1 follows one position from its tokens to the copies, and the sections below take each step in turn.

![Figure 14.1. One position's path through Engram before layer 1, for the text of Alexander the Great. At the top, the four tokens of, Alexander, the and Great, the current one, in groups 251, 15,695, 237 and 2,049 after tokeniser compression. Below them, the three runs that end at Great, of 2, 3 and 4 tokens, each giving 8 row numbers. Below that, layer 1's table of 384,006,168 rows of 256 numbers, drawn as a bar split into 24 ranges, with a mark at each of the 24 rows read. The 24 rows, laid end to end, make 6,144 numbers, which a projection of 25,600 by 6,144 turns into a value of 5,120 numbers and 4 keys. On the right, four new copies of the residual stream, each made of the copy as it arrived from layer 0 plus the value times that copy's gate. A note says that each gate compares a copy with its key, and is near 1 where the two agree and near 0 where they point opposite ways.](figures/14-1-tokens-to-copies.svg)

*Figure 14.1. From a run of tokens, to rows of a table, to the four copies of the residual stream.*

### From tokens to runs

Before forming runs, **tokeniser compression** merges tokens whose text is the same once normalised: Unicode's NFKC form, accents stripped, lower case, any run of spaces, tabs and line breaks made a single space, and spaces at the ends removed unless the token is nothing else. So *The*, *the* and *THE* become one token for Engram, though the rest of the model still tells them apart ([Engram, §2.2](https://arxiv.org/html/2601.07372v2#S2.SS2)). 1214's code builds this map from its tokeniser ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py#L17-L61)). Its 129,280 tokens fall into 99,092 groups, 23% fewer (calculated), close to the 23.43% the paper reports for DeepSeek-V3's tokeniser of the same size ([Appendix C](https://arxiv.org/html/2601.07372v2#A3), [Appendix A](https://arxiv.org/html/2601.07372v2#A1)). The code refuses to start if the count differs, because the row numbers depend on it ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py#L143-L146)).

Take the end of *the conquests of Alexander the Great*. Its last four tokens, *of*, *Alexander*, *the* and *Great*, each with its space in front, are tokens 294, 19,737, 270 and 9,327, in groups 251, 15,695, 237 and 2,049 (calculated). At each position, the run of 4 is the current token and the 3 before it, and the runs of 3 and 2 are its last 3 and 2 tokens. Where the text begins, or an image sits among the tokens, every place beyond it is filled with the group of the padding token, token 2, so no run crosses the start of the text or an image. The code keeps the groups of the whole text, so that during generation each new token can find the 3 before it ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py#L159-L175)).

### Several hash heads

**Hashing** turns each run into row numbers. Each layer has 4 fixed odd numbers, one for each place in the run, drawn from a random generator seeded with 10,007 times the layer's number ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py#L64-L83)). The group of each token is multiplied by the number for its place, and the products are combined with XOR, a bitwise operation, one place at a time. After 2, 3 and 4 places, the running value is the mix for the run of that length ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py#L177-L184)). The multipliers are small enough that no product reaches 2⁶³, the limit of a 64-bit integer. The paper calls this a multiplicative-XOR hash ([§2.2](https://arxiv.org/html/2601.07372v2#S2.SS2)).

Each mix then gives 8 row numbers, one for each of 8 **hash heads**: the remainder when the mix is divided by the head's own prime number of rows. Each run length and head owns a range of rows in the layer's table, 24 ranges in all, so each position reads 24 rows ([Engram, §2.2](https://arxiv.org/html/2601.07372v2#S2.SS2), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py#L86-L126)). The primes are the 48 smallest above 16,000,000, from 16,000,057 to 16,000,889, handed out in order and never reused, 24 to each layer. Added up, layer 1's come to 384,006,168 rows and layer 14's to 384,016,682 (calculated), the two values of `engram_num_embeddings` in 1214's configuration. V4.1's report gives the same picture: 8 heads, each with a table of about 16 million rows, all of different prime sizes ([V4.1 report, §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)). In layer 1, the run *the Great* mixes to 155,879,025,071,873,224. Divided by the first prime, 16,000,057, that leaves 10,824,761, so the run reads row 10,824,761 of the table (calculated). Figure 14.2 shows the rest.

![Figure 14.2. Layer 1's table, worked out with the released code's method for the text of Alexander the Great. At the top, the three runs that end at Great, each with its groups and its mix: the Great, groups 237 and 2,049, mix 155,879,025,071,873,224, then Alexander the Great and of Alexander the Great. Below, the table drawn as a bar of 384,006,168 rows split into 24 ranges: 8 heads for runs of 2, 8 for runs of 3 and 8 for runs of 4. Each run's mix fans out to 8 marks, one row in each of its 8 ranges. Below that, the first range enlarged, head 0 for runs of 2, with 16,000,057 rows, a prime number. The mix of the Great divided by 16,000,057 leaves 10,824,761, the row it reads there. Each range starts where the one before it ends, and the 24 primes run from 16,000,057 to 16,000,463. A note says that two runs of the same length with different mixes share at most 2 of their 8 rows, because any 3 of the primes multiply to more than 4 times 10 to the 21st, while two mixes, both below 2 to the 63rd, differ by less than 9.3 times 10 to the 18th.](figures/14-2-hash-heads.svg)

*Figure 14.2. How one layer's table is divided between run lengths and heads.*

Why several heads? A head's 16 million rows face 9.8 billion possible pairs, about 614 for each row (calculated), so runs share rows all the time. But two runs of the same length whose mixes differ can share at most 2 of their 8 rows. To share a row in a head, the difference between their mixes must be a multiple of that head's prime. Any three of the primes multiply to more than 4 × 10²¹, while two mixes, both below 2⁶³, differ by less than 9.3 × 10¹⁸ (calculated). Each layer also has multipliers of its own, so the two tables share out runs differently.

### From rows to the copies

The 24 rows hold 256 numbers each, stored in FP8 with one scale for every 32 numbers ([chapter 11](11-fewer-bits.md)). The code multiplies each block by its scale and lays the rows end to end: 6,144 numbers, 2,048 for each run length ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L296-L325)). One projection, a 25,600 × 6,144 matrix in FP8, turns them into five vectors of 5,120 numbers: a key for each of the four copies, and one value that all four share ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L343-L354)). This is the paper's design for a residual stream of several copies: the table and the value are shared, each copy gets a key of its own, and all five come out of one matrix multiplication ([Engram, §2.4](https://arxiv.org/html/2601.07372v2#S2.SS4)).

The gate compares each copy with its key. Both are scaled to a root mean square of 1, multiplied number by number and by a learned weight, and summed. The sum is divided by √5,120, about 71.6, its square root is taken with the sign kept, and a sigmoid turns it into a gate between 0 and 1 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L356-L362)). Each copy then receives the shared value times its own gate. Image positions get a gate of 0, so images pass through Engram unchanged ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L363-L365)).

This is the paper's context-aware gating. The copy has passed through the layers below and carries context, and the key carries what the table says about the run. Where the two agree, the gate opens, and where they contradict each other, it closes, which holds back lookups that a collision or an ambiguous run has made wrong ([§2.3](https://arxiv.org/html/2601.07372v2#S2.SS3)). A sum of 0, a copy unrelated to its key, gives a gate of 0.50025 (calculated): the code clamps the square-root input to 10⁻⁶ before taking its root. The paper's formula for the gate has no square root, but its reference code takes one ([Engram code](https://github.com/deepseek-ai/Engram/blob/fb7f84a21f91223715394a33a1dc24bbfb7f788e/engram_demo_v1.py#L366-L378)), and a comment in 1214's code says it does so to match the training kernel.

### Where Engram sits

1214 runs Engram before layers 1 and 14 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1264-L1266)). By layer 1, the copies have passed through one layer: one round of attention and one expert layer. The paper found that early is good, but not too early. In its sweep, which counts layers from 1, a single module did best at layer 2, ahead of layer 1, and worse the deeper it went. One round of attention gives the gate enough context, while the module still comes early enough to spare the first layers from piecing runs together. Splitting the same memory over two modules, one early and one later, did better still ([Engram, §6.2](https://arxiv.org/html/2601.07372v2#S6.SS2)). V4.1's report gives a different reason for its choice: layers 1 and 14 balance memory across the stages of the training pipeline ([V4.1 report, §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)). They're also the layers the paper's 27-billion-parameter model used, which the paper calls layers 2 and 15 ([Engram, §4.1](https://arxiv.org/html/2601.07372v2#S4.SS1)).

### What V4.1 changed from the paper

V4 had no Engram. V4.1's report calls its parameters newly introduced ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)), and V4-Flash's configuration has no Engram settings ([V4-Flash `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)). V4.1 follows the paper's design: tokeniser compression, several hash heads, the gate, and a key for each copy. It changes two things ([§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)):

- **No convolution.** The paper adds a short convolution after the gate. The gated values pass through RMSNorm, a causal convolution and a SiLU, and the result is added back. The convolution treats each number on its own and reads 4 positions, the current one and 3 earlier ones, spaced as far apart as the longest run is long ([Engram, §2.3](https://arxiv.org/html/2601.07372v2#S2.SS3)). V4.1 drops it, because its gains don't justify the extra complexity in DeepSeek's serving software. In the paper's own tests, removing it made only a marginal difference ([§6.2](https://arxiv.org/html/2601.07372v2#S6.SS2)).
- **A different optimiser for the tables.** The paper trains its tables with Adam ([§4.1](https://arxiv.org/html/2601.07372v2#S4.SS1)). V4.1 uses a momentum update followed by Sinkhorn balancing, which rescales the rows and columns of the update in turn ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). [Chapter 18](18-optimisers.md) covers it.

The rest is a matter of size: 196.6 billion parameters of tables instead of 5.7 billion, runs of up to 4 tokens instead of 3, and 256 numbers in each row instead of 80 (the table [below](#changed-since-the-paper)). In the paper's small tests, runs of 4 did slightly worse than spending the same memory on runs of 2 and 3, though the paper left open that they help in larger tables ([§6.2](https://arxiv.org/html/2601.07372v2#S6.SS2)). V4.1 also stores both the tables and the projection in FP8 ([V4.1 report, §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)).

### What the paper found

With the total and the active parameters held fixed, the paper moved idle parameters from experts to Engram. The results formed a U: giving Engram 20% to 25% of the idle parameters worked best, and even giving it 60% did about as well as a model with experts alone ([Engram, §3.1](https://arxiv.org/html/2601.07372v2#S3.SS1)). Its 27-billion-parameter model cut its experts from 72 to 55 in each layer to pay for 5.7 billion parameters of tables, which left 74.3% of the idle parameters in the experts ([§4.1](https://arxiv.org/html/2601.07372v2#S4.SS1)). For V4.1, the same split gives the experts 73%: 535.1 billion parameters in the experts a token doesn't use, against 196.6 billion in the tables (calculated). With the rest of the model fixed, adding rows kept lowering the model's validation loss, along a power law ([§3.2](https://arxiv.org/html/2601.07372v2#S3.SS2)).

The paper compared its 27-billion-parameter Engram model with a mixture-of-experts model with the same parameters and the same computation. Engram gained not only on knowledge, 4.0 points on CMMLU, but also on reasoning, 5.0 on BBH and 3.7 on ARC-Challenge, on code, 3.0 on HumanEval, and on mathematics, 2.4 on MATH ([§4.2](https://arxiv.org/html/2601.07372v2#S4.SS2)). Switching the lookups off after training showed where knowledge lives: on factual questions the model kept only 29% to 44% of its scores, against 81% to 93% on reading comprehension, where the answer is in the text ([§6.3](https://arxiv.org/html/2601.07372v2#S6.SS3)). The gates open at the ends of names and set phrases, such as *Alexander the Great*, *the Milky Way* and *By the way*, and on Chinese idioms and historical names ([§6.5](https://arxiv.org/html/2601.07372v2#S6.SS5)).

### Fetching rows ahead of time

The row numbers depend only on the tokens, so they're known before the model runs. 1214's code works them out for every position at the start of the forward pass, before even the embedding ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1253-L1256)). Which experts a token uses can't be known that early, because each expert layer chooses them from the vector that reaches it ([Engram, §2.5](https://arxiv.org/html/2601.07372v2#S2.SS5)). This makes **prefetching** possible: the rows can be copied from slower memory while the GPU works on the layers below Engram. Each token needs 2 × 24 rows of 256 bytes, plus 8 bytes of scales for each row, 12,672 bytes in all, from tables that take 202.8 GB with their scales (calculated).

In DeepSeek's service, the tables sit in host memory, the ordinary memory of the servers, split by rows among a group of GPUs, each keeping its share in its own server. At the start of the forward pass, a kernel issues remote direct memory access (RDMA) reads, which the network card carries out on its own, copying the rows into GPU memory in the background. The scales are small enough to stay in GPU memory. On NPUs, which can't do this yet, all of Engram stays in the accelerator's memory ([Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L81-L87)). DeepInfer, DeepSeek's serving engine, puts Engram's parameters in host memory unless told otherwise, or the accelerator is an Ascend NPU ([code](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/deepseek.py#L517-L522), [code](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/environ.py#L155)), and starts the fetch before the first layer runs ([code](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/deepseek.py#L204-L216)). The report adds that fetching for the first module overlaps with the first Transformer layer ([V4.1 report, §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)). Figure 14.3 shows the timing.

![Figure 14.3. The timing of one forward pass, not to scale. The top lane shows the GPU's work in order: working out the row numbers, the embedding, layer 0, Engram and layer 1, layers 2 to 13, Engram and layer 14, and layers 15 to 39. The bottom lane shows the network card copying rows from host memory into GPU memory, starting once the row numbers are known: first the rows for layer 1, which have the time of the embedding and layer 0 to arrive, then the rows for layer 14, which have 13 layers more. A note says that an expert layer can't be fetched this way, because its experts are chosen from the vector that reaches it, and that in DeepSeek's service the rows come from each server's host memory while the scales are already in GPU memory.](figures/14-3-prefetch-timing.svg)

*Figure 14.3. Fetching rows from host memory while the first layers run.*

The paper measured the cost on dense models of 4 and 8 billion parameters. Each was given a table of 100 billion parameters in host memory, fetched while the first layer ran, and throughput fell by 2.8% at most ([Engram, §6.4](https://arxiv.org/html/2601.07372v2#S6.SS4)). Since a few runs account for most lookups, it also suggests keeping frequent rows in faster memory and rare ones on SSDs ([§2.5](https://arxiv.org/html/2601.07372v2#S2.SS5)). Outside DeepSeek, SGLang can keep the 189 GiB of tables in host memory, which on four GB300 GPUs left 36% more room for the KV cache at about the same decoding speed ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)). vLLM also fetches rows from host memory while the layers before compute ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).

### Training the tables

In training, the tables are split by rows across dedicated groups of GPUs, and the size of a group trades the memory on each GPU against how far each lookup has to travel. The rows for a whole batch are fetched before each pipeline stage starts on it. Gradients for the rows are held until the backward pass of the rest of the model is done, then sent back to the GPUs that own the rows. These transfers, like the fetches, overlap with the work of the vision encoder ([V4.1 report, §3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3), [chapter 20](20-splitting-the-model-across-gpus.md)). Rows travel in FP8 with their scales, straight into the projection.

Adam keeps two running averages for every parameter, which for 196.6 billion parameters takes a great deal of memory. So V4.1 trains the tables, the token embedding and the output head with an update that, like Muon, keeps only one, its momentum, and that DeepSeek found works better than Adam ([V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). Engram's learning rate is 5 times the base rate, as the paper's was for its tables ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). While the model generates answers in reinforcement learning, the tables stay in GPU memory, which avoids running out of host memory as it fragments ([§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)). Megatron-LM's reference branch for V4.1 includes Engram, with its tables split 128 ways by rows and updated with Sinkhorn balancing ([pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)). Miles, which trains V4.1 with reinforcement learning, keeps the tables frozen, in host memory ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)).

## The blueprint page

This page covers Engram in DeepSeek-V4.1-Flash-1214: its settings, the steps for one position, what the tables hold and what changed since the paper. Engram runs twice, before layers 1 and 14, each time with its own table and projection ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1264-L1266)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `engram_layer_ids` | [1, 14] | Layers that Engram runs before, counted from 0 | Reported, and in the code |
| `engram_max_ngram_size` | 4 | Longest run, so runs of 2, 3 and 4 tokens | Reported, and in the code |
| `engram_n_heads` | 8 | Hash heads for each run length | Reported, and in the code |
| `engram_head_dim` | 256 | Numbers in each row | In the code |
| `engram_vocab_size` | 16000000 | Where the search for each head's prime starts | In the code |
| `engram_num_embeddings` | [384006168, 384016682] | Rows in each layer's table | In the code |
| `engram_compressed_vocab_size` | 99092 | Groups after tokeniser compression | In the code |
| `engram_pad_token_id` | 2 | Token that fills places before the start or past an image | In the code |

These settings sit under `text_config` ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The report gives 2,048 numbers for each run length, which with 8 heads makes the 256 of each row, and tables of about 16 million rows ([§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)).

### Order of steps

Status: in the code, from `build_compressed_token_map`, `compute_hash_multipliers`, `EngramLayout` and `NgramHashState` in `inference/engram.py`, and `ParallelEngramEmbedding`, `Engram` and `Transformer` in `inference/model.py`. The steps take one position through one of the two layers.

1. **Compress.** Replace each token by its group, one of 99,092. Mark image tokens, so that no run includes them.
2. **Form runs.** Take the token and the 3 before it. Where the text starts or an image intervenes, use the padding token's group instead, there and at every place before it.
3. **Mix.** Multiply the 4 groups by the layer's 4 odd multipliers, and combine the products with XOR, one at a time. After 2, 3 and 4 products, the running value is the mix for the run of that length.
4. **Address.** Divide each mix by the 8 primes of its run length, and add each remainder to the start of its head's range: 24 row numbers.
5. **Fetch.** Read the 24 rows of 256 FP8 numbers, multiply each block of 32 by its scale, and lay the rows end to end: 6,144 numbers.
6. **Project.** Multiply by the 25,600 × 6,144 matrix, giving 4 keys and 1 value of 5,120 numbers each.
7. **Gate.** For each copy, scale the copy and its key to a root mean square of 1, sum their product weighted by the learned weights, divide by √5,120, and take the signed square root and the sigmoid.
8. **Add** the value times its gate to each copy. Image positions get a gate of 0.

The same steps as formulas, for one position t in one layer:

```text
x[t]      = group of token t, one of 99,092
g[k]      = x[t - k] for k = 0..3, or the padding group past the start or an image
m[n]      = (g[0]·M0) xor (g[1]·M1) ... xor (g[n-1]·M(n-1))     for n = 2, 3, 4
r[n, j]   = m[n] mod p[n, j] + start[n, j]                       j = 0..7, 24 rows
e         = the 24 rows end to end, times their scales           6,144 numbers
k0..k3, v = W · e                                                W is 25,600 × 6,144
s[c]      = sum(R(h[c]) · w[c] · R(k[c])) / sqrt(5,120)          c = 0..3, the copies
a[c]      = sigmoid(sign(s[c]) · sqrt(max(|s[c]|, 1e-6)))         one gate per copy
h'[c]     = h[c] + a[c] · v                                      a[c] = 0 for an image

R(x) = x / sqrt(mean(x²) + 1e-20), and w[c] is the product of the two learned weights.
M0..M3 are odd, from a generator seeded with 10,007 × the layer's number.
p[n, j] are the 48 smallest primes above 16,000,000, handed out in order.
```

### What the tables hold

| Part | Shape | Parameters | Stored as |
|---|---|---|---|
| Table before layer 1 | 384,006,168 × 256 | 98,305,579,008 | FP8, a scale for each 32 |
| Table before layer 14 | 384,016,682 × 256 | 98,308,270,592 | FP8, a scale for each 32 |
| Projection, each layer | 25,600 × 6,144 | 157,286,400 | FP8, a scale for each 32 × 32 |
| Gate weights, each layer | 2 × 4 × 5,120 | 40,960 | BF16 |
| **Both tables** | | **196,613,849,600** | |
| **Engram in all** | | **196,928,504,320** | |

*Calculated from the shard headers, where the parts are `embed.weight`, `wkv.weight`, `q_weight` and `k_weight` under `layers.1.engram` and `layers.14.engram`, with `embed.scale` and `wkv.scale` beside them. The tables and their scales take 202.8 GB, which is 188.8 GiB, and occupy almost all of the last two of the 48 files ([index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model.safetensors.index.json)).*

### Changed since the paper

| | Engram-27B, in the paper | V4.1-Flash |
|---|---|---|
| Parameters in the tables | 5.7 billion | 196.6 billion |
| Runs looked up | 2 and 3 tokens | 2, 3 and 4 tokens |
| Heads for each run length | 8 | 8 |
| Numbers in each row | 80 | 256 |
| Layers, counted from 0 | 1 and 14 | 1 and 14 |
| Short convolution after the gate | Yes | No |
| Optimiser for the tables | Adam | Momentum with Sinkhorn balancing |
| Learning rate | 5 times the base rate, for the tables | 5 times the base rate, for Engram |
| Model around Engram | 30 layers of 2,560 numbers, 4 copies | 40 layers of 5,120 numbers, 4 copies |

*Status: reported in the paper's §4.1 and Appendix A, and in V4.1's report and code. The paper's numbers in each row are calculated from its 1,280 numbers for 2 run lengths of 8 heads, and its layers from its count from 1.*

## The reader's check

Count the parameters in 1214's two tables. You need:

- 2 tables, each with 3 run lengths of 8 heads, and a range of rows for each run length and head.
- Each range a prime number of rows, the primes being the smallest above 16,000,000, handed out in order: layer 1's add up to 384,006,168 rows and layer 14's to 384,016,682.
- 256 numbers in each row.

Try it before reading on.

| | Before layer 1 | Before layer 14 |
|---|---|---|
| Ranges | 3 × 8 = 24 | 3 × 8 = 24 |
| Smallest and largest prime | 16,000,057 and 16,000,463 | 16,000,477 and 16,000,889 |
| Rows | 384,006,168 | 384,016,682 |
| Rows beyond 24 × 16,000,000 | 6,168 | 16,682 |
| Parameters, rows × 256 | 98,305,579,008 | 98,308,270,592 |

So (384,006,168 + 384,016,682) rows × 256 values = 196,613,849,600, the 196.6 billion of this chapter and the report's 196B ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). That's 25.8% of the 763.2 billion parameters in the released files (calculated). At one byte for each number in FP8 and one byte of scale for each 32, the tables take 202.8 GB (calculated).

**A second check.** Each token reads 24 rows in each of the 2 tables, 256 bytes and 8 bytes of scales a row: 2 × 24 × 264 = 12,672 bytes, about 6 × 10⁻⁸ of the tables. Its two projections cost 2 × 157,286,400 = 314,572,800 multiply-adds. The experts a token uses hold 9.9 billion parameters, one multiply-add each ([chapter 12](12-experts.md)), so Engram adds about 3.2% to their work (calculated).

## What isn't public

- **What Engram adds to V4.1.** The report gives no measurements of V4.1 with Engram and without it. The paper's largest model has 39.5 billion parameters, about a twentieth of 1214's 763.2 billion ([Engram, §4.1](https://arxiv.org/html/2601.07372v2#S4.SS1)).
- **Why these sizes.** Neither the report nor the paper explains 16 million rows a head, 196.6 billion parameters in all, or runs of 4, which did slightly worse in the paper's small tests.
- **What dropping the convolution cost.** The report says its gains didn't justify the complexity, without numbers for V4.1.
- **Why the gate takes a signed square root.** The paper's code and 1214's take it, the paper's formula doesn't, and neither explains it.
- **How the tables are used:** how often runs share rows in practice, and how many of the 768 million rows training ever changed, isn't published.

## Next

Engram leaves images alone: runs stop at their tokens, which get a gate of 0. Images reach the model another way, through an encoder that turns a picture into at most 1,024 tokens. It's the subject of [chapter 15](15-images.md).

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.1, §2.4.2, §2.5, §3.1.3, §4.2.2 | Engram in V4.1, its two changes, sizes, layers and FP8, prefetching, training, the optimiser of the tables and Engram's learning rate | `deepseek2026v41` |
| [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372) | The design, tokeniser compression, hash heads, the gate, placement, the U-shaped split, results, the cost of host memory | `cheng2026engram` |
| [Engram code](https://github.com/deepseek-ai/Engram) | The paper's reference code, with the signed square root and the convolution | `deepseek2026engramrepo` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, `inference/engram.py`, `ParallelEngramEmbedding` and `Engram`, the shard headers | `deepseek2026v41flash1214` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | No Engram settings in V4 | `deepseek2026v4flash` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | Tables in host memory, and the fetch before the first layer | `deepseek2026deepinfer` |
| [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | RDMA reads from host memory in DeepSeek's service, and NPUs | `deepseek2026deployqa` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | The tables in host memory, and frozen tables in reinforcement learning | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Fetching rows from host memory ahead of time | `vllm2026v41` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | Engram in the reference branch for training V4.1 | `megatron2026v41` |
