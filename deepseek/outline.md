# Outline: How DeepSeek Works

*A blueprint of DeepSeek-V4.1-Flash-1214. Working title, complete first draft, 23 December 2026.*

This book takes a reader who can program to a full understanding of how DeepSeek-V4.1-Flash-1214 is designed, trained and served. It has 31 chapters, about 370 pages: an opening chapter, then seven parts. At the end the reader has a complete build sheet: every shape, setting and training step that DeepSeek has made public, next to a clear list of what it hasn't. The book explains the whole process but contains no runnable training code.

The sources are in [the catalogue](sources/catalogue.md) and [references.bib](sources/references.bib).

## The book at a glance

The page counts are those of the PDF. They show the balance between the parts.

| Part | Chapters | Pages |
|---|---|---|
| Start | [1 The model you're going to build](#1-the-model-youre-going-to-build) | 9 |
| Part I. Foundations | [2 Networks that learn](#2-networks-that-learn) · [3 Predicting the next token](#3-predicting-the-next-token) · [4 The Transformer](#4-the-transformer) · [5 The machine](#5-the-machine) · [6 Training on many machines](#6-training-on-many-machines) | 41 |
| Part II. A smaller memory | [7 Smaller entries](#7-smaller-entries-from-multi-query-attention-to-mla) · [8 Fewer entries](#8-fewer-entries-compressed-sparse-attention) · [9 Reading with half the network](#9-reading-with-half-the-network-the-causal-encoder-decoder) · [10 Fewer layers that store](#10-fewer-layers-that-store-csa2) · [11 Fewer bits](#11-fewer-bits-fp8-and-fp4) | 67 |
| Part III. The rest of the network | [12 Experts](#12-experts) · [13 The residual stream](#13-the-residual-stream-single-pass-mhc) · [14 Engram](#14-engram-facts-in-a-lookup-table) · [15 Images](#15-images-deepseek-vit) · [16 The whole model, counted](#16-the-whole-model-counted) | 66 |
| Part IV. Pre-training | [17 Data](#17-data) · [18 Optimisers](#18-optimisers) · [19 Kernels](#19-kernels) · [20 Splitting the model across GPUs](#20-splitting-the-model-across-gpus) · [21 The pre-training run](#21-the-pre-training-run) | 79 |
| Part V. Post-training | [22 What the model reads and writes](#22-what-the-model-reads-and-writes) · [23 Learning from rewards](#23-learning-from-rewards) · [24 Post-training V4.1](#24-post-training-v41) · [25 Training agents at scale](#25-training-agents-at-scale) | 42 |
| Part VI. Serving | [26 Running the model](#26-running-the-model) · [27 Keeping the cache for days](#27-keeping-the-cache-for-days) · [28 DSpark](#28-dspark-drafting-ahead) | 30 |
| Part VII. The 1214 release | [29 Measuring the model](#29-measuring-the-model) · [30 What changed in 1214](#30-what-changed-in-1214) · [31 The build plan](#31-the-build-plan) | 34 |
| **Total, without appendices** | **31 chapters** | **368** |

**Also here:** [the main thread](#the-main-thread), [how each chapter works](#how-each-chapter-works), [three ways to read it](#three-ways-to-read-it), [numbers already checked](#numbers-already-checked), [where the writing stands](#where-the-writing-stands) and [coverage](#coverage).

## The main thread

A language model keeps a record of every token it has read (a token is a word or a piece of one). This record is called the KV cache. In long sessions it grows very large, and much of what is new in V4.1 exists to shrink it. DeepSeek's own figures give the book its story:

| Model | Cache per token | What got smaller | Chapters |
|---|---|---|---|
| DeepSeek-V1 67B, 2023 | 389,120 bytes | The starting point | [4](#4-the-transformer) |
| DeepSeek-V3.2, 2025 | 48,068 bytes | Each stored entry | [7](#7-smaller-entries-from-multi-query-attention-to-mla) |
| DeepSeek-V4-Flash, April 2026 | 3,514 bytes | The number of entries | [8](#8-fewer-entries-compressed-sparse-attention) |
| DeepSeek-V4.1-Flash, September 2026 | 890 bytes | The number of layers that store entries, then the bits per number | [9](#9-reading-with-half-the-network-the-causal-encoder-decoder) to [11](#11-fewer-bits-fp8-and-fp4) |

Part II follows this table row by row, and the reader can rebuild every figure by hand. Later parts come back to it: training has to keep layers that share a cache in step ([chapter 20](#20-splitting-the-model-across-gpus)), and serving has to store the cache for days ([chapter 27](#27-keeping-the-cache-for-days)).

The figures come from Figure 1 of the [V4.1 report](https://arxiv.org/html/2609.19969v1#S1).

## How each chapter works

Every core chapter follows the same five steps:

1. **The problem**, in plain words, with a small example.
2. **How it works**, built around one main figure.
3. **The blueprint page**: the exact shapes, settings and order of steps. [Chapter 31](#31-the-build-plan) gathers these pages into one plan, in the order of the work.
4. **The reader's check**: a number to rebuild by hand and compare with a published one.
5. **What isn't public**, where there is a gap.

Each value on a blueprint page is marked as **reported** (DeepSeek states it), **in the code** (read from its released files), **calculated** (worked out in the book), **comparable** (taken from another model or an outside estimate) or **not public**.

Newcomers read a chapter from the top. Experienced readers can start at its blueprint page. Foundation chapters have no blueprint page. They open with three questions instead, and anyone who can answer them can skip the chapter.

In the entries below, sources in bold are must-reads, and each § link opens that section of the report. *(to check)* marks a source with a detail that the catalogue couldn't confirm. All figures were drawn new, because about half the papers, including both DeepSeek reports, don't allow theirs to be reused.

## Three ways to read it

| Reader | Chapters |
|---|---|
| New to machine learning | All of them, in order |
| Already knows Transformers | [1](#1-the-model-youre-going-to-build), then [7](#7-smaller-entries-from-multi-query-attention-to-mla) to [22](#22-what-the-model-reads-and-writes) and [24](#24-post-training-v41) to [31](#31-the-build-plan). This skips the foundation chapters, [2](#2-networks-that-learn) to [6](#6-training-on-many-machines) and [23](#23-learning-from-rewards). |
| Wants only the design | [1](#1-the-model-youre-going-to-build), then [7](#7-smaller-entries-from-multi-query-attention-to-mla) to [16](#16-the-whole-model-counted) |

## Start

### 1. The model you're going to build

*About 9 pages.*

Introduces DeepSeek-V4.1-Flash-1214. It reads text and images, writes text, and can hold up to a million tokens at once. Its main network has 552 billion parameters, but only about 8 billion work on each token it reads and 16 billion on each token it writes. The chapter also shows what the cache costs in a long session, why 1214 is new weights on a design from September, and how the book marks what is known and what isn't.

- **Main figure:** the four cache sizes above, drawn to scale.
- **Reader's check:** the reductions DeepSeek claims. 389,120 ÷ 890 ≈ 437, and 3,514 ÷ 890 ≈ 4. Also what a session of 1,048,576 tokens takes: 408 GB in V1's layout, and 936 MB in V4.1's, with its windows.
- **Sources:** **V4.1** [§1](https://arxiv.org/html/2609.19969v1#S1), [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1); **V4** [§1](https://arxiv.org/html/2606.19348v1#S1); **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [October repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), **[changelog](https://api-docs.deepseek.com/updates/)**, [Build a DeepSeek Model (From Scratch)](https://www.manning.com/books/build-a-deepseek-model-from-scratch), [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11)
- **Draft:** [chapters/01-the-model-youre-going-to-build.md](chapters/01-the-model-youre-going-to-build.md), 22 December 2026

## Part I. Foundations

For readers who are new to machine learning.

### 2. Networks that learn

*Foundation, about 8 pages.*

What a neural network is: numbers go in, pass through layers of simple arithmetic, and come out as a prediction. How it measures its mistakes and adjusts its weights to make them smaller (loss, gradients, backpropagation, gradient descent). Why it has to be tested on data it hasn't seen.

- **Main figure:** a tiny network with six weights, taken through one training step.
- **Reader's check:** the same step on another example, done by hand.
- **Sources:** **V4.1** [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), [Understanding Deep Learning](https://udlbook.github.io/udlbook/), [Mathematics for Machine Learning](https://mml-book.github.io)
- **Draft:** [chapters/02-networks-that-learn.md](chapters/02-networks-that-learn.md), 22 December 2026

### 3. Predicting the next token

*Foundation, about 8 pages. Builds on chapter [2](#2-networks-that-learn).*

How text is cut into tokens, how tokens become vectors, and why guessing the next token is enough to train a language model. How to score the guesses in bits per byte, one of the measures DeepSeek uses to compare its base models. How an answer is written one token at a time.

- **Main figure:** one sentence as text, as tokens, as numbers and as vectors.
- **Reader's check:** cut *teapot* into tokens with eleven merges from V4.1's own list.
- **Sources:** **V4.1** [Figure 6](https://arxiv.org/html/2609.19969v1#S4.F6); [byte-pair encoding](https://arxiv.org/abs/1508.07909), **[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)**, **[Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)**, **[Stanford CS336](https://cs336.stanford.edu)**, [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`tokenizer.json` and the word table)
- **Draft:** [chapters/03-predicting-the-next-token.md](chapters/03-predicting-the-next-token.md), 22 December 2026

### 4. The Transformer

*Foundation, about 9 pages. Builds on chapter [3](#3-predicting-the-next-token).*

Builds attention from queries, keys and values. Then adds the version of each part that V4.1 uses: rotary positions, RMSNorm, gated activations, and the residual stream that carries information from layer to layer. Ends with the KV cache, the stored keys and values of every token read so far, which is where Part II begins.

- **Main figure:** one Transformer layer, with each part labelled by the chapter that changes it.
- **Reader's check:** the cache of DeepSeek-V1 67B. 95 layers × 8 heads × 128 values × 2 (key and value) × 2 bytes = 389,120 bytes per token. Also the 67 billion weights behind its name.
- **Sources:** **V4.1** [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1); **[the Transformer paper](https://arxiv.org/abs/1706.03762)**, [rotary embeddings](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [gated activations](https://arxiv.org/abs/2002.05202), [DeepSeek-V1](https://arxiv.org/abs/2401.02954), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`, `inference/model.py` and a few weights), [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), **[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/)**, **[Stanford CS336](https://cs336.stanford.edu)**
- **Draft:** [chapters/04-the-transformer.md](chapters/04-the-transformer.md), 22 December 2026

### 5. The machine

*Foundation, about 7 pages. Builds on chapter [4](#4-the-transformer).*

What GPUs are good at and what slows them down, which is often moving numbers rather than calculating with them. Compares GPU memory, ordinary memory and SSDs by size and speed, introduces number formats from 32 bits down to 4, and shows how to estimate time and memory on paper.

- **Main figure:** the memory ladder, with sizes and speeds.
- **Reader's check:** the least time a GPU needs just to read the weights used for one token: 12.7 GB at 8,000 GB a second take 1.6 milliseconds.
- **Sources:** [How to Scale Your Model](https://jax-ml.github.io/scaling-book), [Insights into V3](https://arxiv.org/abs/2505.09343), [NVIDIA's guide to the DGX B200](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html), **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json` and the sizes of its weights), [Inference Engineering](https://www.baseten.co/inference-engineering/)
- **Draft:** [chapters/05-the-machine.md](chapters/05-the-machine.md), 22 December 2026

### 6. Training on many machines

*Foundation, about 8 pages. Builds on chapter [5](#5-the-machine).*

Why a large model has to be split across GPUs, and five ways to do it: by data, by layer, within a layer, by expert and along the sequence. How to save memory by recomputing values instead of storing them. How to divide a budget between model size and training data.

- **Main figure:** one model, split five ways.
- **Reader's check:** V4.1's 45 trillion training tokens, compared with Chinchilla's rule of roughly 20 per parameter. The rule doesn't fit neatly, because V4.1 uses only a few of its parameters at a time.
- **Sources:** **V4.1** [§1](https://arxiv.org/html/2609.19969v1#S1); **V4** [§1](https://arxiv.org/html/2606.19348v1#S1); **[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)**, [ZeRO](https://arxiv.org/abs/1910.02054), [Megatron-LM (pipeline parallelism)](https://arxiv.org/abs/2104.04473), [Megatron-LM (tensor parallelism)](https://arxiv.org/abs/1909.08053), [Kaplan et al.](https://arxiv.org/abs/2001.08361), **[Chinchilla](https://arxiv.org/abs/2203.15556)**, [DeepSeek-V1](https://arxiv.org/abs/2401.02954), **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §1
- **Draft:** [chapters/06-training-on-many-machines.md](chapters/06-training-on-many-machines.md), 22 December 2026

## Part II. A smaller memory

The heart of the book. Each chapter removes one reason for the cache to be large.

### 7. Smaller entries: from multi-query attention to MLA

*About 13 pages. Builds on chapters [4](#4-the-transformer) and [5](#5-the-machine).*

Why storage, rather than calculation, now limits long sessions. Sets out the three ways to shrink the cache that the V4.1 report names: smaller entries, fewer entries, and fewer layers that store them. Then takes the first: attention heads that share keys and values, DeepSeek-V2's compressed entries (Multi-head Latent Attention, or MLA), and V4's single 512-value entry that serves as key and value at once.

- **Main figure:** one token's entry under each scheme, drawn to scale.
- **Reader's check:** the cache of DeepSeek-V3.2. 61 layers × 788 bytes = 48,068 bytes per token. Of the 788, 132 belong to the indexer in [chapter 8](#8-fewer-entries-compressed-sparse-attention).
- **Not public:** why V4.1 no longer normalises each head's query. The V4 report describes that step, V4.1's code leaves it out, and the V4.1 report doesn't mention the change.
- **Sources:** **V4.1** [§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3); **V4** [§2.3.1](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS1), [§2.3.3](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS3); **[DeepSeek-V2](https://arxiv.org/abs/2405.04434)**, [multi-query attention](https://arxiv.org/abs/1911.02150), [GQA](https://arxiv.org/abs/2305.13245), [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [Su on MLA](https://kexue.fm/archives/10091) (to check), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)**, [Insights into V3](https://arxiv.org/abs/2505.09343), [DeepSeek-V1](https://arxiv.org/abs/2401.02954), [How to Scale Your Model](https://jax-ml.github.io/scaling-book)
- **Draft:** [chapters/07-smaller-entries.md](chapters/07-smaller-entries.md), 15 December 2026

### 8. Fewer entries: compressed sparse attention

*About 14 pages. Builds on chapter [7](#7-smaller-entries-from-multi-query-attention-to-mla).*

How a model can hold a million tokens while looking at a few hundred. Follows DeepSeek's path: sparse attention trained from the start (NSA), then a small indexer that picks which tokens to read (V3.2), then V4, which first merges neighbouring tokens into one entry. Some of V4's layers merge 4 tokens and pick the best entries, others merge 128 and read every entry, and all of them keep the last 128 tokens in full. V4.1 merges 2 tokens or none, and makes its index keys from the merged entries. Also covers attention sinks, the position a merged entry is given, and stretching positions to a million tokens (YaRN).

- **Main figure:** what one new token looks at: the last 128 tokens and 512 chosen entries.
- **Reader's check:** the cache of DeepSeek-V4-Flash. 21 layers store one entry per 4 tokens and 20 store one per 128. With entries of 584 bytes, as FlashMLA lays them out, that comes to the published 3,514 bytes per token.
- **Not public:** why `compress_rope_theta` is 160,000, and why V4.1 also uses it in layers that don't merge. The code only says why compressed entries need a value of their own. Neither report mentions YaRN, and only V3.2 says how its indexer was trained.
- **Sources:** **V4.1** [§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **V4** [§2.3.1](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS1), [§2.3.2](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS2), [§2.3.3](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS3), [§2.3.4](https://arxiv.org/html/2606.19348v1#S2.SS3.SSS4), [§4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2); **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)**, **[NSA](https://arxiv.org/abs/2502.11089)**, [vLLM's V4 post](https://vllm.ai/blog/2026-04-24-deepseek-v4), [YaRN](https://arxiv.org/abs/2309.00071), [StreamingLLM](https://arxiv.org/abs/2309.17453), [Mistral 7B](https://arxiv.org/abs/2310.06825), [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**; `Compressor`, `Indexer` and `Attention` in `inference/model.py`
- **Draft:** [chapters/08-fewer-entries.md](chapters/08-fewer-entries.md), 15 December 2026

### 9. Reading with half the network: the Causal Encoder-Decoder

*About 12 pages. Builds on chapter [8](#8-fewer-entries-compressed-sparse-attention).*

An agent reads far more than it writes, so V4.1 makes reading cheap. Most of a prompt passes through the first 20 layers only, and the other 20 take their long-range keys and values from the result. Starts with YOCO, the paper behind the idea, then shows what V4.1 changed: each upper layer still computes its own short window, which is rebuilt from the last 128 tokens before writing starts. Also covers what an exact rebuild would cost, why the replay's error can stay small, and how DeepInfer, SGLang and vLLM cut the work.

- **Main figure:** which layers run for which tokens, first while reading, then while writing.
- **Reader's check:** a 100,000-token prompt takes 4.0 million layer steps in an ordinary 40-layer network and 2.0 million here. Rebuilding the upper layers' windows exactly would take 24,150 layer steps, against 2,560 for bounded replay.
- **Not public:** how large the replay's error is. DeepSeek calls it negligible without publishing numbers, and doesn't say how it simulated the replay in post-training.
- **Sources:** **V4.1** [§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2), [§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1); **V4** [Table 10](https://arxiv.org/html/2606.19348v1#A2.T10); **[YOCO](https://arxiv.org/abs/2405.05254)**, [PowerAttention](https://arxiv.org/abs/2503.03588), **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**; `Indexer` and `Transformer.forward` in `inference/model.py`
- **Draft:** [chapters/09-reading-with-half-the-network.md](chapters/09-reading-with-half-the-network.md), 15 December 2026

### 10. Fewer layers that store: CSA2

*About 13 pages. Builds on chapters [8](#8-fewer-entries-compressed-sparse-attention) and [9](#9-reading-with-half-the-network-the-causal-encoder-decoder).*

Most layers don't need a store of their own. CSA2 gives each long-range layer one of three jobs: build a store and search it, search a store built earlier, or reuse an earlier search. The Hierarchical Sparse Indexer, added only in post-training, then narrows up to a million positions to 16,384 candidates, so that the last four searches no longer grow with the context. Also covers the designs that shared layers before V4.1, what sharing saves in the cache and in scoring, how training copes when shared layers sit on different machines, and why the saving in scoring needs a kernel that skips the rest of the context.

- **Main figure:** all 40 layers, coloured by job.
- **Reader's check:** the layer map. 2 layers use only the short window, 4 store and search, 4 only search, and 30 reuse. In V4's number formats, this layout would take 1,630 bytes per token. At 100,000 tokens, the indexers score 315,536 entries for each new token, against 2.9 million if every long-range layer had its own.
- **Sources:** **V4.1** [§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3), [§2.3.1](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS1), [§2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2), [§3.1.2](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS2), [§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1); **[Cross-Layer Attention](https://arxiv.org/abs/2405.12981)**, [HySparse](https://arxiv.org/abs/2602.03560), [IndexCache](https://arxiv.org/abs/2603.12201), [HISA](https://arxiv.org/abs/2603.28458), [YOIO](https://arxiv.org/abs/2606.06467), [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**; `Indexer`, `select_candidate_blocks`, `Attention` and `SharedAttentionRuntime` in `inference/model.py`
- **Draft:** [chapters/10-fewer-layers-that-store.md](chapters/10-fewer-layers-that-store.md), 15 December 2026

### 11. Fewer bits: FP8 and FP4

*About 14 pages. Builds on chapter [10](#10-fewer-layers-that-store-csa2).*

What 8-bit and 4-bit numbers can hold, and why groups of them share a scale. How DeepSeek trains in FP8, then gets the model used to FP4 by simulating the rounding during post-training. Which parts use which format, and why the short window stays in FP8. The last recalculation reaches 890 bytes. Also covers the MX and NVFP4 formats, what a fitted scale gains over a power of two, NVIDIA's pre-training in 4 bits, and how FlashMLA, DeepInfer, SGLang and vLLM handle the FP4 cache.

- **Main figure:** the 356 bytes of one entry.
- **Reader's check:** 890 bytes per token ([working](sources/catalogue.md#890-bytes-of-cache-per-token)). Also the largest value the cache format can hold, 448 × 6 = 2,688, when training stayed around 10. The windows of all 40 layers take 2,703,360 bytes, however long the session.
- **Not public:** why weights share a scale in blocks of 32×32 (`weight_block_size`), where V4 used 128×128. Also how V4 and V4.1 were trained in FP8, which other 4-bit formats were tried, and what FP4 costs in quality.
- **Sources:** **V4.1** [§1](https://arxiv.org/html/2609.19969v1#S1), [§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2), [§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4), [§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3); **V4** [§1](https://arxiv.org/html/2606.19348v1#S1), [§5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §3.3, [FP8 formats](https://arxiv.org/abs/2209.05433), **[microscaling formats](https://arxiv.org/abs/2310.10537)**, [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/), [quantisation-aware training](https://arxiv.org/abs/1712.05877), [Nemotron 3](https://arxiv.org/abs/2512.20856), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [FlashMLA](https://github.com/deepseek-ai/FlashMLA), **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**; `linear` and `Attention` in `inference/model.py`, `fp4_quant_kernel` in `inference/kernel.py`
- **Draft:** [chapters/11-fewer-bits.md](chapters/11-fewer-bits.md), 15 December 2026

## Part III. The rest of the network

Everything in a layer besides attention, the image encoder, and then the whole model added up.

### 12. Experts

*About 13 pages. Builds on chapter [4](#4-the-transformer).*

A mixture-of-experts layer holds 384 small networks and runs 6 of them per token, plus one that always runs. Covers why many small experts work better than a few large ones, how a gate scores them, how a bias does most of the work of spreading the load, and what V4.1 changes: separate biases for text and images, and no more fixed routing in the first layers. Also covers why extreme values are clipped at 10, the gate's Sqrt(Softplus) scores and the factor of 1.5 on its weights, the line from Shazeer's gate through GShard and Switch, granularity, what the released biases show, DSpark's experts, and how DeepSeek's service spreads the experts over GPUs.

- **Main figure:** one token choosing its six experts, with and without the bias.
- **Reader's check:** one expert has 3 × 5,120 × 2,304 = 35,389,440 parameters. The experts take 545.0 billion of the backbone's 552 billion parameters, and a written token uses 9.9 billion of them. DSpark's 3 × 128 experts hold exactly as many parameters as one layer's 384.
- **Not public:** why the routed experts' outputs are multiplied by 1.5 (`routed_scaling_factor`). Also why V4 changed the score function and V4.1 dropped hash routing, how the biases were updated in training, whether V4.1 needed Anticipatory Routing, and how the sizes of the experts were chosen.
- **Sources:** **V4.1** [§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **V4** [§2.1](https://arxiv.org/html/2606.19348v1#S2.SS1), [§4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2), [§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §2.1.2, §4.2, §4.5.2, §4.5.3, **[DeepSeekMoE](https://arxiv.org/abs/2401.06066)**, **[loss-free balancing](https://arxiv.org/abs/2408.15664)**, [Shazeer et al.](https://arxiv.org/abs/1701.06538), [GShard](https://arxiv.org/abs/2006.16668), [Switch Transformers](https://arxiv.org/abs/2101.03961), [scaling laws for experts](https://arxiv.org/abs/2402.07871), [Hash Layers](https://arxiv.org/abs/2106.04426), [gpt-oss](https://arxiv.org/abs/2508.10925), [Su on expert balancing](https://kexue.fm/archives/10757) (to check), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**; `Gate`, `Expert` and `MoE` in `inference/model.py`
- **Draft:** [chapters/12-experts.md](chapters/12-experts.md), 16 December 2026

### 13. The residual stream: Single-Pass mHC

*About 12 pages. Builds on chapter [4](#4-the-transformer).*

Widens the stream between layers to four copies. Shows why the first version, Hyper-Connections, makes large models unstable to train, how mHC fixes that by making the mixing weights in every row and column add up to one, and how V4.1 halves the memory traffic by having each sublayer use the input weights that the sublayer before it worked out. Also covers the seesaw between normalising before and after the sum, how Sinkhorn-Knopp makes rows and columns add up to one, how the weights are worked out for each token, where the copies begin and end, what the released fixed values show, and what the copies cost in training.

- **Main figure:** the order of reads and writes, before and after.
- **Reader's check:** with four copies of width d, each sublayer reads and writes 20d numbers per token in V4's version and 10d in V4.1's. The mixing holds 80 × 491,547 = 39,323,760 parameters, and working out its weights adds about 0.4% to the work of the experts a token uses.
- **Not public:** why V4 and V4.1 use four copies (`hc_mult`), and why `rms_norm_eps` fell from 10⁻⁶ to 10⁻²⁰. Also what the shift costs in quality, which the V4.1 report calls negligible without figures, why the output weights can reach 2, and how the mixing was initialised.
- **Sources:** **V4.1** [§2.4.1](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1), [§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **V4** [§2.2](https://arxiv.org/html/2606.19348v1#S2.SS2), [§3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2), [§4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2); **[mHC](https://arxiv.org/abs/2512.24880)**, [Hyper-Connections](https://arxiv.org/abs/2409.19606), [Sinkhorn and Knopp](https://doi.org/10.2140/pjm.1967.21.343), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)**; `Block`, `Transformer` and `make_identity_pre_mix` in `inference/model.py`, and `hc_split_sinkhorn` in `inference/kernel.py`
- **Draft:** [chapters/13-the-residual-stream.md](chapters/13-the-residual-stream.md), 17 December 2026

### 14. Engram: facts in a lookup table

*About 12 pages. Builds on chapter [13](#13-the-residual-stream-single-pass-mhc).*

A quarter of the model's parameters sit in two tables that it looks up instead of calculating. Explains how the last two, three or four tokens become row numbers, how a gate decides how much of the result to use, and what V4.1 changed from the published design. Addresses depend only on the input, so rows can be fetched from slower memory ahead of time. Also covers how tokens that differ only in case or accents are merged, why each run is looked up by 8 heads, each with a prime number of rows, where Engram sits, what the paper found, and how the tables are trained.

- **Main figure:** from a run of tokens, to rows of a table, to the four copies of the residual stream.
- **Reader's check:** (384,006,168 + 384,016,682) rows × 256 values = 196.6 billion parameters. Each token reads 2 × 24 rows of 256 bytes, plus 8 bytes of scales for each, 12,672 bytes in all. Engram's projections add about 3.2% to the work of the experts a token uses.
- **Not public:** what Engram adds to V4.1, which the report doesn't measure, and why the tables have about 16 million rows a head and look up runs of 4. Also what dropping the convolution cost, why the gate takes a signed square root, how often runs share rows in practice and how many rows training ever changed.
- **Sources:** **V4.1** [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2), [§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **[Engram](https://arxiv.org/abs/2601.07372)**, [Engram code](https://github.com/deepseek-ai/Engram), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)**; `inference/engram.py`, and `ParallelEngramEmbedding`, `Engram` and `Transformer` in `inference/model.py`
- **Draft:** [chapters/14-engram.md](chapters/14-engram.md), 17 December 2026

### 15. Images: DeepSeek-ViT

*About 14 pages. Builds on chapter [4](#4-the-transformer).*

How a picture becomes at most 1,024 positions in the prompt: image tokens, plus a marker after each row and at either end. Explains how the code sizes a picture and cuts it into patches of 14 × 14 pixels, how an encoder of 32 blocks with 2D RoPE reads them, and how a projector turns each 3 × 3 block of patches into one image token. Covers the encoder's own two training stages: first it learns to match images with their captions, then to feed a small language model that writes about them. Then how it joins the main network, where it stays frozen until the learning rate starts to fall, and what V4.1 changed from DeepSeek's first vision model in the V4 family.

- **Main figure:** from pixels, to patches, to image tokens.
- **Reader's check:** 1,344 pixels ÷ 14 ÷ 3 = 32, but 32 rows of 32 image tokens, with their markers, take 32 × 33 + 2 = 1,058 positions, more than `max_image_tokens`. The largest square is 31 × 31 image tokens: 1,302 × 1,302 pixels in 994 positions. The encoder holds 411,842,560 parameters, and on that square it does about as much work as the language model.
- **Not public:** how the encoder's two stages were set up: the text side of the first, the small language model of the second, the batch sizes and the learning rates. Also which optimiser trains the encoder and how much smaller its learning rate is once it's unfrozen, why V4.1 changed the layout of image tokens from V4-Flash-Vision-Exp, and whether the two started from the same encoder, as their weights suggest.
- **Sources:** **V4.1** [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1), [§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1), [§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3), [§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2), [§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **[ViT](https://arxiv.org/abs/2010.11929)**, **[SigLIP](https://arxiv.org/abs/2303.15343)**, [RoPE for vision](https://arxiv.org/abs/2403.13298), [DeepSeek-VL2](https://arxiv.org/abs/2412.10302), [V4-Flash-Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp), [DeepSeek-OCR](https://arxiv.org/abs/2510.18234), [DeepSeek-OCR 2](https://arxiv.org/abs/2601.20552), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash); `inference/vision.py` and `inference/image_processor.py`, and `Gate`, `Transformer` and `merge_image_embeddings` in `inference/model.py`
- **Draft:** [chapters/15-images.md](chapters/15-images.md), 17 December 2026

### 16. The whole model, counted

*About 14 pages. Builds on chapters [11](#11-fewer-bits-fp8-and-fp4), [12](#12-experts), [13](#13-the-residual-stream-single-pass-mhc), [14](#14-engram-facts-in-a-lookup-table) and [15](#15-images-deepseek-vit).*

Puts chapters [7](#7-smaller-entries-from-multi-query-attention-to-mla) to [15](#15-images-deepseek-vit) together. Follows one token being read and one being written through every layer, reads `config.json` from top to bottom, and counts parameters and bytes until both totals match the released files. Then counts what a token costs: the parameters it uses, and the work of writing it as the context grows.

- **Main figure:** the whole model, every part in place, with what each part holds.
- **Reader's check:** 763,205,315,794 parameters in 510,286,023,000 bytes of weights, both exact. Also the 8 and 16 billion parameters a token uses, and why writing a token with a million tokens of context takes only about a quarter more work than with 4,096: 25% with operations weighted by format, as the report weights them, against 61% unweighted.
- **Sources:** **V4.1** [§1](https://arxiv.org/html/2609.19969v1#S1), [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1); **V4** [§1](https://arxiv.org/html/2606.19348v1#S1); **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`, `inference/config.json`, and `Transformer`, `linear` and `ParallelHead` in `inference/model.py`, `inference/kernel.py`), [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- **Draft:** [chapters/16-the-whole-model.md](chapters/16-the-whole-model.md), 18 December 2026

## Part IV. Pre-training

From raw text and images to a base model.

### 17. Data

*About 17 pages. Builds on chapters [3](#3-predicting-the-next-token) and [15](#15-images-deepseek-vit).*

V4.1 was trained on 45 trillion tokens, with seven from text alone for every one from data that mixes text and images. Walks through the pipeline: collect, filter, remove duplicates, score, mix and pack. Also covers the tokeniser, which V4 took over from V3 with a few new special tokens. DeepSeek describes its methods but not its sources, so each stage is shown on an open dataset and marked as comparable.

- **Main figure:** the text and image pipelines, side by side.
- **Reader's check:** what 7 to 1 means: 39.4 trillion tokens of text and 5.6 trillion of mixed data. Also packing six documents of 13, 7, 6, 4, 3 and 2 tokens into sequences of 8, by cutting and by best fit.
- **Not public:** the sources and their shares. Common Crawl is the only one named.
- **Sources:** **V4.1** [§1](https://arxiv.org/html/2609.19969v1#S1), [§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **V4** [§1](https://arxiv.org/html/2606.19348v1#S1), [§4.1](https://arxiv.org/html/2606.19348v1#S4.SS1); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §4.1, [DeepSeek-Coder-V2](https://arxiv.org/abs/2406.11931) §1, §2, §3.1, **[FineWeb](https://arxiv.org/abs/2406.17557)**, **[Olmo 3](https://arxiv.org/abs/2512.13961)**, [DataComp-LM](https://arxiv.org/abs/2406.11794), [Fewer Truncations](https://arxiv.org/abs/2404.10830), [OBELICS](https://arxiv.org/abs/2306.16527), [SmolVLM](https://arxiv.org/abs/2504.05299), [FineVision](https://arxiv.org/abs/2510.17269), [LAION-5B](https://arxiv.org/abs/2210.08402), [StarCoder 2](https://arxiv.org/abs/2402.19173), [Common Pile](https://arxiv.org/abs/2506.05209), [synthetic text and model collapse](https://arxiv.org/abs/2412.14689), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`tokenizer.json`, `tokenizer_config.json`, `config.json`, `encoding/README.md`, `encoding/encoding.py`), [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [V3.2-Exp repository](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp)
- **Draft:** [chapters/17-data.md](chapters/17-data.md), 18 December 2026

### 18. Optimisers

*About 16 pages. Builds on chapters [2](#2-networks-that-learn) and [14](#14-engram-facts-in-a-lookup-table).*

Three ways to update weights, each used where it fits: Muon for most weight matrices, AdamW for small parameters such as normalisation weights, and a Sinkhorn-balanced update for the largest tables. Explains Muon as reshaping an update so that it pushes equally in every direction, why V4.1 treats attention heads separately, and what it saves by dropping Adam for its largest tables.

- **Main figure:** one update, before and after Muon reshapes it.
- **Reader's check:** the memory saved. Adam keeps two extra numbers for each weight and a momentum update keeps one, so the Engram tables need 196.6 billion fewer: 393.2 GB less in BF16. Also two heads whose gradient rows are [6, 8, 0] and [0.6, 0.8, 0]: one Muon update for both leaves the quiet head a tenth of the loud one's step, and head-wise Muon gives both [0.6, 0.8, 0].
- **Sources:** **V4.1** [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§2.1.1](https://arxiv.org/html/2609.19969v1#S2.SS1.SSS1), [§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **V4** [§2.4](https://arxiv.org/html/2606.19348v1#S2.SS4), [§3.4.1](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS1), [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2), [§5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §3.3.3, §4.2, **[Muon](https://kellerjordan.github.io/posts/muon/)**, **[Muon at scale](https://arxiv.org/abs/2502.16982)**, [Deriving Muon](https://jeremybernste.in/writing/deriving-muon), [Su on Muon](https://kexue.fm/archives/10592) (to check), [AdamW](https://arxiv.org/abs/1711.05101), [Nesterov](https://www.mathnet.ru/eng/dan46009), [Why Transformers Need Adam](https://arxiv.org/abs/2402.16788), [Principles Behind Optimizers](https://arxiv.org/abs/2608.16760), [Kimi K3](https://arxiv.org/abs/2607.24653), [GLM-5](https://arxiv.org/abs/2602.15763), [SinkGD](https://arxiv.org/abs/2502.06742), **[Engram](https://arxiv.org/abs/2601.07372)** §4.1, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)**, [Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`, and `Engram` in `inference/model.py`)
- **For one short section on related methods:** [Adafactor](https://arxiv.org/abs/1804.04235), [Adam-mini](https://arxiv.org/abs/2406.16793), [SRON](https://openreview.net/forum?id=BtQLBWr6zI) (to check), [minimalist optimiser design](https://arxiv.org/abs/2506.16659), [RMNP](https://arxiv.org/abs/2603.20527), [Nora](https://arxiv.org/abs/2605.03769), [width scaling of optimisers](https://arxiv.org/abs/2603.09952)
- **Draft:** [chapters/18-optimisers.md](chapters/18-optimisers.md), 19 December 2026

### 19. Kernels

*About 15 pages. Builds on chapters [5](#5-the-machine), [11](#11-fewer-bits-fp8-and-fp4) and [12](#12-experts).*

A kernel is a small program that runs on the GPU. Shows why DeepSeek merges many steps into a few large kernels, how it writes them (in a language called TileLang), and why the same input must always give the same bits. Covers the ones the reports name: matrix multiplication, attention, top-k selection, experts and the residual stream.

- **Main figure:** one expert layer on a timeline, with and without overlapping calculation and communication.
- **Reader's check:** V4's rule that 1 GB/s of network speed is enough for 6.1 trillion operations per second, because the waiting then hides behind the calculation. The figure is 2 × 3,072, the width of a V4-Pro expert. With V4.1's width, 2,304, the same sum gives 4.6 trillion. Also the order of a sum in BF16: (256 + 1) + 1 gives 256, but 256 + (1 + 1) gives 258.
- **Sources:** **V4.1** [§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3), [§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2); **V4** [§3.1](https://arxiv.org/html/2606.19348v1#S3.SS1), [§3.2](https://arxiv.org/html/2606.19348v1#S3.SS2), [§3.3](https://arxiv.org/html/2606.19348v1#S3.SS3), [§3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2), [§5.2.3](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS3); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §3.5.1, [TileLang](https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepSelect](https://github.com/deepseek-ai/DeepSelect), [Comet](https://arxiv.org/abs/2502.19811), [Defeating Nondeterminism](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`, the reference kernels in `inference/kernel.py`, and the top-k in `inference/model.py`)
- **Draft:** [chapters/19-kernels.md](chapters/19-kernels.md), 19 December 2026

### 20. Splitting the model across GPUs

*About 18 pages. Builds on chapters [6](#6-training-on-many-machines), [10](#10-fewer-layers-that-store-csa2), [14](#14-engram-facts-in-a-lookup-table) and [18](#18-optimisers).*

Why V4.1 is harder to split than an ordinary model, and what DeepSeek does about each problem. Muon needs whole matrices. mHC sends four streams between GPUs instead of one. Layers that share a cache can sit on different GPUs. The Engram tables have to be divided. The vision encoder has its own turn at the start and end of every training step.

- **Main figure:** what has to cross each boundary between GPUs.
- **Reader's check:** the training state in NVIDIA's fine-tuning recipe. 748 billion trained parameters at 10 bytes each come to 117 GB on each of 64 GPUs, and would fill 94 GPUs of 80 GB. Also what crosses a cut after layer 15: 43,536 bytes per token, 4.25 times a single copy.
- **Not public:** DeepSeek's training framework, and how many GPUs hold one copy of the model. Megatron-LM's V4.1 branch is the nearest open version.
- **Sources:** **V4.1** [§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1), [§3.1.2](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS2), [§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); **V4** [§3.4](https://arxiv.org/html/2606.19348v1#S3.SS4), [§3.4.1](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS1), [§3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2), [§3.4.3](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS3), [§3.4.4](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS4), [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §3.1, §3.2, §3.2.1, §3.2.2, **[changelog](https://api-docs.deepseek.com/updates/)**, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)**, [Megatron-LM's V4 tracker](https://github.com/NVIDIA/Megatron-LM/issues/4468), [NVIDIA's fine-tuning recipe](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash), [Megatron Bridge's V4 recipes](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/deepseek/deepseek-v4.html), [DualPipe](https://github.com/deepseek-ai/DualPipe), [ZeRO](https://arxiv.org/abs/1910.02054) §1, [Megatron-LM (tensor parallelism)](https://arxiv.org/abs/1909.08053), [Megatron-LM (pipeline parallelism)](https://arxiv.org/abs/2104.04473), [Fire-Flyer AI-HPC](https://arxiv.org/abs/2408.14158) §V-B, [DistTrain](https://arxiv.org/abs/2408.04275) §1, [LongCat-Flash-Omni](https://arxiv.org/abs/2511.00279) §5, [Kimi K2.5](https://arxiv.org/abs/2602.02276) §4.5.1, **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`)
- **Draft:** [chapters/20-splitting-the-model-across-gpus.md](chapters/20-splitting-the-model-across-gpus.md), 20 December 2026

### 21. The pre-training run

*About 12 pages. Builds on chapters [17](#17-data), [18](#18-optimisers) and [20](#20-splitting-the-model-across-gpus).*

The run from first step to last: trials at smaller sizes, a fixed batch of 100.6 million tokens, sequences of 65,536 tokens from the start and a million from 34 trillion tokens on, and the point where the vision encoder is unfrozen. What can go wrong, using the loss spikes DeepSeek met while training V4. How to judge a model before post-training.

- **Main figure:** the whole run on one timeline.
- **Reader's check:** 45 trillion ÷ 100.6 million ≈ 447,000 steps. The total comes to 4.3 × 10²⁴ operations, which matches Epoch AI's estimate.
- **Not public:** the amount of hardware, the time and the cost. Also the trials, the course of the loss and what each change did. The base model's weights haven't been released either.
- **Sources:** **V4.1** [§1](https://arxiv.org/html/2609.19969v1#S1), [§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1), [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [§4.3](https://arxiv.org/html/2609.19969v1#S4.SS3), [Figure 6](https://arxiv.org/html/2609.19969v1#S4.F6), [Table 1](https://arxiv.org/html/2609.19969v1#S4.T1); **V4** [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2), [§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3), [§4.3](https://arxiv.org/html/2606.19348v1#S4.SS3); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §1, [DeepSeek-V1](https://arxiv.org/abs/2401.02954), **[Chinchilla](https://arxiv.org/abs/2203.15556)**, [large-batch training](https://arxiv.org/abs/1812.06162), [Llama 3](https://arxiv.org/abs/2407.21783), [Fire-Flyer AI-HPC](https://arxiv.org/abs/2408.14158), [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook), [Epoch AI's estimate](https://epoch.ai/models/deepseek-v4-1-flash), **[changelog](https://api-docs.deepseek.com/updates/)**, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)**, [V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base), **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`)
- **Draft:** [chapters/21-the-pre-training-run.md](chapters/21-the-pre-training-run.md), 21 December 2026

## Part V. Post-training

From a base model to one that answers questions, reasons and uses tools.

### 22. What the model reads and writes

*About 11 pages. Builds on chapter [3](#3-predicting-the-next-token).*

A chat is turned into one long run of tokens before the model sees it. Covers the special tokens, roles, thinking blocks, tool calls, images, and the line that sets how hard the model should think. Also why text from a user can look like a special token, and how 1214 deals with it. It opens this part because every later stage trains on this format.

- **Main figure:** one conversation, as the user sees it and as the model sees it.
- **Reader's check:** turn a short chat into a prompt by hand, then compare it with DeepSeek's own test file (`encoding/tests/test_output_2.txt`).
- **Not public:** the instructions behind DeepSeek's own app, why the tags changed, and which effort levels were used in training.
- **Sources:** **V4.1** [§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4); **V4** [§5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1); **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`encoding/README.md`, `encoding/encoding.py` and the test files), [October repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
- **Draft:** [chapters/22-what-the-model-reads-and-writes.md](chapters/22-what-the-model-reads-and-writes.md), 21 December 2026

### 23. Learning from rewards

*Foundation, about 10 pages. Builds on chapters [3](#3-predicting-the-next-token) and [4](#4-the-transformer).*

How a model that continues text becomes one that answers questions. Starts with fine-tuning on examples, then moves to rewards: why a score is enough to learn from, and how GRPO simplifies the older PPO by comparing a group of answers to the same question. Ends with DeepSeek-R1, and with learning from a teacher model (distillation).

- **Main figure:** one round of GRPO.
- **Reader's check:** four answers, their scores, and the push that each one gets.
- **Sources:** **V4.1** [§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1); **V4** [§5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1); **[GRPO](https://arxiv.org/abs/2402.03300)**, **[DeepSeek-R1](https://arxiv.org/abs/2501.12948)**, [InstructGPT](https://arxiv.org/abs/2203.02155), [PPO](https://arxiv.org/abs/1707.06347), [MiniLLM](https://arxiv.org/abs/2306.08543), **[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation)**, **[Lambert's RLHF book](https://rlhfbook.com/)**, [Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch), **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §1
- **Draft:** [chapters/23-learning-from-rewards.md](chapters/23-learning-from-rewards.md), 21 December 2026

### 24. Post-training V4.1

*About 11 pages. Builds on chapters [11](#11-fewer-bits-fp8-and-fp4), [22](#22-what-the-model-reads-and-writes) and [23](#23-learning-from-rewards).*

DeepSeek says it adds no new algorithm here. The recipe is fine-tuning, then reinforcement learning, then distillation that merges more than 40 teacher models into one student. Covers each stage, who judges the answers, how one number from 1 to 100 teaches the model to think less or more, and what else is trained in this phase.

- **Main figure:** many teachers, one student.
- **Reader's check:** in the report's formula, the price of a token falls to 37% (1/e) each time the requested effort rises by a fixed amount. With example values, the check finds the effort from which a longer and better answer pays off.
- **Not public:** most settings, including learning rates and the constants in that formula. Open recipes stand in, marked as comparable.
- **Sources:** **V4.1** [§2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2), [§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3), [§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4), [§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2), [§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1), [§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1), [§5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2), [§5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), [§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4), [Appendix B](https://arxiv.org/html/2609.19969v1#A2), [Appendix C](https://arxiv.org/html/2609.19969v1#A3), [Table 2](https://arxiv.org/html/2609.19969v1#S5.T2); **V4** [§5.1](https://arxiv.org/html/2606.19348v1#S5.SS1), [§5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1), [§5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2), [§5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1), [§5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS2); **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)**, **[DeepSeek-R1](https://arxiv.org/abs/2501.12948)**, [reward models that reason](https://arxiv.org/abs/2504.02495), [GLM-5](https://arxiv.org/abs/2602.15763), **[Olmo 3](https://arxiv.org/abs/2512.13961)**, [DAPO](https://arxiv.org/abs/2503.14476), [Miles's V4.1 guide](https://miles.radixark.com/docs/models/deepseek/deepseek-v4-1-flash), [T-Rex](https://arxiv.org/abs/2607.20145), **[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation)**
- **Draft:** [chapters/24-post-training-v41.md](chapters/24-post-training-v41.md), 21 December 2026

### 25. Training agents at scale

*About 9 pages. Builds on chapters [20](#20-splitting-the-model-across-gpus) and [24](#24-post-training-v41).*

How a model learns from long tasks that use tools. Covers where the tasks come from, in outline; the isolated environments they run in (DSec); and asynchronous training, which keeps GPUs busy while slow tasks finish. Also the two side effects DeepSeek reports, and how it limits them: short answers come back first, and some answers were written by an older version of the model.

- **Main figure:** two timelines, one that waits for the slowest task and one that doesn't.
- **Reader's check:** ten tasks of different lengths, and which ones fill the first batch.
- **Not public:** the tasks themselves, how many there are, and how much of the training they took.
- **Sources:** **V4.1** [§5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1), [§5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2), [§5.1.3](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS3), [§5.2](https://arxiv.org/html/2609.19969v1#S5.SS2), [§5.2.1](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS1), [§5.2.2](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS2), [§5.2.3](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS3); **V4** [§5.2.3](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS3), [§5.2.4](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS4), [§5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS5); [DSec](https://arxiv.org/abs/2609.22978), [AReaL](https://arxiv.org/abs/2505.24298), [GLM-5](https://arxiv.org/abs/2602.15763), [Stabilizing RL](https://arxiv.org/abs/2512.01374), [Zero Mismatch](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl), **[Olmo 3](https://arxiv.org/abs/2512.13961)**
- **Draft:** [chapters/25-training-agents-at-scale.md](chapters/25-training-agents-at-scale.md), 21 December 2026

## Part VI. Serving

How the model runs once it's trained, and why that shaped its design.

### 26. Running the model

*About 10 pages. Builds on chapters [5](#5-the-machine) and [10](#10-fewer-layers-that-store-csa2).*

From weights to a working service. Opens with the basics: one step for many answers, and a cache in pages. Then shows why reading gets in the way of writing, and how V4.1's service gives images, prompts and answers to separate groups of machines. Also covers how the load is spread over the experts, why nothing waits for the CPU, and what happens when a machine fails.

- **Main figure:** one request's path through the service.
- **Reader's check:** the long-range cache of a million-token session. 890 bytes × 1,048,576 = 933 MB, where DeepSeek-V1's layout would need 408 GB. Also how long each takes to hand over from one group of machines to the next.
- **Not public:** the parts that DeepInfer, the released framework, leaves out: the cache store, the dispatchers, and the split into separate groups.
- **Sources:** **V4.1** [§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2); **V4** [§3.5.1](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS1); **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`), **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, [V3/R1 inference overview](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md), [vLLM and DeepInfer compared](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep), [PagedAttention](https://arxiv.org/abs/2309.06180), [DistServe](https://arxiv.org/abs/2401.09670)
- **Draft:** [chapters/26-running-the-model.md](chapters/26-running-the-model.md), 21 December 2026

### 27. Keeping the cache for days

*About 9 pages. Builds on chapters [9](#9-reading-with-half-the-network-the-causal-encoder-decoder) and [26](#26-running-the-model).*

Agents come back to the same long prompt many times, so a stored cache saves most of the work. Covers what V4 stored, and why its short windows took up nearly half the space. Then V4.1's answer: keep the windows for minutes instead of days and, when they're gone, replay the last 128 tokens and accept a small error (SWA Bounded Replay). Post-training imitates part of this replay, so the model learns to cope with it.

- **Main figure:** what is kept in GPU memory, host memory and SSD, and for how long.
- **Reader's check:** a session of 64,000 tokens in 100 turns. Its entries take 57 MB, and its windows would take 280 MB. After a long pause, the replay reads 384 tokens instead of 2,816.
- **Not public:** DeepSeek's own measurements of that error, which it calls negligible. Outside tests agree: vLLM saw no meaningful difference, and LMSYS counted 453 correct answers out of 480 with a replay on and with it off. LMSYS doesn't say which of the two replays it used.
- **Sources:** **V4.1** [§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1), [§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2); **V4** [§3.5.2](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS2); **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`config.json`), **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, [3FS](https://github.com/deepseek-ai/3FS), [V3/R1 inference overview](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md), [DualPath](https://arxiv.org/abs/2602.21548), [Mooncake](https://arxiv.org/abs/2407.00079), [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)
- **Draft:** [chapters/27-keeping-the-cache-for-days.md](chapters/27-keeping-the-cache-for-days.md), 21 December 2026

### 28. DSpark: drafting ahead

*About 10 pages. Builds on chapters [12](#12-experts) and [26](#26-running-the-model).*

A small drafter suggests five tokens at a time, and the main model checks them in one pass. Explains the basic method, the simpler version that V3 and V4 used, DSpark's drafter and its confidence score, and the scheduler that decides how many drafts to check when the service is busy. Also how it's trained: after pre-training, and without ever changing the main network.

- **Main figure:** one round: draft, score, check, accept.
- **Reader's check:** if each drafted token is right 80% of the time, one pass yields about 3.7 tokens instead of 1.
- **Not public:** why the drafter's layers have 128 experts with 3 active, and how many drafts pass in daily use.
- **Sources:** **V4.1** [§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3); **V4** [§2.1](https://arxiv.org/html/2606.19348v1#S2.SS1); **[DeepSeek-V3](https://arxiv.org/abs/2412.19437)** §5.4.3, **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`DSparkBlock` in `inference/model.py`), **[DSpark](https://arxiv.org/abs/2607.05147)**, **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, [speculative decoding](https://arxiv.org/abs/2211.17192), [speculative sampling](https://arxiv.org/abs/2302.01318), [multi-token prediction](https://arxiv.org/abs/2404.19737), [DFlash](https://arxiv.org/abs/2602.06036), [DeepSpec](https://github.com/deepseek-ai/DeepSpec), [NVIDIA's drafter recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding)
- **Draft:** [chapters/28-dspark-drafting-ahead.md](chapters/28-dspark-drafting-ahead.md), 21 December 2026

## Part VII. The 1214 release

What the December release adds, and how to put the whole project together.

### 29. Measuring the model

*About 10 pages. Builds on chapter [24](#24-post-training-v41).*

What benchmark scores show and what they don't, starting with how much of a score is luck. Reads DeepSeek's results closely: one model scores differently at different effort levels, inside different agent software, and even across versions of the same software. Also the limits the report admits: sparse search and replay could fail in cases nobody has tested, and a gap remains on the hardest tasks.

- **Main figure:** score and answer length, plotted against effort.
- **Reader's check:** how much luck a score contains. The 453 out of 480 in [chapter 27](#27-keeping-the-cache-for-days) is 94.4%, give or take at least 1 point.
- **Outside tests:** six testers outside DeepSeek had measured both 1017 and 1214 by 21 December 2026. [Appendix F](appendices/F-outside-evaluations.md) lists all 31 tests that both versions took. 1214 is ahead in 24 of them.
- **Sources:** **V4.1** [§5.3](https://arxiv.org/html/2609.19969v1#S5.SS3), [§5.3.1](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS1), [§5.3.3](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS3), [§5.3.4](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS4), [§5.3.5](https://arxiv.org/html/2609.19969v1#S5.SS3.SSS5), [§6](https://arxiv.org/html/2609.19969v1#S6), [Appendix B](https://arxiv.org/html/2609.19969v1#A2), [Figure 11](https://arxiv.org/html/2609.19969v1#A2.F11), [Table 3](https://arxiv.org/html/2609.19969v1#S5.T3); **V4** [§5.3](https://arxiv.org/html/2606.19348v1#S5.SS3), [§5.3.1](https://arxiv.org/html/2606.19348v1#S5.SS3.SSS1), [§5.4](https://arxiv.org/html/2606.19348v1#S5.SS4); **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (the model card), [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`evaluation/README.md`), [DeepSWE](https://github.com/datacurve-ai/deep-swe), [Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1), [MathArena Apex](https://matharena.ai/apex/), [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench), [Vals AI](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214), [MathArena](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare), [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash), [ARC Prize](https://arcprize.org/results/deepseek-v4-1-flash-1214), [LiveBench](https://livebench.ai/), [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)
- **Draft:** [chapters/29-measuring-the-model.md](chapters/29-measuring-the-model.md), 21 December 2026

### 30. What changed in 1214

*About 10 pages. Builds on chapters [22](#22-what-the-model-reads-and-writes) and [29](#29-measuring-the-model).*

The design and settings are the same. The weights are new, and prompts are built more safely: text that only looks like a control token is now treated as ordinary text. Shows how to compare two releases, first file by file and then weight by weight, and what outside tests say about the gains.

- **Main figure:** a timeline from September to December.
- **Reader's check:** whether the vision encoder's training went on from October's weights. Three distances and the rule of the right angle settle it.
- **Not public:** how 1214 was trained. Its weights show only that the training went on from October's.
- **Sources:** **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (all files, and slices of the weights), [October repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base), [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), **[changelog](https://api-docs.deepseek.com/updates/)**, **[1214 announcement](https://api-docs.deepseek.com/news/news261214/)**, [October announcement](https://api-docs.deepseek.com/news/news261017/), [Vals AI](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214), [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash)
- **Draft:** [chapters/30-what-changed-in-1214.md](chapters/30-what-changed-in-1214.md), 22 December 2026

### 31. The build plan

*About 13 pages. Builds on chapters [16](#16-the-whole-model-counted), [20](#20-splitting-the-model-across-gpus), [21](#21-the-pre-training-run), [24](#24-post-training-v41) and [30](#30-what-changed-in-1214).*

Gathers the blueprint pages into one plan and puts the work in order. Six stages each end at a hold point, a test that must pass before the next stage begins, and other work runs beside them. Sorts the evidence by how firm it is, and lists the eight choices the public record leaves open, each with the cheapest test that could decide it. Closes with a smaller version at a thousandth of the size: what it can test, and what only the full size shows.

- **Main figure:** six stages and their hold points, with the work that runs beside them.
- **Reader's check:** the parameters and cache bytes of the smaller version, 775,426,464 and 712, against the release's 763,205,315,794 and 890. A second check works out the memory its training state needs.
- **Not public:** how 1214 was trained, the data before it became tokens, the machines and the time, the post-training data and tasks, and why the shapes were chosen.
- **Sources:** the blueprint pages; **[V4.1 report](https://arxiv.org/abs/2609.19969)**, **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)**, [How to Scale Your Model](https://jax-ml.github.io/scaling-book), [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
- **Draft:** [chapters/31-the-build-plan.md](chapters/31-the-build-plan.md), 22 December 2026

## Appendices

- **A.** [`config.json`, field by field](appendices/A-config-field-guide.md): what every value means, and where the book explains it
- **B.** [Worked numbers](appendices/B-worked-numbers.md): the counts behind the book, with their working
- **C.** [Number formats](appendices/C-number-formats.md)
- **D.** [Symbols and glossary](appendices/D-symbols-glossary.md)
- **E.** [What isn't public](appendices/E-what-is-not-public.md): the evidence and the stand-in for each gap
- **F.** [Outside evaluations](appendices/F-outside-evaluations.md): every test that both 1017 and 1214 took

## Numbers already checked

The reader's checks only work if they come out right. The main ones were tried between 15 and 22 December 2026, using the settings and code DeepSeek has released.

| Chapter | Number | Working | Published | Result |
|---|---|---|---|---|
| [4](#4-the-transformer) | V1 67B cache | 95 × 8 × 128 × 2 × 2 | 389,120 bytes | Exact |
| [7](#7-smaller-entries-from-multi-query-attention-to-mla) | V3.2 cache | 61 × (528 + 128 + 132) | 48,068 bytes | Exact |
| [8](#8-fewer-entries-compressed-sparse-attention) | V4-Flash cache | 21 × (584 + 68) ÷ 4 + 20 × 584 ÷ 128 | 3,514 bytes | 3,514.25 |
| [11](#11-fewer-bits-fp8-and-fp4) | V4.1 cache | 3 × 356 ÷ 2 + 356 | 890 bytes | Exact |
| [16](#16-the-whole-model-counted) | Routed experts | (40 × 384 + 3 × 128) × 35,389,440 | 557,171,343,360 | Exact |
| [16](#16-the-whole-model-counted) | All parameters | Every weight in the released model code | 763,205,315,794 | Exact |
| [16](#16-the-whole-model-counted) | Size of the weight files | Those parameters in their four formats, plus 23.6 GB of scales | 510,286,023,000 bytes | Exact |
| [16](#16-the-whole-model-counted) | Active, reading a token | The first 20 layers | 8B | 7.9B |
| [16](#16-the-whole-model-counted) | Active, writing a token | All 40 layers | 16B | 16.1B |
| [16](#16-the-whole-model-counted) | Extra calculation per token, 4K to 1M of context | 10.77 to 13.50 billion weighted operations | "1/4" | 25.3% |
| [21](#21-the-pre-training-run) | Training compute | 45T × 16B × 6 | 4.3 × 10²⁴ (Epoch AI) | Same |

- **V4-Flash:** an entry holds 583 bytes, and 3,509 bytes per token would follow. FlashMLA pads its seven bytes of scales to eight. That makes 584 bytes for an entry, and the reported 3,514 per token.
- **Parameters:** the total splits into 551.6B for the main network, 196.9B for Engram, 14.2B for DSpark and 0.5B for vision. The published counts and file size are Hugging Face's. Its counts leave out the scales that FP8 and FP4 weights share, but the file size includes them.
- **Extra calculation:** FP8 operations count as half, FP32 and BF16 as one, and FP4 index scoring as a quarter. That gives the report's quarter. Other reasonable ways of counting give 24% to 38%.

## Where the writing stands

All 31 chapters and six appendices are drafted. [Chapter 7](chapters/07-smaller-entries.md) set the pattern on 15 December 2026, and chapters 8 to 20 followed by 20 December. Chapters 1 to 6 and 21 to 31, and all six appendices, were written anew to the same pattern on 21 and 22 December.

Every chapter has three figures of its own, a check for the reader and a table of sources. The core chapters also list what isn't public. For every chapter, scripts have compared the numbers, the quoted words and the links with the released files and with pinned copies of the sources.

**If DeepSeek publishes more** (training details for 1214, base weights or a revised report), chapters [17](#17-data), [20](#20-splitting-the-model-across-gpus), [21](#21-the-pre-training-run), [24](#24-post-training-v41) and [30](#30-what-changed-in-1214) would change most.

## Coverage

A script checked that every technical section of the V4 and V4.1 reports, every setting in 1214's `config.json`, and every [known gap](sources/catalogue.md#known-gaps) belongs to at least one chapter. Of the 180 sources in the catalogue, 174 stand in the source table of a chapter or an appendix. The other six are background reading: the [OCP specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), [Raschka's architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash/), [DeepSeek's September announcement](https://api-docs.deepseek.com/news/news260910/), and three articles in Chinese: [DeepSeek's Zhihu post](https://zhuanlan.zhihu.com/p/2095560295930508953) (to check), [a critical reading of the report](https://zhuanlan.zhihu.com/p/2081390789737957346) (to check) and [a section-by-section explanation](https://zhuanlan.zhihu.com/p/2081473793592128921) (to check).

### The V4.1 report, section by section

| Section | Chapters |
|---|---|
| 1 Introduction | [1](#1-the-model-youre-going-to-build), [6](#6-training-on-many-machines), [11](#11-fewer-bits-fp8-and-fp4), [16](#16-the-whole-model-counted), [17](#17-data), [21](#21-the-pre-training-run) |
| 2.1 Overview | [1](#1-the-model-youre-going-to-build), [14](#14-engram-facts-in-a-lookup-table), [15](#15-images-deepseek-vit), [16](#16-the-whole-model-counted), [18](#18-optimisers) |
| 2.1.1 Multimodal Architecture | [12](#12-experts), [15](#15-images-deepseek-vit), [18](#18-optimisers) |
| 2.2 Causal Encoder-Decoder (CED) | [9](#9-reading-with-half-the-network-the-causal-encoder-decoder) |
| 2.3 Compressed Sparse Attention 2 (CSA2) | [7](#7-smaller-entries-from-multi-query-attention-to-mla), [8](#8-fewer-entries-compressed-sparse-attention), [10](#10-fewer-layers-that-store-csa2) |
| 2.3.1 Cross-Layer KV and Index Reuse | [10](#10-fewer-layers-that-store-csa2) |
| 2.3.2 Hierarchical Sparse Indexer | [10](#10-fewer-layers-that-store-csa2), [24](#24-post-training-v41) |
| 2.4.1 Single-Pass mHC | [13](#13-the-residual-stream-single-pass-mhc) |
| 2.4.2 Engram | [11](#11-fewer-bits-fp8-and-fp4), [14](#14-engram-facts-in-a-lookup-table) |
| 2.4.3 DSpark | [24](#24-post-training-v41), [28](#28-dspark-drafting-ahead) |
| 2.4.4 FP4 Main KV Cache | [11](#11-fewer-bits-fp8-and-fp4), [24](#24-post-training-v41) |
| 2.5 Optimization | [14](#14-engram-facts-in-a-lookup-table), [15](#15-images-deepseek-vit), [18](#18-optimisers), [21](#21-the-pre-training-run) |
| 3.1.1 Multimodal Training Infrastructure | [15](#15-images-deepseek-vit), [20](#20-splitting-the-model-across-gpus), [21](#21-the-pre-training-run) |
| 3.1.2 Attention Sharing Training for CSA2 | [10](#10-fewer-layers-that-store-csa2), [20](#20-splitting-the-model-across-gpus) |
| 3.1.3 Engram | [11](#11-fewer-bits-fp8-and-fp4), [14](#14-engram-facts-in-a-lookup-table), [15](#15-images-deepseek-vit), [19](#19-kernels), [20](#20-splitting-the-model-across-gpus) |
| 3.2 Inference System | [10](#10-fewer-layers-that-store-csa2), [13](#13-the-residual-stream-single-pass-mhc), [15](#15-images-deepseek-vit), [19](#19-kernels), [26](#26-running-the-model) |
| 3.2.1 Persistent KV Cache Management | [27](#27-keeping-the-cache-for-days) |
| 3.2.2 SWA Bounded Replay | [9](#9-reading-with-half-the-network-the-causal-encoder-decoder), [24](#24-post-training-v41), [27](#27-keeping-the-cache-for-days) |
| 4.1 Data Construction | [15](#15-images-deepseek-vit), [17](#17-data) |
| 4.2.1 Model Setups | [4](#4-the-transformer), [8](#8-fewer-entries-compressed-sparse-attention), [9](#9-reading-with-half-the-network-the-causal-encoder-decoder), [10](#10-fewer-layers-that-store-csa2), [12](#12-experts), [13](#13-the-residual-stream-single-pass-mhc), [15](#15-images-deepseek-vit), [16](#16-the-whole-model-counted), [21](#21-the-pre-training-run) |
| 4.2.2 Training Setups | [2](#2-networks-that-learn), [8](#8-fewer-entries-compressed-sparse-attention), [12](#12-experts), [13](#13-the-residual-stream-single-pass-mhc), [14](#14-engram-facts-in-a-lookup-table), [15](#15-images-deepseek-vit), [17](#17-data), [18](#18-optimisers), [20](#20-splitting-the-model-across-gpus), [21](#21-the-pre-training-run) |
| 4.3 Evaluations | [21](#21-the-pre-training-run) |
| 5.1.1 Large-Scale Agent Task Synthesis | [24](#24-post-training-v41), [25](#25-training-agents-at-scale) |
| 5.1.2 RL in Synthesized Tasks | [24](#24-post-training-v41), [25](#25-training-agents-at-scale) |
| 5.1.3 Running Agents at Massive Scale: DSec | [25](#25-training-agents-at-scale) |
| 5.1.4 Controllable Reasoning Effort in RL | [22](#22-what-the-model-reads-and-writes), [24](#24-post-training-v41) |
| 5.2.1 Overall Workflow | [25](#25-training-agents-at-scale) |
| 5.2.2 Mitigating Length Bias and Off-Policy Effects | [25](#25-training-agents-at-scale) |
| 5.2.3 Performance Optimization | [25](#25-training-agents-at-scale) |
| 5.2.4 Large-Scale On-Policy Distillation | [24](#24-post-training-v41) |
| 5.3 Evaluation | [29](#29-measuring-the-model) |
| 6 Conclusion, Limitations, and Future Directions | [29](#29-measuring-the-model) |
| Appendix B. Evaluation Details | [29](#29-measuring-the-model) |
| Appendix C. Exponential Token Penalty in Reasoning Effort Control | [24](#24-post-training-v41) |

### The settings in `config.json`

| Chapter | Settings |
|---|---|
| [4](#4-the-transformer) | `hidden_act`, `rms_norm_eps` |
| [7](#7-smaller-entries-from-multi-query-attention-to-mla) | `num_attention_heads`, `num_key_value_heads`, `head_dim`, `q_lora_rank`, `o_lora_rank`, `o_groups` |
| [8](#8-fewer-entries-compressed-sparse-attention) | `sliding_window`, `index_n_heads`, `index_head_dim`, `index_topk`, `qk_rope_head_dim`, `rope_theta`, `compress_rope_theta`, `rope_scaling` and its five settings, `max_position_embeddings` |
| [10](#10-fewer-layers-that-store-csa2) | `compress_ratios`, `kv_source_layer_ids`, `index_source_layer_ids`, `candidate_source_layer_id`, `candidate_topk_blocks`, `candidate_block_size` |
| [11](#11-fewer-bits-fp8-and-fp4) | `quantization_config`: `quant_method`, `activation_scheme`, `weight_block_size`, `scale_fmt`, `expert_dtype` |
| [12](#12-experts) | `n_routed_experts`, `n_shared_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `scoring_func`, `topk_method`, `norm_topk_prob`, `routed_scaling_factor`, `swiglu_limit` |
| [13](#13-the-residual-stream-single-pass-mhc) | `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` |
| [14](#14-engram-facts-in-a-lookup-table) | `engram_layer_ids`, `engram_num_embeddings`, `engram_max_ngram_size`, `engram_vocab_size`, `engram_n_heads`, `engram_head_dim`, `engram_pad_token_id`, `engram_compressed_vocab_size` |
| [15](#15-images-deepseek-vit) | `vision_config`: `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `intermediate_size`, `patch_size`, `rope_theta`, `downsample_ratio`, `max_image_tokens`, `min_pixels`, `max_wh_ratio` |
| [16](#16-the-whole-model-counted) | `architectures`, `model_type`, `dtype`, `transformers_version`, `vocab_size`, `hidden_size`, `num_hidden_layers`, `attention_bias`, `attention_dropout`, `initializer_range`, `use_cache`, `tie_word_embeddings` |
| [22](#22-what-the-model-reads-and-writes) | `bos_token_id`, `eos_token_id`, `pad_token_id`, `image_token_id` |
| [28](#28-dspark-drafting-ahead) | `num_nextn_predict_layers`, `dspark_block_size`, `dspark_noise_token_id`, `dspark_target_layer_ids`, `dspark_markov_rank`, `dspark_n_routed_experts`, `dspark_num_experts_per_tok` |
