# 9. Reading with half the network: the Causal Encoder-Decoder

*Part II, A smaller memory. First draft, 15 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 8](08-fewer-entries.md) put a ceiling on what each new token reads. This chapter turns to the prompt. Before a model can write anything, it has to read the whole prompt, and in an ordinary network every prompt token passes through every layer. The chapter starts with YOCO, a 2024 design in which the top half of the network stores nothing of its own, so that a prompt can skip it. It ends with DeepSeek-V4.1-Flash-1214, which keeps most of that saving but lets each upper layer keep its own short window. The price is a small approximation, made on purpose.

**New to this?** Read from the top. The chapter uses windows and long-range stores from [chapter 8](08-fewer-entries.md), and layers and the residual stream from [chapter 4](04-the-transformer.md).

**Already know YOCO?** Start at [What V4.1 changed](#what-v41-changed), or at [the blueprint page](#the-blueprint-page). It shows how the split into two halves follows from settings that never mention an encoder.

## The problem

A model answers in two phases. First it reads the prompt, all of its tokens at once, which is called **prefill**. Then it writes the answer one token at a time, which is called **decode**. [Chapter 7](07-smaller-entries.md) and [chapter 8](08-fewer-entries.md) were about decode: what each new token has to read. This chapter is about prefill.

Agents shift the work towards prefill. An agent calls tools, and every result it gets back is more text to read. V4's report compared two ways of answering search questions with V4-Pro ([Table 10](https://arxiv.org/html/2606.19348v1#A2.T10)). With agentic search, an answer took 16.2 tool calls on average, read 13,649 tokens and wrote 1,526. That's about 9 tokens read for every token written. V4.1's report starts from the same point: tool calls generate many prefill requests, and each one is expensive when the cache misses ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)).

To count the cost, this chapter uses **layer steps**: one layer run on one token. V4.1 has 40 layers ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). In an ordinary network of that depth, reading a prompt of N tokens takes 40 × N layer steps, because every token passes through every layer. A prompt of 100,000 tokens takes 4 million.

Most of that work produces nothing the model looks at directly. A token's output from the last layer is a guess at the next token, and inside a prompt the next token is already known, except after the last one. What reading leaves behind are the entries each layer stores for later tokens to read (chapter 7). So the real question is which entries writing needs, and whether they can be made without running every layer on every token.

In an ordinary network, they can't. Each layer makes its entries from its own input, which is the output of the layer below. A token's entry in layer 39 exists only once the token has passed through layers 0 to 38. Writing reads those entries for every token of the prompt, so every token has to pass through every layer.

## How it works

Figure 9.1 shows where this section ends up. Each cell is one layer step. The prompt is drawn as 20 columns, far fewer than a real prompt.

![Figure 9.1. Which layers run for which tokens, in an ordinary 40-layer network and in V4.1, not to scale. Each panel is a grid with a row for each layer, layer 0 at the bottom, and a column for each token. 20 columns stand for a prompt, and the last 2 of them for its last 128 tokens. Then 4 columns stand for an answer being written. In the ordinary network, every cell is filled. In V4.1, layers 0 to 19 run on every prompt token. For most of the prompt, layer 20 only makes its store entries, and layers 21 to 39 don't run at all. Layers 20 to 39 run in full only on the last 128 tokens. Every token of the answer runs through all 40 layers in both networks.](figures/09-1-which-layers-run.svg)

*Figure 9.1. Which layers run for which tokens, while reading a prompt and then while writing.*

### One store for the top half: YOCO

YOCO, short for You Only Cache Once, was published in May 2024 by researchers at Microsoft Research and Tsinghua University ([§2](https://arxiv.org/html/2405.05254v2#S2)). It splits a network of L layers into two halves. The lower half, the **self-decoder**, uses only attention with a cache of fixed size, such as a sliding window. Its output is turned, once, into a single set of keys and values for the whole sequence. Each layer of the upper half, the **cross-decoder**, reads that one set with queries of its own, and stores nothing. In both halves, each token sees only the tokens before it.

That saves memory. A Transformer stores entries for every token in every layer. YOCO stores one set for the whole upper half, plus the lower half's windows, whose size doesn't grow with the sequence. The paper puts the saving at roughly L times ([§2.3](https://arxiv.org/html/2405.05254v2#S2.SS3)).

It also changes reading. The upper half's keys and values depend only on the lower half's output. So reading can stop at the end of the lower half, which the paper calls an **early exit**. The shared keys and values are made from the lower half's output, and only the last token goes on through the upper half, to predict the first token of the answer. The result is exactly what a full run would give. That alone halves the work of reading a long prompt, and YOCO saves more because the lower half's attention doesn't grow with the prompt. For a prompt of 512K tokens, YOCO's prefill took under 6 seconds, where the Transformer it was compared with took about 180. At 32K tokens it was about 3 times as fast ([§2.3](https://arxiv.org/html/2405.05254v2#S2.SS3)).

The name is worth a note. The original Transformer, built for translation, had an encoder, which read the input with every token seeing every other, and a decoder, which wrote the output one token at a time ([chapter 4](04-the-transformer.md)). Both of YOCO's halves work like that decoder, so the paper calls the design a decoder-decoder. V4.1 calls its version a **Causal Encoder-Decoder**, or CED. The lower half encodes the prompt for the upper half, and *causal* says that, unlike the original encoder, each token still sees only the ones before it.

### What V4.1 changed

V4.1's report names YOCO as its inspiration and describes what it changed as improvements to the store's capacity and to the depth of the computation behind its entries ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). The bottom 20 of V4.1's 40 layers form the **encoder** and the top 20 the **decoder** ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). Figure 9.2 compares the two designs layer by layer, drawing YOCO with 40 layers too.

![Figure 9.2. Where each layer's long-range keys and values come from, in YOCO and in V4.1, both drawn with 40 layers, layer 0 at the bottom. In YOCO, layers 0 to 19 keep only a window, and layers 20 to 39 keep nothing of their own. They all read one set of keys and values made from the output of layer 19. In V4.1, every layer keeps its own window. Layers 2, 8 and 14 build stores that layers 2 to 7, 8 to 13 and 14 to 19 read. Layer 20 builds a store from the output of layer 19, and layers 20 to 39 read it.](figures/09-2-where-keys-come-from.svg)

*Figure 9.2. Windows and stores, layer by layer, in YOCO and in V4.1.*

Three things differ from YOCO.

**The encoder reads long-range stores too.** YOCO's lower half has only its windows. In V4.1, 18 of the 20 encoder layers also read one of chapter 8's long-range stores, with an entry for every 2 tokens. Layers 2, 8 and 14 build them, and each store is read by the layers up to the next one ([chapter 10](10-fewer-layers-that-store.md) covers this sharing). So the encoder's output for a token draws on the whole prompt, not just on the 128 tokens before it.

**The decoder's store is made from the encoder's output.** Layer 20, the first decoder layer, builds a store with one entry per token, and layers 20 to 39 all read it. Its entries are made from layer 20's input, which is the encoder's output. The report's equation 1 puts it generally: a decoder layer's entries are the hidden state after the first L/2 layers, multiplied by weights that belong to that decoder layer ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). In V4.1-Flash, layer 20 is the only decoder layer with such weights. The index keys that the decoder's indexers score against come from layer 20 as well: in the code, only a layer that builds a store makes index keys, and the others read that layer's ([`Indexer`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L498)). The one store costs 356 bytes per token (chapter 8) and serves all 20 decoder layers. Each decoder layer still makes its own queries from its own input, but a query is needed only for the token being processed, and nothing is stored from it.

**Each decoder layer keeps its own window.** This is the real departure. YOCO's upper layers store nothing. Each of V4.1's decoder layers keeps a window of the last 128 tokens, made from its own input, exactly as in chapter 8. The report says this "effectively increases the computational depth of local KV generation" ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). In YOCO, every upper layer sees the recent tokens only as the lower half left them. In V4.1, layer 30 sees the last 128 tokens as layer 29 left them, so the nearest tokens, often the ones that matter most for the next token, get the full depth of the network.

The window breaks YOCO's exact early exit. Before writing the first token, each decoder layer needs window entries for the last 127 tokens of the prompt, and those entries are made from the layer below's output at those tokens. So the decoder has to run on the end of the prompt.

### What an exact rebuild costs

Start at the top and work down. To predict the first token of the answer, layer 39 needs its output for the last prompt token. That output reads layer 39's window: entries for the last 128 tokens, made from layer 38's outputs at those tokens. So layer 38 has to run on the last 128 tokens. Each of them reads its own window of 128, and together they reach 127 tokens further back, so layer 37 has to run on the last 255. Every layer further down needs 127 more than the one above. Layer 20 runs on the last 2,414 tokens and reads the encoder's output for the last 2,541.

An exact rebuild is a staircase (Figure 9.3), and it adds up to 24,150 layer steps. The report states the same rebuild more simply: run the 20 decoder layers over the last 20 × 128 = 2,560 tokens ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). That would be 51,200 layer steps, but each layer can stop where the staircase says.

![Figure 9.3. The tokens each decoder layer must run on before writing, counted back from the end of the prompt. For an exact rebuild, layer 39 runs on the last token, layer 38 on the last 128, and each layer below on 127 more than the one above, down to 2,414 for layer 20. Layer 20 reads the encoder's output for the last 2,541 tokens. In all, that's 24,150 layer steps. Bounded replay runs every decoder layer on the last 128 tokens, 2,560 layer steps. A dashed outline shows the report's simpler estimate: all 20 decoder layers over the last 2,560 tokens.](figures/09-3-exact-rebuild.svg)

*Figure 9.3. An exact rebuild of the decoder's windows, against bounded replay.*

Is 24,150 a lot? Next to a prompt of 100,000 tokens, which takes 2 million layer steps in the encoder, it's 1.2%. But agents rarely send one long prompt and stop. They work in many turns, each adding a tool result to a conversation whose earlier parts are already cached. The report points out that for many turns with short prompts, this cost is no longer small ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). A turn shorter than 2,541 tokens makes it worse: the rebuild needs the encoder's output for tokens from earlier turns, and a cache keeps entries, not layer outputs. The other exact option, keeping the decoder's windows from the last turn and running the decoder on every new token, saves nothing at all.

### Bounded replay

V4.1 takes a cheaper route, which the report calls **Decoder SWA Bounded Replay**. SWA stands for sliding-window attention. The decoder runs only on the last 128 tokens of the prompt, and every decoder window is cut at the start of that stretch: if the stretch starts at token s, token i sees window entries from max(s, i − 127) to i ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). That's 20 × 128 = 2,560 layer steps, whatever the prompt's length, and about a ninth of the staircase.

The windows this leaves for writing are not the ones a full run would leave. In each decoder window, the first token of the stretch sees only itself, the second sees two tokens, and only the last sees all 128. Their outputs make the next layer's window entries, so the difference carries upwards. Only layer 20's window entries are exact, because they're made straight from the encoder's output. DeepSeek accepts this. The report says plainly that the replay doesn't give the same result as a full run, and that its effect on quality is negligible ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)).

### Why the error can stay small

Three things limit the damage.

**The cut affects only the windows.** The encoder still runs on every token, so layer 20's store holds an exact entry for every token of the prompt. A token near the start of the stretch loses its neighbours from its window, but their store entries are still there for the indexers to choose.

**Windows relay less than they seem to.** Chapter 8 noted that information can travel another window's length with each layer, but that each step can drop details. PowerAttention, published in March 2025 by Lida Chen and colleagues at Fudan University and elsewhere, measured how much. They took a 28-layer model and trained it further to use a window of about 2K tokens, so information could in theory travel about 56K tokens. The model found a hidden passkey reliably only up to about 12K tokens, and the authors estimate that information fades to almost nothing after 6 layers ([§4.3](https://arxiv.org/html/2503.03588v1#S4.SS3)). V4.1's report cites this result: the window's effective reach is much smaller than its theoretical 128 × 20 ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)).

**The model is trained for it.** The same replay is simulated during post-training, so the model learns to work with the cut windows ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)).

DeepSeek publishes no measurements of the error. Two outside teams have measured it. The SGLang team ran AIME 2026 on four GB300 GPUs with the replay off and on, and got 453 of 480 answers right both times ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)). Its post doesn't say whether this was the decoder's replay, the encoder's ([chapter 27](27-keeping-the-cache-for-days.md#when-the-windows-are-gone)) or both. The vLLM team saw no meaningful difference on GSM8K and GPQA, with gaps within about 1.5 standard errors ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).

### Where the replay fits

The replayed windows are used only to write the answer. They never go into the **prefix cache**, which keeps the entries of earlier prompts so that a later request starting with the same tokens can skip reading them ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). This shapes what a service keeps between turns. The decoder's windows are rebuilt for every prompt, so only the encoder's windows are worth keeping. DeepSeek's deployment notes say its service stores the windows of the first 20 layers only: 20 layers × 134 tokens × 528 bytes = 1,415,040 bytes per session ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L223)). All 40 windows would take 2.7 MB (chapter 8). How long they're kept is [chapter 27](27-keeping-the-cache-for-days.md)'s subject.

The replay also sets a minimum. The decoder needs the encoder's output for the last 128 tokens of the prompt, and the cache holds entries, not layer outputs. So those tokens pass through the encoder on every turn, even when they were cached. DeepSeek's service never counts the last 134 tokens of a prompt as cached: 128 for the window and 6 for speculative decoding, which sometimes has to take back tokens it has written ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L245)).

So for a turn that adds n new tokens, with n at least 128, reading costs 20 × n + 2,560 layer steps. An ordinary network that kept all 40 of its windows would need 40 × n. The two are equal at 128 tokens:

| New tokens in the turn | Ordinary network, all windows kept | V4.1, bounded replay |
|---|---|---|
| 50 | 2,000 | 5,120 |
| 128 | 5,120 | 5,120 |
| 500 | 20,000 | 12,560 |
| 2,000 | 80,000 | 42,560 |
| 10,000 | 400,000 | 202,560 |

*Calculated, in layer steps. V4.1's encoder always runs on at least the last 128 tokens.*

A turn of 50 tokens costs more than twice as much as in the ordinary network. From about 2,000 tokens up, V4.1 needs little more than half.

### What it saves, and what it doesn't

For a long prompt, the decoder's fixed 2,560 layer steps hardly count, and reading costs half as much as in an ordinary network. The report puts this as prefill falling from O(NL) to about O(NL/2), for N tokens and L layers ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). In parameters, V4.1 uses 8 billion for each token it reads and 16 billion for each token it writes ([§1](https://arxiv.org/html/2609.19969v1#S1)). Writing gains nothing: each new token still runs through all 40 layers.

Measured gains are smaller than 2 times. With batches of eight prompts of 8K tokens, the SGLang team measured 1.56 times the prefill throughput on eight H200 GPUs and 1.37 times on four GB300s. The vLLM team measured 30 to 40% less prefill time, but only once the shortened layers were captured in CUDA graphs. Without them, the cost of launching many small tasks on the GPU outweighed the saving on short prompts, and a prompt of 1K tokens took up to 12% longer than with the replay off.

There are two other costs. Pre-training gains nothing: every token's output is compared with the token that follows, so every token needs all 40 layers. And a service can no longer report how likely the model found each prompt token, which some evaluations use, because the decoder never runs on most of them. SGLang's version of the replay doesn't support these input log-probabilities.

## The blueprint page

This page covers how DeepSeek-V4.1-Flash-1214 splits into an encoder and a decoder, and what changes when it reads a prompt. The windows and stores themselves are in [chapter 8](08-fewer-entries.md), and which layers build a store is in [chapter 10](10-fewer-layers-that-store.md).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

Neither `config.json` nor `inference/model.py` mentions an encoder or a decoder. The split follows from where the stores are built. Layer 20 is the last layer that builds one, every layer above it reads that store, and its entries are made from layer 20's input, which is layer 19's output. DeepInfer, DeepSeek's inference engine, finds the split the same way: its rule is the first layer that stores one entry per token ([`config.py`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/hugging_face/config.py#L162)).

| Setting in `config.json` | Value | What it means here | Status |
|---|---|---|---|
| `num_hidden_layers` | 40 | 20 layers in the encoder and 20 in the decoder | Reported |
| `sliding_window` | 128 | Each layer's window, and the length of the replay | Reported |
| `compress_ratios` | 0 for layers 0 and 1, 2 for 2 to 19, 1 for 20 to 39 | A store entry for every 2 tokens in the encoder, for every token in the decoder | Reported |
| `kv_source_layer_ids` | 2, 8, 14, 20 | Layers that build a store. Layer 20 is the only one in the decoder | In the code |
| `index_source_layer_ids` | 2, 8, 14, 20, 24, 28, 32, 36 | Layers that run their own indexer. The decoder's 5 all use layer 20's index keys | In the code |
| `engram_layer_ids` | 1, 14 | Both in the encoder ([chapter 14](14-engram.md)) | In the code |
| `dspark_target_layer_ids` | 37, 38, 39 | Layers whose inputs the drafting module reads, all in the decoder ([chapter 28](28-dspark-drafting-ahead.md)) | In the code |

*`compress_ratios` has 3 more values, for the drafting module (chapter 8).*

The report's equation 1 also gives each decoder layer weights for the scores that decide how tokens are merged. V4.1-Flash's decoder store doesn't merge, so layer 20 has no such weights (chapter 8).

### Layer by layer

| Layers | Half | Window | Long-range store it reads | While reading a prompt, runs on |
|---|---|---|---|---|
| 0 and 1 | Encoder | Its own | None | Every token |
| 2 to 7 | Encoder | Its own | Layer 2's | Every token |
| 8 to 13 | Encoder | Its own | Layer 8's | Every token |
| 14 to 19 | Encoder | Its own | Layer 14's | Every token |
| 20 | Decoder | Its own | Its own, built from the encoder's output | Every token for its store entries, the last 128 for the rest |
| 21 to 39 | Decoder | Its own | Layer 20's | The last 128 tokens |

*Status: the halves and the last column are reported, the rest is in the code. The reference code in the 1214 repository runs every layer on every prompt token ([the loop in `Transformer.forward`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1264)), so it gives the exact results that the replay approximates.*

### Order of steps

Status: reported in [§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2) and [§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2), with the details of step 2 from [`Block.forward`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L970) and `Attention` in `inference/model.py`. The steps are for one prompt of N tokens, with N at least 128, and s = N − 128.

1. **Encoder.** Run layers 0 to 19 over all N tokens, as in any network. Their windows and stores fill as in chapter 8, and layers 1 and 14 make their Engram lookups.
2. **The decoder's store.** For every token, form layer 20's input from layer 19's output: mix the 4 copies of the residual stream into one ([chapter 13](13-the-residual-stream.md)), then apply layer 20's RMSNorm. Make the token's store entry and index key from that input, as in chapter 8's steps 2 to 5 with m = 1.
3. **Replay.** Run layers 20 to 39 over tokens s to N − 1 only. In every decoder window, token i sees entries from max(s, i − 127) to i. Reading layer 20's store doesn't change: the indexers may still choose any entry up to each token's own position.
4. **First token.** Layer 39's output for token N − 1 predicts the first token of the answer.
5. **Writing.** Keep the decoder's windows from step 3 and start writing. Every new token runs through all 40 layers, and its entries go into the windows and stores as usual.
6. **Caching.** The stores, layer 20's included, can be kept for later requests ([chapter 27](27-keeping-the-cache-for-days.md)). The decoder's windows from step 3 never are.

The same steps as formulas, where `mix` combines the 4 copies of the residual stream and `Wc` is layer 20's `compressor.wkv`. Each entry is then rotated and stored in FP4, as in chapter 8.

```text
x_t   = RMSNorm(mix(h_t))            h_t: layer 19's output for token t, every t
c_t   = RMSNorm(x_t · Wc)            layer 20's entry, read by layers 20 to 39

replay, layers 20 to 39, tokens s to N − 1, where s = N − 128:
window(i) = entries of tokens max(s, i − 127) to i

reading N tokens, in layer steps:
ordinary network       40 × N
exact rebuild          20 × N + 24,150
bounded replay         20 × N + 2,560
```

### What the engines do

The 1214 repository has no replay, so the engines that serve V4.1 each build their own. Each runs the encoder on the whole prompt and the decoder on its end, but they cut in slightly different places:

| Engine | Runs on every prompt token | Runs on the end only | Tokens at the end | On unless switched off |
|---|---|---|---|---|
| DeepInfer | Layers 0 to 19, and layer 20's store | Layers 20 to 39 | 140 | No |
| SGLang | Layers 0 to 20 | Layers 21 to 39 | 128 at most | No |
| vLLM | Layers 0 to 20 | Layers 21 to 39 | 128 | Yes |

*Status: DeepInfer in the code, SGLang and vLLM reported in their posts ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).*

DeepInfer cuts inside layer 20. It forms layer 20's input for every token, keeps that for the store, and passes only the last tokens on ([`decoder_layer.py`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/decoder_layer.py#L137)). The other two run layer 20 in full on every token, which costs one more layer step per token. DeepInfer's README gives 140 tokens for V4.1: the window, plus room for speculative decoding to take back tokens ([README](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/README.md?plain=1#L25)). Its code refuses any number smaller than the window plus that room ([`prepare_tensor_input_v4.cpp`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp#L382)). It also has a `mask` mode, which runs the decoder on every token but narrows the windows in the same way ([`environ.py`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/environ.py#L207)).

### Changed from YOCO

| | YOCO | V4.1-Flash |
|---|---|---|
| Lower half's attention | A window, or another kind with a cache of fixed size | A window in every layer, and a long-range store in 18 of 20 |
| Upper half's long-range keys and values | One set, made from the lower half's output | One store, made from the encoder's output in layer 20 |
| Upper half's own window | None | In every layer, made from its own input |
| Upper half while reading | The last token | The last 128 tokens |
| Same result as a full run | Yes | No: the windows are cut at the start of the 128 |

*Status: YOCO from its [§2](https://arxiv.org/html/2405.05254v2#S2) and [§2.3](https://arxiv.org/html/2405.05254v2#S2.SS3). V4.1 reported, and in the code.*

## The reader's check

Count the layer steps for reading a prompt of 100,000 tokens, in an ordinary 40-layer network and in V4.1 with bounded replay. Try it before reading on.

| Network | Working | Layer steps |
|---|---|---|
| Ordinary | 100,000 × 40 | 4,000,000 |
| V4.1, encoder | 100,000 × 20 | 2,000,000 |
| V4.1, decoder | 128 × 20 | 2,560 |
| V4.1, in all | | **2,002,560** |

That's 50.06% of the ordinary network's work, which is what the report means by nearly half. With layer 20 run in full on every token, as SGLang and vLLM do, it's 100,000 × 21 + 128 × 19 = 2,102,432.

**A second check.** Add up the staircase of an exact rebuild. Layer 39 runs on 1 token, layer 38 on 128, and each layer below on 127 more than the one above.

| Layers | Working | Layer steps |
|---|---|---|
| 39 | 1 | 1 |
| 38 down to 20 | 19 × 128 + 127 × (1 + 2 + … + 18) = 2,432 + 127 × 171 | 24,149 |
| All 20 | | **24,150** |

That's 9.4 times the 2,560 of bounded replay, and 47% of the report's simpler estimate of 51,200.

## What isn't public

- **How CED compares with an ordinary network.** The report says CED performs comparably to the baseline, but gives no numbers, and doesn't say what the baseline was.
- **How large the replay's error is.** DeepSeek calls it negligible without publishing measurements. The outside tests cover only a few benchmarks.
- **How the replay was simulated in post-training:** which examples, where the stretch was cut, and how much training it took.
- **How the split was chosen:** why half and half, as in YOCO, and why the replay covers one window rather than two or three.
- **A variant that DeepInfer can run.** DeepInfer has a setting, `yoco_swa_share_hidden`, under which the decoder's windows are made from the encoder's output too ([`yoco.py`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/v4_modules/yoco.py#L28)). That would make the early exit exact again. It's off for V4.1's checkpoints ([`config.py`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/hugging_face/config.py#L48)), and neither report mentions such a model.

## Next

All 20 decoder layers read one store, built in layer 20, and the encoder's 18 long-range layers share three. [Chapter 10](10-fewer-layers-that-store.md) explains how V4.1 decides which layers build a store, which search one, and which reuse an earlier search, and how the decoder's searches are kept from growing with the context.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.2, §3.2.2, §4.2.1 | CED, bounded replay, the 8 and 16 billion parameters, the 20 and 20 layers | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), Table 10 | How much an agent reads and writes | `deepseek2026v4` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, and where the decoder's entries and index keys come from | `deepseek2026v41flash1214` |
| [YOCO](https://arxiv.org/abs/2405.05254) | The design CED builds on | `sun2024yoco` |
| [PowerAttention](https://arxiv.org/abs/2503.03588) | How far a window really reaches | `chen2025powerattention` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | How DeepSeek's engine finds the split and cuts the decoder's work | `deepseek2026deepinfer` |
| [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | The replay in DeepSeek's service, the windows it keeps, the cap on cache hits | `deepseek2026deployqa` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | Measured speed and accuracy, input log-probabilities | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Measured speed and accuracy | `vllm2026v41` |
