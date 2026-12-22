# 16. The whole model, counted

*Part III, The rest of the network. First draft, 18 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Chapters 7 to 15 took DeepSeek-V4.1-Flash-1214 apart, one piece at a time. This chapter puts it back together. It follows one token of a prompt and one token of an answer through the whole network, and reads the settings in `config.json`. Then it counts every parameter in the 48 released weight files, until the total matches the 763,205,315,794 that Hugging Face shows. Last, it counts what a token costs: the parameters it uses, and the work of writing it with a long context behind it.

**New to this?** Read [chapter 4](04-the-transformer.md) first, for the Transformer that all of it is built on. Each part of the model gets a paragraph here. It also has an earlier chapter of its own, linked where it comes up.

**Already know the parts?** Skip to [Counting the parameters](#counting-the-parameters), then go to [the blueprint page](#the-blueprint-page).

## The problem

How large is the model? DeepSeek answers in round numbers. The V4.1 report says it has 552 billion **backbone** parameters and 196 billion in Engram. A token uses 8 billion of them when it's read and 16 billion when it's written ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). Hugging Face counts 763 billion in the released files ([Hugging Face's record](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/revision/1589ebaad349c28fa53ee02584ff0b48c1728522)). A builder needs exact figures, and these leave three problems:

- **What each number covers.** The report doesn't say which parts make up the backbone. Its two figures add up to 748 billion, so about 15 billion of the parameters in the files belong to neither.
- **Parameters aren't bytes.** The weights are stored in four formats, from 4 to 32 bits a number. The scales beside them are in a fifth, and don't count as parameters. Hugging Face lists 557 billion parameters as I8, 8-bit integers, but the files hold only 279 billion bytes of them.
- **Parameters aren't work.** What a token costs depends on whether it's read or written, on the length of the context behind it, and on the formats its multiplications run in.

## How it works

The model has five parts, drawn together in Figure 16.1. The **embedding** turns each token into a vector. Then come 40 layers, and the **head**, which scores every token in the vocabulary as the next one. Beside them sit the **drafter**, which guesses a few tokens ahead, and the path that turns pictures into tokens. The sections below follow a token through these parts, read the settings, and then count.

![Figure 16.1. The whole of DeepSeek-V4.1-Flash-1214, drawn from the token numbers at the bottom to the scores at the top, with boxes not to scale. Token numbers from 0 to 129,279 pick rows of the embedding, 129,280 by 5,120, 661.9 million parameters, and a path for pictures of 485.3 million puts image tokens in the places of embedding rows. Each vector is copied 4 times and passes up through 40 layers, drawn as a stack of rows, 550.2 billion parameters in all. Layers 0 to 19 are the encoder, run on every token of a prompt. Layers 20 to 39 are the decoder, run on the last 128 tokens of a prompt and on every token written. Layers 0 and 1 read only a window of the last 128 tokens. Layers 2, 8 and 14 make entries of 2 tokens each and choose 512, for themselves and the 5 layers above each. Layer 20 makes an entry for every token from layer 19's output and picks 2,048 blocks of 8 entries, and layers 24, 28, 32 and 36 choose 512 of its entries in those blocks, for themselves and the 3 layers above each. Engram, 196.9 billion parameters, 196.6 billion of them in 2 tables, is added before layers 1 and 14. The drafter, 3 layers with 128 experts each and 14.2 billion parameters, takes the inputs of layers 37, 38 and 39 and shares the embedding and head. A panel shows the inside of every layer, from the bottom up: the 4 copies mixed into 1, RMSNorm and attention of 126.6 million parameters, a mix back into 4 copies, then the same around RMSNorm, a gate of 2.0 million, and 6 of 384 experts plus 1 shared, 35.4 million each. The mixing holds 1.0 million parameters and the norms 10,240. Attention reads a window of 128, and from layer 2 up 512 entries more. A layer holds 13.75 billion parameters, of which a token uses 377.3 million. At the top, the 4 copies are mixed into 1 and normalised, and the head, 129,280 by 5,120, 661.9 million parameters, gives a score for each of 129,280 tokens.](figures/16-1-the-whole-model.svg)

*Figure 16.1. DeepSeek-V4.1-Flash-1214, every part in place.*

### One token, read

Take a token in the middle of a long prompt. The tokeniser has turned the text into token numbers from 0 to 129,279 ([chapter 22](22-what-the-model-reads-and-writes.md)). The token's number picks a row of the embedding, a table of 129,280 rows of 5,120 numbers. That row becomes its vector ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1256)). The vector is copied 4 times, because the residual stream of [chapter 13](13-the-residual-stream.md) is 4 copies of 5,120 numbers ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1261)).

The token then passes through layers 0 to 19, the encoder of [chapter 9](09-reading-with-half-the-network.md). Every layer follows the same plan. It mixes the 4 copies into one input, normalises it, runs attention and mixes the result back into the copies. Then it does the same around the experts.

Attention reads a window of the last 128 tokens and, from layer 2 on, 512 entries chosen from a store ([chapter 8](08-fewer-entries.md)). In layers 2 to 19, each stored entry merges 2 tokens. Only layers 2, 8 and 14 make entries and choose among them. The layers above each one reuse its entries and its choices ([chapter 10](10-fewer-layers-that-store.md)).

The experts' half sends the token through 6 experts chosen from 384, and through 1 shared expert ([chapter 12](12-experts.md)). Before layers 1 and 14, Engram adds rows that it looks up for the runs of 2, 3 and 4 tokens ending at this one ([chapter 14](14-engram.md), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1265-L1266)).

Layer 20 begins the decoder. It takes layer 19's output and makes the decoder's stored entry for the token, with the key its indexer will score. That's where a prompt token stops, unless it's one of the last 128 ([chapter 9](09-reading-with-half-the-network.md)). Read this way, a token uses 7.9 billion parameters (calculated), the report's 8 billion.

### One token, written

A token of the answer goes all the way. After layers 0 to 19, it passes through layers 20 to 39. Each of them reads its own window of 128 and 512 entries from the store that layer 20 makes. Layer 20's indexer also picks the 2,048 most promising blocks of 8 entries. The indexers of layers 24, 28, 32 and 36 choose only within them ([chapter 10](10-fewer-layers-that-store.md)). At the inputs of layers 37, 38 and 39, the code keeps the average of the 4 copies for the drafter ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1268-L1269)).

After layer 39, the copies are mixed into one and normalised. The result is multiplied by the head, a matrix of 129,280 × 5,120 kept apart from the embedding's. That gives a score in FP32 for each token in the vocabulary, and the next token is drawn from these scores ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1271-L1273), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1007-L1008)). Written this way, a token uses 16.1 billion parameters (calculated), the report's 16 billion.

The drafter, DSpark, guesses the next few tokens so that the model can check several of them in one step ([chapter 28](28-dspark-drafting-ahead.md)). It has 3 layers built like the main ones, with windows but no stores. Each has 128 routed experts, 3 of them chosen for a token, and a shared one. It borrows the main embedding and head ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1212-L1216)). DeepSeek trained it separately, after the backbone's pre-training ([§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)).

A picture enters the prompt as image tokens, which take the places of embedding rows ([chapter 15](15-images.md)). From there it's read like text, with two exceptions. It gets nothing from Engram, and its tokens choose experts with biases of their own.

### The settings, from the top

[`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) has 11 entries at its top level. Eight are single settings. Four of them name the model, its default format and a library version. The other four give the token numbers for the start and end of a text, for padding and for pictures ([chapter 22](22-what-the-model-reads-and-writes.md)). The last three entries are blocks:

- `quantization_config` holds the formats of [chapter 11](11-fewer-bits.md).
- `vision_config` holds the encoder of [chapter 15](15-images.md).
- `text_config` holds the language model.

The 59 settings of `text_config` come in this order:

| Settings of `text_config`, in order | What they set | Chapter |
|---|---|---|
| `model_type` | The name of the text model's type | 16 |
| `vocab_size`, `hidden_size`, `moe_intermediate_size`, `num_hidden_layers` | The vocabulary, the width, an expert's width and the layers | 16 and [12](12-experts.md) |
| `num_attention_heads` to `o_groups`, 7 settings | The heads, the one key they share, and the squeezed queries and outputs | [7](07-smaller-entries.md) and [8](08-fewer-entries.md) |
| `hidden_act`, `swiglu_limit`, `rms_norm_eps` | The experts' function and clamps, and the norms | [12](12-experts.md) and [13](13-the-residual-stream.md) |
| `attention_bias` to `tie_word_embeddings`, 5 settings | Flags for libraries that load the model | 16 |
| `max_position_embeddings`, `rope_theta`, `rope_scaling` | The longest context, and positions | [8](08-fewer-entries.md) |
| `n_routed_experts` to `routed_scaling_factor`, 7 settings | The experts and how they're chosen | [12](12-experts.md) |
| `sliding_window` to `candidate_block_size`, 11 settings | Windows, stores and indexers | [8](08-fewer-entries.md) and [10](10-fewer-layers-that-store.md) |
| `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` | The copies of the residual stream | [13](13-the-residual-stream.md) |
| `engram_layer_ids` to `engram_compressed_vocab_size`, 8 settings | Engram | [14](14-engram.md) |
| `num_nextn_predict_layers`, and 6 settings that begin with `dspark_` | The drafter | [28](28-dspark-drafting-ahead.md) |

This chapter's own settings are listed on [the blueprint page](#settings). Three of them set the size: `vocab_size` is 129,280, `hidden_size` 5,120 and `num_hidden_layers` 40. `tie_word_embeddings` is false, so the head has its own matrix rather than reusing the embedding's. Each holds 661,913,600 parameters.

The reference code takes its settings from a file of its own, `inference/config.json`, rather than from `config.json`. It holds the same values under shorter names, such as `dim` for `hidden_size` and `n_mtp_layers` for `num_nextn_predict_layers` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/generate.py#L123-L124), [settings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json)).

### Counting the parameters

Each of the 48 files begins with a header that lists its tensors, with the name, format and shape of each ([index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model.safetensors.index.json)). Together they list 96,085 tensors. Leave out the scales, count each byte of FP4 as two numbers, and the tensors hold 763,205,315,794 parameters, exactly Hugging Face's count (calculated). The table groups them, largest first:

| Part | Parameters | Share |
|---|---|---|
| Routed experts, 384 in each of 40 layers | 543,581,798,400 | 71.22% |
| Engram's tables, before layers 1 and 14 | 196,613,849,600 | 25.76% |
| Drafter, 3 layers | 14,225,362,530 | 1.86% |
| Attention in 40 layers, with 4 compressors and 8 indexers | 5,126,564,864 | 0.67% |
| Shared experts, 1 in each layer | 1,415,577,600 | 0.19% |
| Embedding, and the head with its norm | 1,323,832,320 | 0.17% |
| Path for pictures | 485,268,480 | 0.06% |
| Engram's projections | 314,654,720 | 0.04% |
| Gates, mHC and norms | 118,407,280 | 0.02% |
| **In all** | **763,205,315,794** | **100%** |

*Calculated from the 48 shard headers. The blueprint page breaks each row down.*

Two parts hold 97% of the parameters: the routed experts and Engram's tables. The parts that every written token passes through hold about 1%: attention, the shared experts, the embedding, the head, the gates, mHC and Engram's projections. The September release has the same tensors and the same count ([its record](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash/revision/314113f8a7dadb388215396ba5fbee2c610a04d6)). So 1214 changed the weights, not their shapes.

Hugging Face's count by format hides two things. It lists 557,171,343,360 parameters as I8. But the files hold half as many bytes in that format, 278,585,671,680, because each byte packs two FP4 numbers ([chapter 11](11-fewer-bits.md)). And it leaves out the 23,563,015,184 scales, stored as E8M0, which aren't parameters.

### What the report's figures count

Take away the drafter, the path for pictures and Engram, which holds 196,928,504,320 parameters with its projections. Then 551,566,180,464 remain: the embedding, the 40 layers and the head (calculated). That's 552 billion to the nearest billion, the report's backbone.

The report doesn't define the word, though. With the path for pictures kept in, the count is 552,051,448,944, also 552 billion. So the figure can't tell whether that path counts. It does rule out the drafter, which would add 14 billion.

The report's 196 billion for Engram is a little low by either count. Its tables hold 196.6 billion parameters, and its projections 0.3 billion more.

### Counting the bytes

The 48 files hold 510,296,712,944 bytes ([file list](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)). Each starts with 8 bytes that give the length of its header. Then come the header and the tensors' data, end to end with no gaps. The headers and their lengths take 10,689,944 bytes, and the data 510,286,023,000 (calculated). The data is each format's parameters times its size, plus the scales:

| Format | Parameters | Bytes each | Bytes |
|---|---|---|---|
| BF16 | 1,976,441,856 | 2 | 3,952,883,712 |
| FP32 | 42,307,282 | 4 | 169,229,128 |
| FP8, E4M3 | 204,015,223,296 | 1 | 204,015,223,296 |
| FP4, E2M1, two to a byte | 557,171,343,360 | 0.5 | 278,585,671,680 |
| Scales, E8M0 | | 1 | 23,563,015,184 |
| **In all** | **763,205,315,794** | | **510,286,023,000** |

*Calculated from the shard headers. The parameters in each format are exactly Hugging Face's, with I8 read as FP4.*

The scales are of three kinds ([chapter 11](11-fewer-bits.md)). There's one for every 32 FP4 numbers, 17,411,604,480 in all, and one for every 32 numbers in Engram's tables, 6,144,182,800. The other FP8 matrices have one for each block of 32 × 32, 7,227,904 in all. On average a parameter takes 5.35 bits (calculated).

The formats shift the shares, as Figure 16.2 shows. The routed experts hold 71.2% of the parameters but 56.6% of the bytes. Engram's tables hold 25.8% of the parameters but 39.7% of the bytes.

![Figure 16.2. Two bars, each divided by part. The top bar is the 763.2 billion parameters: routed experts, stored in FP4, 71.2%, Engram's tables, stored in FP8, 25.8%, the drafter 1.9% and everything else 1.2%. The bottom bar is the 510.3 billion bytes of data: routed experts 56.6%, Engram's tables 39.7%, the drafter 1.6% and everything else 2.1%. Dashed lines join the boundaries between parts in the two bars. FP4 takes 17/32 of a byte for each parameter, its scales included, and FP8 takes 33/32, so the experts' share shrinks and the tables' share grows.](figures/16-2-parameters-and-bytes.svg)

*Figure 16.2. Where the parameters and the bytes are.*

### The parameters a token uses

A layer holds 13,754,511,990 parameters, most of them in its 384 routed experts. A token uses only 377,303,286 of them (calculated). They're attention's 126,617,408, seven experts at 35,389,440 each, the gate's 1,966,464, mHC's 983,094 and the two norms' 10,240. Layers that make entries or choose them add 5 to 11 million each. Adding the rest gives both of the report's figures:

| | A token read | A token written |
|---|---|---|
| Embedding, one row | 5,120 | 5,120 |
| Engram, its projections and 24 rows in each of 2 layers | 314,667,008 | 314,667,008 |
| Layers 0 to 19, with 10,715,776 more in each of layers 2, 8 and 14 | 7,578,213,048 | 7,578,213,048 |
| Layer 20 | 2,692,736, for its stored entry | 385,397,622 |
| Layers 21 to 39, with 5,406,720 more in each of layers 24, 28, 32 and 36 | | 7,190,389,314 |
| Final norm and head | | 661,918,720 |
| **In all** | **7,895,577,912** | **16,130,590,832** |

*Calculated from the shard headers, for a token of text. The gate's count includes its 384 biases for text.*

The report doesn't list the parts it counted. These counts include the head, which writing needs and reading doesn't. Without its 661.9 million, writing would use 15.5 billion.

### The work of writing a token

Each multiplication a token needs comes with an addition. The pair is a **multiply-add**, two floating-point operations or FLOPs. Almost every parameter a written token uses sits in a matrix and takes part in one multiply-add. So its matrices cost 16.1 billion (calculated).

Attention adds two kinds of work that depend on the context. The first is reading. An entry costs 2 × 64 × 512 = 65,536 multiply-adds, because each of the 64 heads compares its query with the entry and then collects it ([chapter 8](08-fewer-entries.md)). Once the context reaches 1,024 tokens, the 40 layers read 24,576 entries, 1.6 billion multiply-adds, however long it grows.

The second is choosing, and that does grow. Each of the 8 indexers scores entries with 32 heads of 128 numbers, 4,096 multiply-adds an entry. At 4,096 tokens, the indexers score 26,624 entries. At 1,048,576, they score 2,686,976. Layers 2, 8, 14 and 20 score every entry they store. The other four indexers score only those in layer 20's 2,048 blocks ([chapter 10](10-fewer-layers-that-store.md)).

That's 0.1 billion multiply-adds at 4,096 tokens and 11.0 billion at a million (calculated). Norms, the mixing of the 4 copies and the weighing of the indexer heads' scores are left out, as they add under 1%.

So the work grows from 17.8 billion multiply-adds at 4,096 tokens to 28.7 billion at a million, by 61% (calculated). The report counts in a different way. It weights each operation by its format, BF16 by 1, FP8 by 0.5 and FP4 by 0.25. It finds that a context 256 times as long "increases its Decode FLOPs by only 1/4" ([§1](https://arxiv.org/html/2609.19969v1#S1)). Weighted the same way, this count grows by 25%, from 10.77 billion to 13.50 billion (calculated). Figure 16.3 shows how. The weights follow the code:

- **Matrices in FP8** count 0.5. They multiply inputs rounded to FP8 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L181-L207)).
- **The experts** count 0.5 as well. Their weights are FP4, but the kernel turns them into FP8 and multiplies in FP8 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L486-L497)).
- **`wo_a`** counts 1. It's stored in FP8 but turned back into BF16 before use ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L784-L789)). So do the indexers' head weights and layer 20's compressor, which are stored in BF16.
- **Matrices in FP32** count 1 too, since the report gives FP32 no weight. The code runs the head ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1014)), the gates ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L813)), mHC ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L954-L956)) and the compressors of layers 2, 8 and 14 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L444-L448)) in FP32.
- **Reading entries** counts 1. Attention takes the stored entries in BF16 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L328-L331)).
- **Scoring** counts 0.25. Index queries and keys are rounded to FP4 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L551-L557)) and multiplied in FP4 ([chapter 11](11-fewer-bits.md)).

![Figure 16.3. Stacked bars of the weighted multiply-adds to write one token, for contexts of 1K to 1M tokens, each step twice the one before. In every bar, the matrices, weighted by format, take 9.1 billion and reading 24,576 entries takes 1.6 billion. Scoring entries in FP4 grows with the context, from under 0.01 billion at 1K to 2.75 billion at 1M. The total is 10.77 billion at 4K and 13.50 billion at 1M, 25% more.](figures/16-3-work-per-token.svg)

*Figure 16.3. The work of writing one token, as the context grows.*

Three things keep the growth near a quarter:

- **Reading stops growing** at 1,024 tokens.
- **The pool of blocks caps what four of the indexers score.** Without it, they would score every entry, and the total would grow by 65%.
- **Scoring runs in FP4.** Counted at BF16's weight, the growth would be 100%.

Other readings of the code move the result less. Counting the experts at 0.25, as FP4, gives 31%. Counting `wo_a` at 0.5, as stored, gives 27%, and so does reading at 0.5, as if in FP8. Counting FP32 at 2 gives 24%. The three lower weights together give 38%. The report doesn't say which operations it counted, so the 25% here is a reconstruction, not DeepSeek's own working.

## The blueprint page

This page has DeepSeek-V4.1-Flash-1214 as a whole: the settings this chapter explains, the order of steps for a token, the counts as formulas, what the model holds, and what changed since V4-Flash. The code is `Transformer` in `inference/model.py` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `architectures` | DeepseekV41ForCausalLM | The model's class, for libraries that load models by name | In the code |
| `model_type` | deepseek_v41 | Its type, for the same libraries. The text model's is deepseek_v41_text | In the code |
| `dtype` | bfloat16 | The format of weights not rounded to FP8 or FP4, apart from a few in FP32 | In the code |
| `transformers_version` | 5.6.0 | A version of Hugging Face's Transformers library | In the code |
| `vocab_size` | 129280 | Tokens in the vocabulary: rows of the embedding and of the head | In the code |
| `hidden_size` | 5120 | Numbers in a token's vector, and in each copy of the stream | Reported, and in the code |
| `num_hidden_layers` | 40 | Layers, counted from 0 to 39 | Reported, and in the code |
| `attention_bias` | false | Attention's projections have no biases | In the code |
| `attention_dropout` | 0.0 | No dropout in attention | In the code |
| `initializer_range` | 0.02 | The spread of random starting weights, for libraries that create them | In the code |
| `use_cache` | true | Keep entries between steps, for libraries that run the model | In the code |
| `tie_word_embeddings` | false | The head has its own matrix, apart from the embedding's | In the code |

The first four sit at the top level of `config.json`, the rest in `text_config`. The report gives the layers and the width ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). Of the five flags, only `attention_bias` and `tie_word_embeddings` describe the released weights, which have no biases in attention and a separate head. The other three matter only to libraries that train the model or run it.

### Order of steps

Status: in the code, from `Transformer.forward`, `Block.forward` and `ParallelHead` in `inference/model.py`, except step 5, which follows the report as [chapter 9](09-reading-with-half-the-network.md) explains.

1. **Tokenise** the text into numbers from 0 to 129,279.
2. **Embed.** Take each token's row of the embedding, 5,120 numbers. A picture's span takes image vectors instead ([chapter 15](15-images.md)).
3. **Copy** each vector 4 times, for mHC.
4. **Run layers 0 to 39.** Before layers 1 and 14, add Engram's lookup. In each layer, mix the copies into one input, apply RMSNorm and attention, and mix the result back. Then do the same around the experts.
5. **Read a prompt** through layers 0 to 19 and the entries of layer 20, except for its last 128 tokens, which pass through all 40 layers.
6. **Keep** the inputs of layers 37, 38 and 39, averaged over the 4 copies, for the drafter.
7. **Score.** After layer 39, mix the copies into one, apply RMSNorm, and multiply by the head: 129,280 scores in FP32.
8. **Choose** the next token from the scores, and feed it back in at step 1.

### Formulas

This chapter's counts as formulas:

```text
X       = 3 × 5,120 × 2,304 = 35,389,440                one expert: w1, w2, w3
A       = 126,617,408                                   attention, in each layer
layer   = A + 385·X + 1,966,848 + 983,094 + 10,240      = 13,754,511,990
P       = 661,913,600 + 40·layer + 61,868,544           embedding, layers, compressors
          + 661,918,720                                 and indexers, head: 551,566,180,464
          + 196,928,504,320 + 14,225,362,530            Engram, drafter
          + 485,268,480                                 pictures: 763,205,315,794 in all

bytes   = 2·BF16 + 4·FP32 + FP8 + FP4/2 + scales        = 510,286,023,000
scales  = FP4/32 + T/32 + (FP8 − T)/1,024               T = Engram's tables

used    = A + 7·X + 1,966,464 + 983,094 + 10,240        = 377,303,286 in a layer
read    = 20·used + 3 × 10,715,776 + 314,667,008        = 7,895,577,912
          + 2,692,736 + 5,120
write   = 40·used + 61,868,544 + 314,667,008            = 16,130,590,832
          + 661,918,720 + 5,120

work(n) = M + 65,536·R + 0.25 × 4,096·S(n)              weighted multiply-adds
M       = 0.5 × 13,988,003,840 + 2,141,716,480          matrices in FP8, then BF16 and FP32
R       = 2 × 128 + 38 × (128 + 512) = 24,576           entries read, once n ≥ 1,024
S(n)    = 3·n/2 + n + 4·min(n, 16,384)                  entries scored
```

### What the model holds

| Part | Shape | Parameters | Stored as | Bytes |
|---|---|---|---|---|
| Embedding | 129,280 × 5,120 | 661,913,600 | BF16 | 1,323,827,200 |
| Attention, 40 layers | 126,617,408 each ([chapter 7](07-smaller-entries.md)) | 5,064,696,320 | FP8, norms in BF16, sinks in FP32 | 5,069,721,600 |
| Compressors, 4, and indexers, 8 | 7 of 512 × 5,120, 8 of 4,096 × 1,280, 8 of 32 × 5,120, 4 of 128 × 512, and norms | 61,868,544 | BF16, index queries in FP8 | 81,835,008 |
| Routed experts, 40 × 384 | 35,389,440 each | 543,581,798,400 | FP4 | 288,777,830,400 |
| Shared experts, 40 | 35,389,440 each | 1,415,577,600 | FP8 | 1,416,960,000 |
| Gates, 40 | 384 × 5,120, and 2 sets of 384 biases | 78,673,920 | BF16, biases in FP32 | 157,409,280 |
| Norms, 2 in each layer | 5,120 | 409,600 | BF16 | 819,200 |
| mHC, 2 in each layer | 24 × 20,480, 24 and 3 | 39,323,760 | FP32 | 157,295,040 |
| Engram's tables, 2 | 384,006,168 and 384,016,682 rows of 256 | 196,613,849,600 | FP8 | 202,758,032,400 |
| Engram's projections, 2 | 25,600 × 6,144, and 2 of 4 × 5,120 | 314,654,720 | FP8, BF16 | 315,043,840 |
| Final norm and head | 5,120, and 129,280 × 5,120 | 661,918,720 | BF16 | 1,323,837,440 |
| Drafter, 3 layers | Each like a main layer with 128 experts, plus 5,120 × 15,360 to join the 3 inputs, a head of 2 × 129,280 × 256 of its own, and a few small parts | 14,225,362,530 | FP4 experts, the rest FP8, BF16 and FP32 | 7,932,874,632 |
| Path for pictures | [Chapter 15](15-images.md) | 485,268,480 | BF16 | 970,536,960 |
| **In all** | | **763,205,315,794** | | **510,286,023,000** |

*Calculated from the shard headers, where the parts are `embed`, `layers.0` to `layers.39`, `norm` and `head`, then `mtp.0` to `mtp.2`, `vision`, `aligner` and the 3 markers. The bytes include each part's scales.*

### Changed since V4-Flash

| | V4-Flash | V4.1-Flash-1214 |
|---|---|---|
| Layers | 43 of 4,096 numbers | 40 of 5,120 numbers |
| Routed experts | 256 in a layer, 2,048 wide, 6 chosen | 384 in a layer, 2,304 wide, 6 chosen |
| Experts of layers 0 to 2 | Chosen by token number | Chosen by the gate, as in every layer |
| Stores | 4 or 128 tokens to an entry, in alternate layers | 2 tokens in layers 2 to 19, 1 in layers 20 to 39 |
| Index heads | 64 | 32 |
| Engram | None | 2 tables, 196.6 billion parameters |
| Pictures | In a separate model, Vision-Exp | Built in, 485 million parameters |
| Drafter | 1 layer | 3 layers |
| FP8 blocks | 128 × 128 | 32 × 32 |
| Size, reported | 284 billion, 13 billion active | 552 billion and 196 billion in Engram, 8 or 16 billion active |
| Parameters in the files | 290,944,616,402 | 763,205,315,794 |
| Bytes in the weight files | 159,622,520,421 | 510,296,712,944 |

*Status: in the code, from V4-Flash's [settings](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) and [Hugging Face's record](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Flash/revision/60d8d70770c6776ff598c94bb586a859a38244f1) of it, and from 1214's files as counted above. The sizes are reported in the [V4 report, §1](https://arxiv.org/html/2606.19348v1#S1), and in the V4.1 report, §2.1.*

## The reader's check

Do the 763,205,315,794 parameters and 510,286,023,000 bytes of data follow from the settings? Start with the two parts that hold 97% of the parameters. You need:

- An expert holds three matrices of 5,120 × 2,304 numbers. Each of the 40 layers has 384 routed experts, and each of the drafter's 3 layers has 128.
- Engram's two tables have 384,006,168 and 384,016,682 rows of 256 numbers ([chapter 14](14-engram.md)).
- The routed experts are stored in FP4, half a byte a number, and the tables in FP8, a byte a number. Both have a 1-byte scale for every 32 numbers.
- Everything else, from the table on the blueprint page: 9,420,122,834 parameters in 11,530,714,440 bytes.

Try it before reading on.

| | Parameters | Bytes |
|---|---|---|
| Routed experts, 15,744 × 35,389,440 | 557,171,343,360 | × 17/32 = 295,997,276,160 |
| Engram's tables, 768,022,850 × 256 | 196,613,849,600 | × 33/32 = 202,758,032,400 |
| Everything else | 9,420,122,834 | 11,530,714,440 |
| **In all** | **763,205,315,794** | **510,286,023,000** |

The routed experts, the main model's and the drafter's together, are exactly the 557,171,343,360 parameters that Hugging Face lists as I8 (calculated). So that figure counts FP4 numbers, two to a byte. The files add 10,689,944 bytes of headers, for 510,296,712,944 in all.

**A second check.** Count the parameters a written token uses, and how the work of writing it grows from 4,096 tokens of context to 1,048,576. A layer gives it 126,617,408 + 7 × 35,389,440 + 1,966,464 + 983,094 + 10,240 = 377,303,286 parameters. Add up forty layers, the 61,868,544 of the compressors and indexers, Engram's 314,667,008, the head's 661,918,720 and one row of the embedding. That makes 16,130,590,832 (calculated), the report's 16 billion.

Now the work, in weighted multiply-adds. The matrices cost 9,135,718,400, and reading 24,576 entries costs 1,610,612,736 at any context of 1,024 tokens or more. Scoring costs 0.25 × 4,096 × 26,624 = 27,262,976 at 4,096 tokens and 0.25 × 4,096 × 2,686,976 = 2,751,463,424 at 1,048,576. So the total grows from 10,773,594,112 to 13,497,794,560, by 25% (calculated).

That's the report's quarter, and it rests on the pool and on scoring in FP4. With scoring counted in BF16, the total would double instead.

## What isn't public

- **What the backbone includes.** The report doesn't define it. The model without Engram, the drafter and the path for pictures comes to 551.6 billion parameters, and to 552.1 billion with the path, so 552 billion fits either way.
- **How the report counted the work:** which operations its Figure 2 includes, and the format it gives each. The 25% here rests on this chapter's reading of the code, and other readings give between 24% and 38%.
- **What the 8 and 16 billion include.** The report doesn't list the parts it counted. The counts here reach 16 billion for writing only with the head, which reading doesn't use.
- **How the weights were first set.** `initializer_range` is 0.02, but the V4.1 report doesn't say how the starting weights were drawn, and the reference code never reads the setting.
- **What training held in memory.** The files hold the weights as served. Apart from Engram's tables, kept in FP8, the V4.1 report doesn't give the formats that training kept the weights and the optimiser's state in. So the memory training needed can't be counted from the files ([chapter 11](11-fewer-bits.md)).

## Next

Part III ends here, with every parameter of DeepSeek-V4.1-Flash-1214 in its place. That's 763.2 billion of them in 510.3 billion bytes, with 8 billion used for each token read and 16 billion for each token written. Part IV turns from what the model is to how it was made. [Chapter 17](17-data.md) starts with the data it was trained on.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.1, §4.2.1 | The 552 and 196 billion, the 8 and 16 billion, the drafter trained apart, the layers and width, the quarter more work at a million tokens and the weights by format | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1 | V4-Flash's 284 and 13 billion | `deepseek2026v4` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json`, `inference/config.json`, `inference/model.py`, `inference/kernel.py` and `inference/generate.py`, the shard headers and index, Hugging Face's counts and the file sizes | `deepseek2026v41flash1214` |
| [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | The same tensors and count in September's release | `deepseek2026v41flashrepo` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4-Flash's settings, parameters and file sizes | `deepseek2026v4flash` |
