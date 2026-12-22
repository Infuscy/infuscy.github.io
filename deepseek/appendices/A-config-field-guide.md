# Appendix A. config.json, field by field

*Appendix. First draft, 22 December 2026. [The outline](../outline.md) lists all chapters and appendices.*

Open models usually come with a settings file, `config.json`. A library that loads the model reads the size and the shape of each part from it. For someone who wants to understand the design, it's the shortest complete description. This appendix lists all 87 values in the file of DeepSeek-V4.1-Flash-1214 ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). It says what each one sets, and links to the section that explains it.

1214 has a second settings file, for the example code that DeepSeek publishes with the weights ([`inference/config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json)). It describes the same model under names of its own. The column *Name in the code* gives them, so that the code can be read next to this book. All 64 names of the second file are there, and their values agree. An empty cell means that the second file has no such field.

Both files are the same in all three versions of V4.1 ([chapter 30](../chapters/30-what-changed-in-1214.md#compare-the-files-first)). The V4.1 report also states the main values, in words ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).

## The fields

The values are copied from the file, so their status is **in the code** throughout.

### The top level

The first four tell libraries how to load the model. The others are numbers in the vocabulary.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `architectures` | `["DeepseekV41ForCausalLM"]` |  | The model's class, for libraries that load models by name | [16](../chapters/16-the-whole-model.md#settings) |
| `model_type` | `deepseek_v41` |  | Its type, for the same libraries | [16](../chapters/16-the-whole-model.md#settings) |
| `transformers_version` | `5.6.0` |  | A version of Hugging Face's Transformers library | [16](../chapters/16-the-whole-model.md#settings) |
| `dtype` | `bfloat16` |  | The format of weights that aren't in FP8 or FP4, apart from a few in FP32 | [11](../chapters/11-fewer-bits.md#which-parts-use-which-format) |
| `bos_token_id` | `0` |  | `<｜begin▁of▁sentence｜>`, the first token of every prompt | [22](../chapters/22-what-the-model-reads-and-writes.md#special-tokens) |
| `eos_token_id` | `1` |  | `<｜end▁of▁sentence｜>`, the token that ends an answer | [22](../chapters/22-what-the-model-reads-and-writes.md#special-tokens) |
| `pad_token_id` | `2` |  | `<｜▁pad▁｜>`, a token for filling empty places | [17](../chapters/17-data.md#settings) |
| `image_token_id` | `129264` | `image_token_id` | `<｜deepseek_image｜>`, the token that holds every place of a picture | [15](../chapters/15-images.md#into-the-sequence) |

### Number formats

These five are in `quantization_config`. They say how the weights and the numbers between them are rounded.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `quant_method` | `fp8` | `dtype` | Weights are in FP8 unless another format is named | [11](../chapters/11-fewer-bits.md#which-parts-use-which-format) |
| `expert_dtype` | `fp4` | `expert_dtype` | The weights of the routed experts are in FP4 | [11](../chapters/11-fewer-bits.md#which-parts-use-which-format) |
| `weight_block_size` | `[32, 32]` |  | One scale for each block of 32 × 32 weights in FP8 | [11](../chapters/11-fewer-bits.md#one-multiplier-for-many-numbers) |
| `scale_fmt` | `ue8m0` |  | The scales of weights and activations are powers of two, in E8M0 | [11](../chapters/11-fewer-bits.md#one-multiplier-for-many-numbers) |
| `activation_scheme` | `dynamic` |  | The scales of activations are worked out while the model runs | [11](../chapters/11-fewer-bits.md#one-multiplier-for-many-numbers) |

### The main network

From here to the drafter, all fields are in `text_config`.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `model_type` | `deepseek_v41_text` |  | The type of the text part, for libraries | [16](../chapters/16-the-whole-model.md#settings) |
| `vocab_size` | `129280` | `vocab_size` | Tokens in the vocabulary, so rows in the word table and in the output head | [17](../chapters/17-data.md#the-tokeniser) |
| `hidden_size` | `5120` | `dim` | Numbers in a token's vector, and in each of its four copies | [13](../chapters/13-the-residual-stream.md#four-copies-hyper-connections) |
| `num_hidden_layers` | `40` | `n_layers` | Layers: 20 for reading, and 20 more for writing | [9](../chapters/09-reading-with-half-the-network.md#what-v41-changed) |
| `max_position_embeddings` | `1048576` |  | Tokens that fit in one session | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `rms_norm_eps` | `1e-20` | `norm_eps` | A small number that keeps the text model's RMSNorms from dividing by zero | [13](../chapters/13-the-residual-stream.md#how-v4-and-v41-work-out-the-weights) |
| `tie_word_embeddings` | `false` |  | The output head has a table of its own, apart from the word table | [16](../chapters/16-the-whole-model.md#settings) |
| `attention_bias` | `false` |  | The matrices of attention have no biases | [16](../chapters/16-the-whole-model.md#settings) |
| `attention_dropout` | `0.0` |  | Attention leaves nothing out at random | [16](../chapters/16-the-whole-model.md#settings) |
| `initializer_range` | `0.02` |  | The spread of random starting weights, for libraries that create them | [16](../chapters/16-the-whole-model.md#what-isnt-public) |
| `use_cache` | `true` |  | Libraries keep the entries from one step to the next | [16](../chapters/16-the-whole-model.md#settings) |

### Attention

Every layer has these shapes. Only the positions differ between the layers.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `num_attention_heads` | `64` | `n_heads` | Heads, each with a query of its own | [7](../chapters/07-smaller-entries.md#one-entry-for-both-jobs) |
| `num_key_value_heads` | `1` |  | One stored entry for all heads | [7](../chapters/07-smaller-entries.md#one-entry-for-both-jobs) |
| `head_dim` | `512` | `head_dim` | Numbers in the entry, and in each head's query | [7](../chapters/07-smaller-entries.md#one-entry-for-both-jobs) |
| `q_lora_rank` | `1280` | `q_lora_rank` | The narrow middle through which the queries are made | [7](../chapters/07-smaller-entries.md#weights) |
| `o_groups` | `8` | `o_groups` | Groups of heads whose results are shortened together | [7](../chapters/07-smaller-entries.md#weights) |
| `o_lora_rank` | `1024` | `o_lora_rank` | Numbers left of each group after that | [7](../chapters/07-smaller-entries.md#weights) |
| `qk_rope_head_dim` | `64` | `rope_head_dim` | How many of the 512 numbers carry position | [7](../chapters/07-smaller-entries.md#where-position-goes) |
| `rope_theta` | `10000` | `rope_theta` | Base for positions in layers that have only a window: 0, 1 and the drafter's three | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `compress_rope_theta` | `160000` | `compress_rope_theta` | Base for positions in the other 38 layers | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `rope_scaling.rope_type` | `yarn` |  | The method that stretches positions, YaRN | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `rope_scaling.factor` | `16` | `rope_factor` | How far it stretches them | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `rope_scaling.original_max_position_embeddings` | `65536` | `original_seq_len` | The length that they're stretched from | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `rope_scaling.beta_fast` | `32` | `beta_fast` | Pairs that turn more often than this within that length keep their speed | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |
| `rope_scaling.beta_slow` | `1` | `beta_slow` | Pairs that turn less often than this are slowed by the full factor | [8](../chapters/08-fewer-entries.md#positions-up-to-a-million-tokens) |

### What each layer stores and reads

Layers are counted from 0.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `sliding_window` | `128` | `window_size` | The latest tokens that every layer keeps in full | [8](../chapters/08-fewer-entries.md#keeping-the-last-few-tokens) |
| `compress_ratios` | 43 values: 2 × `0`, 18 × `2`, 20 × `1`, 3 × `0` | `compress_ratios` | For each layer, how many tokens share one long-range entry. 0 means that the layer has none | [9](../chapters/09-reading-with-half-the-network.md#layer-by-layer) |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | `kv_source_layers` | The Full layers. Each makes a store that later layers read as well | [10](../chapters/10-fewer-layers-that-store.md#the-layer-map) |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | `index_source_layers` | The Full and the Reindex layers, which choose entries themselves | [10](../chapters/10-fewer-layers-that-store.md#the-layer-map) |
| `index_n_heads` | `32` | `index_n_heads` | Heads of the indexer, which scores the entries | [8](../chapters/08-fewer-entries.md#choosing-what-to-read) |
| `index_head_dim` | `128` | `index_head_dim` | Numbers in each of its queries, and in each index key | [8](../chapters/08-fewer-entries.md#choosing-what-to-read) |
| `index_topk` | `512` | `index_topk` | Entries that a token reads from the store | [8](../chapters/08-fewer-entries.md#choosing-what-to-read) |
| `candidate_source_layer_id` | `20` | `candidate_source_layer` | The layer that picks the pool from which later layers choose | [10](../chapters/10-fewer-layers-that-store.md#a-smaller-pool-for-later-searches) |
| `candidate_topk_blocks` | `2048` | `candidate_topk_blocks` | Blocks in that pool | [10](../chapters/10-fewer-layers-that-store.md#a-smaller-pool-for-later-searches) |
| `candidate_block_size` | `8` | `candidate_block_size` | Neighbouring entries in a block | [10](../chapters/10-fewer-layers-that-store.md#a-smaller-pool-for-later-searches) |

### Experts

The same in all 40 layers. The drafter has numbers of its own.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `n_routed_experts` | `384` | `n_routed_experts` | Experts from which the gate chooses, in each layer | [12](../chapters/12-experts.md#the-gate) |
| `num_experts_per_tok` | `6` | `n_activated_experts` | Experts that it chooses for each token | [12](../chapters/12-experts.md#the-gate) |
| `n_shared_experts` | `1` | `n_shared_experts` | Experts that every token passes through | [12](../chapters/12-experts.md#many-small-experts-and-one-for-everyone) |
| `moe_intermediate_size` | `2304` | `moe_inter_dim` | The width inside an expert | [12](../chapters/12-experts.md#what-one-layer-holds) |
| `hidden_act` | `silu` |  | The bend inside an expert | [4](../chapters/04-the-transformer.md#working-on-each-token-alone) |
| `swiglu_limit` | `10.0` | `swiglu_limit` | Where the values inside an expert are clipped | [12](../chapters/12-experts.md#clipped-at-10) |
| `scoring_func` | `sqrtsoftplus` | `score_func` | How the gate makes a score: the square root of softplus | [12](../chapters/12-experts.md#the-gate) |
| `topk_method` | `noaux_tc` |  | Experts are chosen with a bias for each, and no extra loss is needed | [12](../chapters/12-experts.md#spreading-the-load) |
| `norm_topk_prob` | `true` |  | The weights of the chosen experts are divided by their sum | [12](../chapters/12-experts.md#the-gate) |
| `routed_scaling_factor` | `1.5` | `route_scale` | The number that those weights are then multiplied by | [12](../chapters/12-experts.md#the-gate) |

### The four copies

These belong to Single-Pass mHC, which mixes the copies of the residual stream.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `hc_mult` | `4` | `hc_mult` | Copies of the residual stream | [13](../chapters/13-the-residual-stream.md#four-copies-hyper-connections) |
| `hc_sinkhorn_iters` | `20` | `hc_sinkhorn_iters` | Rounds that make the rows and columns of a mixing table add up to 1 | [13](../chapters/13-the-residual-stream.md#rows-and-columns-that-add-up-to-one) |
| `hc_eps` | `1e-06` | `hc_eps` | A small number added to the input weights and in each round | [13](../chapters/13-the-residual-stream.md#how-v4-and-v41-work-out-the-weights) |

### Engram

The two tables of short runs of tokens.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `engram_layer_ids` | `[1, 14]` | `engram_layer_ids` | The layers before which Engram adds what it finds | [14](../chapters/14-engram.md#where-engram-sits) |
| `engram_num_embeddings` | `[384006168, 384016682]` | `engram_num_embeddings` | Rows in the table of each of these layers | [14](../chapters/14-engram.md#what-the-tables-hold) |
| `engram_max_ngram_size` | `4` | `engram_max_ngram_size` | The longest run of tokens that it looks up | [14](../chapters/14-engram.md#from-tokens-to-runs) |
| `engram_n_heads` | `8` | `engram_n_heads` | Rows that it reads for each run, one for each hash head | [14](../chapters/14-engram.md#several-hash-heads) |
| `engram_head_dim` | `256` | `engram_head_dim` | Numbers in a row | [14](../chapters/14-engram.md#from-rows-to-the-copies) |
| `engram_vocab_size` | `16000000` | `engram_vocab_size` | The number from which the search for each head's prime starts | [14](../chapters/14-engram.md#several-hash-heads) |
| `engram_compressed_vocab_size` | `99092` | `engram_compressed_vocab_size` | Groups that are left once tokens with the same plain text are merged | [14](../chapters/14-engram.md#from-tokens-to-runs) |
| `engram_pad_token_id` | `2` | `engram_pad_id` | The token that fills places before the start of the text or beyond a picture | [14](../chapters/14-engram.md#from-tokens-to-runs) |

### The drafter

DSpark, the small network that guesses ahead.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `num_nextn_predict_layers` | `3` | `n_mtp_layers` | Layers of the drafter | [28](../chapters/28-dspark-drafting-ahead.md#the-drafter) |
| `dspark_block_size` | `5` | `dspark_block_size` | Tokens that it guesses in a round | [28](../chapters/28-dspark-drafting-ahead.md#from-one-guess-to-five) |
| `dspark_target_layer_ids` | `[37, 38, 39]` | `dspark_target_layer_ids` | Layers of the main network whose inputs it gets | [28](../chapters/28-dspark-drafting-ahead.md#the-drafter) |
| `dspark_noise_token_id` | `128799` | `dspark_noise_token_id` | The placeholder for a token that isn't known yet | [28](../chapters/28-dspark-drafting-ahead.md#the-drafter) |
| `dspark_markov_rank` | `256` | `dspark_markov_rank` | The width of the Markov head's two tables | [28](../chapters/28-dspark-drafting-ahead.md#guesses-that-fit-together) |
| `dspark_n_routed_experts` | `128` | `dspark_n_routed_experts` | Experts in each of its layers | [28](../chapters/28-dspark-drafting-ahead.md#the-drafter) |
| `dspark_num_experts_per_tok` | `3` | `dspark_n_activated_experts` | Experts that it chooses for each token | [28](../chapters/28-dspark-drafting-ahead.md#the-drafter) |

### The path for pictures

These fields are in `vision_config`.

| Field | Value | Name in the code | What it sets | Chapter |
|---|---|---|---|---|
| `model_type` | `deepseek_v41_vision` |  | The type of the encoder, for libraries | [16](../chapters/16-the-whole-model.md#settings) |
| `num_hidden_layers` | `32` | `vision_n_layers` | Blocks in the encoder | [15](../chapters/15-images.md#inside-the-encoder) |
| `hidden_size` | `1024` | `vision_dim` | Numbers in the vector of a patch | [15](../chapters/15-images.md#inside-the-encoder) |
| `num_attention_heads` | `16` | `vision_n_heads` | Heads in each block | [15](../chapters/15-images.md#inside-the-encoder) |
| `intermediate_size` | `2816` | `vision_inter_dim` | The width inside its feed-forward networks | [15](../chapters/15-images.md#inside-the-encoder) |
| `rope_theta` | `10000` | `vision_rope_theta` | Base for its positions, which have a row and a column | [15](../chapters/15-images.md#inside-the-encoder) |
| `patch_size` | `14` | `vision_patch_size` | Side of a patch, in pixels | [15](../chapters/15-images.md#from-pixels-to-patches) |
| `downsample_ratio` | `3` | `vision_downsample_ratio` | Side of the block of patches that becomes one image token | [15](../chapters/15-images.md#from-patches-to-tokens) |
| `max_image_tokens` | `1024` | `vision_max_n_token` | The most places that a picture may take, markers included | [15](../chapters/15-images.md#into-the-sequence) |
| `min_pixels` | `295936` | `vision_min_pixels` | The smallest area, 544 × 544. Smaller pictures are scaled up | [15](../chapters/15-images.md#from-pixels-to-patches) |
| `max_wh_ratio` | `null` | `vision_max_wh_ratio` | The widest shape allowed. `null` means no limit | [15](../chapters/15-images.md#from-pixels-to-patches) |

## Easy to misread

- **Two fields are called `dtype`.** In `config.json` it's `bfloat16`, and in `inference/config.json` it's `fp8`. Each is a default for one kind of weight, and neither describes the whole model. The weights come in four formats, and [chapter 11](../chapters/11-fewer-bits.md#which-parts-use-which-format) lists them part by part.
- **`compress_ratios` has 43 values for 40 layers.** The last three belong to the drafter, whose layers have only a window.
- **`num_nextn_predict_layers` keeps an old name.** It comes from V3, which predicted one more token with an extra layer. In V4.1, the three layers it counts are the drafter.
- **`num_key_value_heads` is 1, but there's no key and no value.** Each token has one entry that does both jobs ([chapter 7](../chapters/07-smaller-entries.md#one-entry-for-both-jobs)).
- **`engram_vocab_size` isn't the size of a vocabulary.** It's where a search for prime numbers starts ([chapter 14](../chapters/14-engram.md#several-hash-heads)). The real sizes of the tables are in `engram_num_embeddings`.
- **`max_image_tokens` counts more than image tokens.** Each row of a picture ends in a marker, and the whole has two more. A square of 32 × 32 image tokens would take 32 × 33 + 2 = 1,058 places, which is too many. One of 31 × 31 takes 994.
- **`pad_token_id` is 2, but the tokeniser's settings say otherwise.** They name token 1, `<｜end▁of▁sentence｜>`, for padding ([chapter 17](../chapters/17-data.md#settings)). Engram uses token 2, as in this file.
- **Some fields say nothing about how DeepSeek trained the model.** `initializer_range`, `attention_dropout` and `use_cache` are standard fields that libraries expect, and the example code does without them.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Both settings files, the example code and the tokeniser's settings | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §4.2.1 | The main values, stated in words | `deepseek2026v41` |
