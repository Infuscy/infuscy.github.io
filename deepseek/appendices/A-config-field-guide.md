# Appendix A. config.json, field by field

*A reference to the released DeepSeek-V4.1-Flash-1214 configuration. First draft, 20 December 2026.*

This appendix lists every value in the model's `config.json`, grouped by what it controls. The file is small enough to read in full, but its field names are not all self-explanatory, and a few mean less than they appear to: they are instructions to a loading library rather than settings that the reference implementation reads. The tables state each value exactly as found, give its meaning, and point to the chapter that uses it.

The snapshot is the [1214 repository at commit `1589ebaa`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json). The same file is byte-identical in the September and October repositories ([chapter 30](../chapters/30-what-changed-in-1214.md)). It has **11 top-level fields**, including the quantisation block, the 59-key `text_config` object (five of them inside `rope_scaling`) and the 11-field `vision_config` object. Counting every leaf gives **87 field-value pairs** in the tables below. Every leaf appears once.

The status is **in the code** throughout. A rounded value printed in a report is not substituted for the exact value in this file.

### Top level

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `architectures` | `["DeepseekV41ForCausalLM"]` | Library class named by the checkpoint | 16 |
| `model_type` | `deepseek_v41` | Identifier selecting this model family in libraries | 16 |
| `dtype` | `bfloat16` | Declared default floating-point type; the weights themselves use several formats | 11, 16 |
| `transformers_version` | `5.6.0` | Version of the Transformers library for which the config was written | 16 |
| `bos_token_id` | `0` | Beginning-of-sequence token ID | 17, 22 |
| `eos_token_id` | `1` | End-of-sequence token ID | 17, 22 |
| `pad_token_id` | `2` | Padding token ID used by libraries; the prompt encoder adds no padding | 22 |
| `image_token_id` | `129264` | Token ID standing for one merged image position in the prompt | 15, 22 |

### Quantisation

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `quantization_config.quant_method` | `fp8` | Main checkpoint quantisation scheme (FP8, with the FP4 expert exception below) | 11 |
| `quantization_config.activation_scheme` | `dynamic` | Activations are quantised dynamically at run time | 11 |
| `quantization_config.weight_block_size` | `[32, 32]` | One shared E8M0 scale for each 32 × 32 block of FP8 weights | 11 |
| `quantization_config.scale_fmt` | `ue8m0` | Shared weight and activation scales are E8M0 powers of two | 11, C |
| `quantization_config.expert_dtype` | `fp4` | Routed expert weights are stored as MXFP4 | 11 |

### Text model: type, size and token IDs

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `text_config.model_type` | `deepseek_v41_text` | Identifier for the text backbone | 16 |
| `text_config.vocab_size` | `129280` | Number of token IDs, including special tokens and unallocated holders | 16, 17 |
| `text_config.hidden_size` | `5120` | Numbers in a token's vector and in each residual copy | 7, 13, 16 |
| `text_config.moe_intermediate_size` | `2304` | Middle width of each expert network | 12, 16 |
| `text_config.num_hidden_layers` | `40` | Transformer blocks: 20 encoder layers followed by 20 decoder layers | 9, 16 |
| `text_config.num_attention_heads` | `64` | Query heads in each attention layer | 7, 16 |
| `text_config.num_key_value_heads` | `1` | One shared stored entry per layer and token, read by all query heads | 7 |
| `text_config.head_dim` | `512` | Numbers in each query head and in each stored entry | 7 |
| `text_config.hidden_act` | `silu` | Activation function on the gate half of SwiGLU | 12 |
| `text_config.swiglu_limit` | `10.0` | Clamp: gate upper bound 10, linear component between −10 and 10 | 12, 21 |
| `text_config.rms_norm_eps` | `1e-20` | Small stabiliser added inside RMSNorm, and in the mixing computation | 13, 16 |
| `text_config.attention_bias` | `false` | False: attention projections have no learned bias | 16 |
| `text_config.attention_dropout` | `0.0` | Zero: no dropout is applied in attention | 16 |
| `text_config.initializer_range` | `0.02` | Starting-weight spread for libraries that create a model; unused by the released inference code | 16 |
| `text_config.use_cache` | `true` | Library flag to keep KV entries between generation steps | 16 |
| `text_config.tie_word_embeddings` | `false` | False: input embedding and output head are separate matrices | 16, 18 |
| `text_config.max_position_embeddings` | `1048576` | Maximum sequence length, one million tokens (2²⁰) | 8, 16 |

### Text model: attention compression and indexing

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `text_config.qk_rope_head_dim` | `64` | Last numbers of each query and entry rotated for position | 7, 8 |
| `text_config.q_lora_rank` | `1280` | Narrow middle through which queries are formed | 7 |
| `text_config.o_lora_rank` | `1024` | Width of each output group's compressed result | 7 |
| `text_config.o_groups` | `8` | Groups into which the 64 query heads are gathered at the output projection | 7 |
| `text_config.rope_theta` | `10000` | Base for positions in the two window-only layers (0 and 1) | 8 |
| `text_config.rope_scaling.rope_type` | `yarn` | Rotary extension type: YaRN | 8 |
| `text_config.rope_scaling.factor` | `16` | Stretch factor from 65,536 to 1,048,576 positions | 8 |
| `text_config.rope_scaling.beta_fast` | `32` | YaRN's fast-rotation boundary parameter | 8 |
| `text_config.rope_scaling.beta_slow` | `1` | YaRN's slow-rotation boundary parameter | 8 |
| `text_config.rope_scaling.original_max_position_embeddings` | `65536` | Unstretched rotary training window before extension | 8 |
| `text_config.sliding_window` | `128` | Length of the short attention window in every layer | 8, 9 |
| `text_config.compress_ratios` | `43 values: [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1 …  1, 1, 1, 1, 0, 0, 0]` | Per-layer long-range compression m: 0 window only, 2 one entry per two tokens, 1 one per token; 40 layer values plus 3 drafter entries | 9, 10, 28 |
| `text_config.compress_rope_theta` | `160000` | Rotary frequency base for every long-range layer, merged or not, including its queries and window entries | 8 |
| `text_config.kv_source_layer_ids` | `[2, 8, 14, 20]` | Full layers whose long-range store later sharing layers read | 10 |
| `text_config.index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | Full and Reindex layers that compute their own index queries and top-k choice | 10 |
| `text_config.index_n_heads` | `32` | Query heads of the sparse-attention indexer | 8, 10 |
| `text_config.index_head_dim` | `128` | Width of each index query key and value | 8, 10 |
| `text_config.index_topk` | `512` | Past entries selected for each sparse-attention query | 8, 10 |
| `text_config.candidate_source_layer_id` | `20` | Layer 20 builds the coarse candidate pool borrowed by later Reindex layers | 10 |
| `text_config.candidate_topk_blocks` | `2048` | Blocks kept in that candidate pool | 10 |
| `text_config.candidate_block_size` | `8` | Consecutive positions represented by one candidate block | 10 |

### Text model: mixture of experts

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `text_config.n_routed_experts` | `384` | Routed expert networks in each mixture-of-experts layer | 12 |
| `text_config.n_shared_experts` | `1` | Always-active shared expert in each layer | 12 |
| `text_config.num_experts_per_tok` | `6` | Routed experts activated for each token | 12 |
| `text_config.scoring_func` | `sqrtsoftplus` | Gate score: square root of softplus of the logit | 12 |
| `text_config.topk_method` | `noaux_tc` | Auxiliary-loss-free top-k selection using correction biases | 12 |
| `text_config.norm_topk_prob` | `true` | True: normalise the six selected routing weights before use | 12 |
| `text_config.routed_scaling_factor` | `1.5` | Multiplier applied to the combined routed-expert output | 12 |

### Text model: residual mixing (mHC)

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `text_config.hc_mult` | `4` | Copies of the residual stream in multi-head Hyper-Connections | 13 |
| `text_config.hc_sinkhorn_iters` | `20` | Sinkhorn balancing rounds used to turn raw mixes into doubly stochastic weights | 13 |
| `text_config.hc_eps` | `1e-06` | Small constant added to input weights and in each Sinkhorn round | 13 |

### Text model: Engram

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `text_config.engram_layer_ids` | `[1, 14]` | Zero-indexed layers at which an Engram lookup table sits | 14 |
| `text_config.engram_num_embeddings` | `[384006168, 384016682]` | Row counts of the two Engram tables, selected as sums of distinct primes | 14 |
| `text_config.engram_max_ngram_size` | `4` | Largest token run hashed for a lookup; orders 2, 3 and 4 are used | 14 |
| `text_config.engram_vocab_size` | `16000000` | Base size from which each hash head's prime row count is chosen | 14 |
| `text_config.engram_n_heads` | `8` | Hash heads per n-gram order | 14 |
| `text_config.engram_head_dim` | `256` | Numbers in each looked-up row; also the width of a hash head | 14 |
| `text_config.engram_pad_token_id` | `2` | Token ID used for positions before the sequence starts or beyond an image | 14 |
| `text_config.engram_compressed_vocab_size` | `99092` | Size of the tokeniser-compressed ID alphabet used by Engram hashes | 14 |

### Text model: DSpark

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `text_config.num_nextn_predict_layers` | `3` | Three DSpark drafter blocks, stored under the mtp namespace | 28 |
| `text_config.dspark_block_size` | `5` | Number of draft tokens proposed together in one DSpark block | 28 |
| `text_config.dspark_noise_token_id` | `128799` | Placeholder token ID filling future draft slots in the drafter input | 28 |
| `text_config.dspark_target_layer_ids` | `[37, 38, 39]` | Main-backbone layers whose states condition the drafter | 28 |
| `text_config.dspark_markov_rank` | `256` | Embedding and output rank of the lightweight Markov correction head | 28 |
| `text_config.dspark_n_routed_experts` | `128` | Routed expert networks in each DSpark block | 12, 28 |
| `text_config.dspark_num_experts_per_tok` | `3` | Routed experts active per draft position | 12, 28 |

### Vision encoder

| Field | Value | Meaning | Read with |
|---|---|---|---|
| `vision_config.model_type` | `deepseek_v41_vision` | Identifier for the DeepSeek-ViT encoder | 15 |
| `vision_config.num_hidden_layers` | `32` | Vision transformer blocks | 15 |
| `vision_config.hidden_size` | `1024` | Width of a vision patch vector | 15 |
| `vision_config.num_attention_heads` | `16` | Attention heads in each vision block | 15 |
| `vision_config.intermediate_size` | `2816` | Hidden width of each vision MLP | 15 |
| `vision_config.patch_size` | `14` | Pixels along each side of a square image patch | 15 |
| `vision_config.rope_theta` | `10000` | Rotary frequency base for the vision encoder's 2D positions | 15 |
| `vision_config.downsample_ratio` | `3` | 3 × 3 patches are merged into one image position | 15 |
| `vision_config.max_image_tokens` | `1024` | Full span of positions allowed for one picture, row and boundary markers included | 15 |
| `vision_config.min_pixels` | `295936` | Lower pixel-area bound used when planning an image size | 15 |
| `vision_config.max_wh_ratio` | `null` | Null: no maximum width-to-height ratio beyond the other size rules | 15 |

## Fields that are easy to misread

- **`dtype` is not a description of every weight.** It says `bfloat16`, and that is the default dtype for tensors a library creates. The released checkpoint mixes BF16, FP32, FP8 E4M3, FP8 E8M0 scales and packed FP4 E2M1 experts, as [chapter 11](../chapters/11-fewer-bits.md) counts. Read `dtype` as a library default, not as a format inventory.
- **`vocab_size` is not the number of reserved named tokens.** It is 129,280. The underlying vocabulary has 128,000 entries; special and added tokens occupy the remaining IDs, including numbered holders that have no individual name. [Chapter 17](../chapters/17-data.md) separates the counts.
- **`num_key_value_heads` says 1, but not everything stored is a key/value pair.** V4.1 stores one 512-number latent entry per token, shared by the query heads, and rotates part of the entry itself ([chapter 7](../chapters/07-smaller-entries.md)). The field survives because this is the Multi-Query-style interface that loading libraries expect.
- **`compress_ratios` has 43 entries, not 40.** The first 40 map to the backbone layers: 0 for window-only layers 0 and 1, 2 for encoder layers 2 to 19, and 1 for decoder layers 20 to 39. Three further zeros account for the drafter's three blocks, stored under the `mtp.*` namespace ([chapter 9](../chapters/09-reading-with-half-the-network.md), [chapter 28](../chapters/28-dspark-drafting-ahead.md)).
- **`rope_scaling` is YaRN, reported nowhere in the two papers.** The configuration says `yarn`, factor 16, original window 65,536 and boundary parameters 32 and 1; neither the V4 nor the V4.1 report describes applying YaRN ([chapter 8](../chapters/08-fewer-entries.md)).
- **`attention_dropout: 0.0` and `use_cache: true` are runtime hints.** Dropout is a training regulariser and is off for inference; `use_cache` tells a generation library to retain the KV state. Neither is a claim about how DeepSeek trained the model.
- **`initializer_range: 0.02` is not a disclosed initialisation recipe.** It is the conventional spread stored for libraries that create random weights. The report does not say how V4.1's weights were initialised, and the released inference code never reads the setting ([chapter 16](../chapters/16-the-whole-model.md)).
- **`max_image_tokens: 1024` includes the markers.** The count is n_h × (n_w + 1) + 2 positions: n_h rows of n_w image tokens, a marker after each row, and two boundary markers. A 32 × 32 grid of image tokens would therefore take 1,058 positions and not fit; the largest square is 31 × 31 image tokens, from a 1,302 × 1,302 pixel image, at 994 positions ([chapter 15](../chapters/15-images.md)).
- **`dspark_noise_token_id: 128799` is not text the model sees.** It fills the future draft slots of the drafter's own input so that one forward pass can propose several positions. The main tokenizer and prompt format are unaffected ([chapter 28](../chapters/28-dspark-drafting-ahead.md)).

## Sources

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The complete `config.json` at the pinned commit, all values and field names | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2, §4.2.1 | The architecture and settings that explain the fields | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348) | V4 settings that the changed-since comparisons in the chapters use | `deepseek2026v4` |
| [September V4.1-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | Confirmation that `config.json` is unchanged between releases | `deepseek2026v41flashrepo` |
