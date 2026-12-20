# Appendix D. Symbols and glossary

*A reference to the notation and terms used in this book. First draft, 20 December 2026.*

Mathematics is easier to follow when the same letter keeps its job. This appendix collects the symbols used in the formula blocks of chapters 7 to 31 and gives short definitions of the technical terms. Each row names the chapter or chapters where the notation is used. Symbols are local to a chapter unless a row says otherwise; page-wide notation is deliberately not imposed where two subjects would collide. For example, *b* is an effort level in reinforcement learning, a token's position within a block in sparse indexing, and a gate bias in a mixture of experts. The chapter says which one is meant.

## Symbols

### Shapes, positions and data

| Symbol | Meaning | Used in |
|---|---|---|
| *t* | Position of the token currently being processed, or its index in a sequence | 7, 8, 9, 10, 13, 14 |
| *N* | Number of tokens in the input sequence; in chapter 31, number of GPUs | 9, 15, 26, 31 |
| *x*, *x_t* | The vector of numbers representing a token or patch; its width is given by the context | 7, 8, 9, 12, 13, 14, 15 |
| *d* | Width of a vector: 5,120 for a residual copy in chapter 13; 2,304 for an expert in chapter 19, where *h* is 5,120 | 13, 19 |
| *L* | Number of layers; 40 in the backbone | 9, 27 |
| *L*/2 | Number of decoder layers: half the layers, 20 when *L* = 40 | 9, 27 |
| *n*_win, *W* | Width of the short sliding window; 128 tokens | 8, 9, 27 |
| *n*_h, *n*_w | Number of image tokens down and across after downsampling | 15 |
| *h*, *w* | Number of 14-pixel patches down and across an image | 15 |
| *T* | Number of training tokens, or number of sampled tokens in a trajectory, according to context | 17, 21, 24, 28 |
| *B* | Training batch in tokens per optimiser step; a set of training effort levels; a verification batch in chapter 28; or bytes in chapter 31. The context distinguishes them | 21, 24, 28, 31 |
| *θ* | Model parameters, or the policy they define | 18, 24 |
| *G* | Group size: answers sampled for one prompt in GRPO | 23, 24, 25 |
| *M*_b | Number of responses sampled for one prompt at effort level *b* | 24 |

### Attention, compression and the cache

| Symbol | Meaning | Used in |
|---|---|---|
| *q*, *k*, *v* | Query, key and value vectors in attention | 4, 7, 8 |
| *q_h* | Query vector of head *h*; *e_j* is the stored entry at position *j* | 7 |
| *u* | The compressed query vector before expansion to heads | 7 |
| *e_t* | The 512-number entry a layer stores for token *t* | 7, 8 |
| *s_hj* | Attention score of head *h* against entry *j* | 7, 8 |
| *a_hj* | Softmax weight that head *h* gives entry *j* | 7, 8 |
| sink_h | Per-head attention sink score included in the softmax denominator | 7, 8 |
| rot(*t*, *v*) | Rotate the designated position pairs of vector *v* by the angles for position *t* | 7, 8 |
| *m* | Compression ratio: tokens per stored entry. Encoder long-range layers use 2, decoder layers 1 | 8, 9, 10, 27 |
| *c_t*, *z_t* | Content and gate vectors made from a token for a compressed entry | 8 |
| *j*, *b* | Index of a stored entry, or index of a block in a candidate pool; *b* here is not bias | 8, 10 |
| *k_j* | The 128-number index key stored beside entry *j* | 8, 10 |
| *I_l,j* | Index score that layer *l* gives entry or block *j* | 8, 10 |
| *w_h* | Scalar weight the indexer gives head *h* | 8, 10 |
| *S_l,t* | The set of 512 entries layer *l* selects for token *t* | 8, 10 |
| *pool_t* | The candidate pool of 2,048 blocks available to token *t* in a Reindex layer | 10 |
| *b*, *s_b* | Block index *b* covers positions 8*b* to 8*b*+7; *s_b* is the highest layer-20 index score in it | 10 |
| *m* (in *m*-HC) | Number of residual copies; 4. Not the compression ratio in the same sentence | 13 |
| *X*, *X[l]* | The four residual copies, or a single stored entry according to context | 13 |
| *a*, *c* | Input-mixing weights and output weights of a sublayer | 13 |
| *B*, *z* | The 4 × 4 residual mixing matrix and the 24 raw coefficients from which *a*, *c*, *B* are made | 13 |
| *K* | Number of draft tokens in one DSpark proposal; 5 in V4.1 | 28 |
| *p_k^d*, *p_k^t* | Draft and target distributions at draft position *k* | 28 |
| *U_k*, *B_k* | Base logits at draft position *k*; Markov bias added to them | 28 |
| *W*₁, *W*₂ | Markov-head embedding table and projection (distinct from the expert matrices) | 28 |
| *c_k* | Predicted confidence at draft position *k* | 28 |
| *a_j* | Prefix survival probability through draft position *j* | 28 |
| *ℓ_r* | Number of draft positions verified for request *r* | 28 |
| *τ_r* | Expected accepted tokens for request *r* | 28 |
| *R* | Number of requests in a verification batch | 28 |
| SPS(*B*), Θ | Engine steps per second for verification batch *B*, and expected token throughput | 28 |

### Experts, Engram and the token path

| Symbol | Meaning | Used in |
|---|---|---|
| *z_i* | Gate logit for routed expert *i* | 12 |
| *s_i* | Gate score, √(ln(1 + e^*z_i*)) in V4.1 | 12 |
| *b_i* | Learned or updated correction bias for expert *i* | 12 |
| *S* | The six routed experts chosen for a token | 12 |
| *g_i* | Routing weight of chosen expert *i*, scaled so the weights sum to 1.5 | 12 |
| *E_i*(*x*) | Output of expert *i* on token vector *x* | 12 |
| *W*_1, *W*_3, *W*_2 | Gate, linear and down projections of an expert | 12 |
| *X* (expert count) | Parameters in one expert; three matrices of 5,120 × 2,304 | 16 |
| *x*[*t*] | Engram's compressed group for token *t*, one of 99,092 | 14 |
| *g*[*k*] | Token group at offset *k* in an n-gram; padding group beyond an edge | 14 |
| *m*[*n*] | Hash of the *n*-gram, for orders 2, 3 and 4 | 14 |
| *r*[*n*, *j*] | Row index chosen by order *n*, head *j* | 14 |
| *p*[*n*, *j*], start[*n*, *j*] | Prime number of rows for a hash head, and its starting row in the table | 14 |
| *e* | Concatenation of the 24 looked-up rows, with scales applied | 14 |
| *h*[*c*], *s*[*c*], *a*[*c*] | Residual copy *c* before the lookup, its Engram gate score, and the resulting gate | 14 |
| *V* | Vocabulary, or the set of token IDs a distribution covers; *v* is one token in it | 24 |

### Learning, optimisation and rewards

| Symbol | Meaning | Used in |
|---|---|---|
| *η* | Learning rate: scale factor on an optimiser step | 18, 21 |
| *M*, *G*, *X*, *U* | Momentum buffer, gradient matrix, Muon's Nesterov-normalised update, and the Sinkhorn update before balancing | 18 |
| *m*, *v*, *g*, *w* | In AdamW's lower-case notation: first moment, second moment, gradient and weight of one element | 18 |
| *σ* | Singular value of a matrix, or sigmoid function; the context distinguishes them | 13, 18 |
| *w* | Weight-decay coefficient, or a scalar weight on a teacher or loss term according to context | 18, 24 |
| *r* | Reward of a response; *r*^len is its length-penalty term | 23, 24 |
| *b* | Requested effort level, an integer from 1 to 100 | 24 |
| B | The finite set of effort levels used during training | 24 |
| *b*_min | Lowest effort level in B | 24 |
| Δ*b*̄ | Average gap between training effort levels | 24 |
| *k*(*b*) | Effort-dependent coefficient of the length penalty | 24 |
| *k*₀ | Value of *k*(*b*) at *b*_min | 24 |
| *τ*, *λ* | Decay scale of the effort penalty, and the multiplier setting it from Δ*b*̄ | 24 |
| ℓ, ℓ_*b,j* | Number of reasoning tokens in a response | 24 |
| L_norm | Reference reasoning length in the penalty | 24 |
| Cmax | Cap on the length deduction | 24 |
| πθ, πE | The student policy and a teacher policy | 23, 24 |
| D_KL(πθ ∥ πE) | Reverse Kullback-Leibler divergence, with the student first: Σᵥ πθ(*v*) log(πθ(*v*) ÷ πE(*v*)) at a prefix | 24 |
| *A*_i | Advantage of response *i* within its group or batch | 23, 24 |
| *ρ*_i(θ) | Importance ratio between the new and old policy in a policy-gradient step | 23 |

### Systems, bandwidth and time

| Symbol | Meaning | Used in |
|---|---|---|
| *C* | Arithmetic operations performed for a token, or compute throughput of a device; units are stated locally | 19, 20 |
| *ρ* | Bytes of raw input per token (for example image bytes per text token) | 20 |
| B_IO, B_GPU | Bandwidth of the file system or input path and of the GPU | 20 |
| *P* | Number of parameters in a model, or a projection matrix according to context | 15, 20, 21, 31 |
| *F* | Delivered FLOP/s per GPU in the cost-plan formula | 31 |
| *u* | Fraction of peak compute sustained in the cost-plan formula | 31 |
| *P*(V4), *P*(V4.1) | Persistent cache footprint of a model version, in bytes | 27 |
| *α* | Share of V4's persistent cache that is short-window KV, about one half in the report | 27 |
| MFU | Model FLOPs utilisation: useful model arithmetic as a share of peak hardware arithmetic | 20 |
| PP, EP, CP, TP, DP | Pipeline, expert, context, tensor and data parallelism sizes | 6, 20 |
| TFLOP/s | Trillions of floating-point operations per second; a throughput, not a capacity | 5, 19, 20 |

## Glossary

The terms below are listed alphabetically. A bold term that appears first in a chapter is defined there; this list is a quick reminder and a pointer.

**Attention.** The operation in which each token forms a query and compares it with keys of tokens it is allowed to see, then collects a weighted sum of their values. The weights come from a softmax of the scores.

**Attention sink.** An extra, learned score per head, included in the softmax but attached to no stored entry. It gives probability mass a place to go when no token is useful. V4 and V4.1 append it to every head's scores: [chapter 8](../chapters/08-fewer-entries.md).

**Autoregressive generation.** Writing output one token at a time, each new token conditioned on everything already written. The same mechanism generates a reply and, with speculative decoding, verifies draft tokens.

**Base model.** The model after pre-training, before instruction fine-tuning or reinforcement learning. Its evaluation measures next-token prediction and downstream task ability without chat post-training: [chapters 21](../chapters/21-the-pre-training-run.md) and [29](../chapters/29-measuring-the-model.md).

**BF16.** A 16-bit floating-point format with eight exponent bits and seven fraction bits. It has FP32's range and roughly FP16's storage size, with fewer precision bits than FP16: [appendix C](C-number-formats.md).

**Causal Encoder-Decoder (CED).** V4.1's split of its 40 layers into a 20-layer causal encoder and a 20-layer decoder. Long-range decoder entries are projected from the final encoder states, so most prompt tokens need only the encoder: [chapter 9](../chapters/09-reading-with-half-the-network.md).

**Compressed Sparse Attention 2 (CSA2).** V4.1's attention design: stored entries compressed at rate *m*, a small indexer chooses the top 512 entries, and layers share stores, index keys or choices in Full, Reindex and Reuse modes: chapters [8](../chapters/08-fewer-entries.md), [9](../chapters/09-reading-with-half-the-network.md) and [10](../chapters/10-fewer-layers-that-store.md).

**Context parallelism (CP).** Splitting a long sequence across GPUs along the token axis. Attention entries made on other GPUs must be exchanged: [chapter 20](../chapters/20-splitting-the-model-across-gpus.md).

**Decode.** The phase that generates new tokens one at a time. It reads growing caches and relatively few weights per step, so memory bandwidth often dominates: chapters [5](../chapters/05-the-machine.md) and [26](../chapters/26-running-the-model.md).

**DSpark.** V4.1's speculative-decoding drafter: three small Transformer blocks propose five tokens in a parallel pass, a Markov head models dependencies, a confidence head estimates survival, and a scheduler chooses how many to verify: [chapter 28](../chapters/28-dspark-drafting-ahead.md).

**Engram.** A lookup-table memory placed at layers 1 and 14 of V4.1. Hashes of token n-grams select rows from two large tables, and a gate mixes their projected values into the four residual copies: [chapter 14](../chapters/14-engram.md).

**EPD disaggregation.** Separating Encoder, Prefill and Decode work so each can be scaled and scheduled independently: [chapter 26](../chapters/26-running-the-model.md).

**Expert parallelism (EP).** Distributing a mixture-of-experts layer's expert networks across GPUs and sending each token to the GPUs holding its chosen experts: chapters [19](../chapters/19-kernels.md) and [20](../chapters/20-splitting-the-model-across-gpus.md).

**FP8 E4M3.** An 8-bit floating-point format with four exponent bits, three fraction bits and a largest finite value of 448. DeepSeek uses it for most weight blocks, activations and short-attention windows: chapter [11](../chapters/11-fewer-bits.md) and [appendix C](C-number-formats.md).

**FP4 E2M1.** A 4-bit floating-point format holding 16 signed values from −6 to 6. With shared scales it reduces the main cache and expert weights: chapter [11](../chapters/11-fewer-bits.md) and [appendix C](C-number-formats.md).

**Gated activation / SwiGLU.** A feed-forward block in which one linear projection gates another through SiLU, then a down projection returns to the model width. V4.1 clamps the gate and linear values at 10: chapter [12](../chapters/12-experts.md).

**GRPO (Group Relative Policy Optimization).** A policy-gradient method that samples several answers per prompt, uses their group mean as the baseline and removes the value network. DeepSeekMath introduced it; R1 used it: [chapter 23](../chapters/23-learning-from-rewards.md).

**HBM (High Bandwidth Memory).** Fast memory on a GPU package. Model weights and active KV caches live here; capacity and bandwidth are separate limits: chapter [5](../chapters/05-the-machine.md).

**KV cache.** The stored key and value state for every processed token, reused when generating later tokens instead of recomputing earlier layers. V4.1's global cache is 890 bytes per token; short windows add a fixed 2.7 MB: chapters [7](../chapters/07-smaller-entries.md), [11](../chapters/11-fewer-bits.md) and [26](../chapters/26-running-the-model.md).

**MLA (Multi-head Latent Attention).** DeepSeek-V2's compression of keys and values into a small latent vector per token, expanded or folded into queries as needed. V4 keeps one shared 512-number entry for both roles: [chapter 7](../chapters/07-smaller-entries.md).

**MoE (Mixture of Experts).** Replacing one large feed-forward network with many smaller expert networks and a gate that activates only a few per token. V4.1 has 384 routed and one shared expert per layer: [chapter 12](../chapters/12-experts.md).

**mHC / Single-Pass mHC.** Manifold-constrained Hyper-Connections: four residual copies, with input, output and mixing weights constrained to behave stably. V4.1 shifts input mixing to use the previous sublayer's coefficients, removing a pass: [chapter 13](../chapters/13-the-residual-stream.md).

**MTP (multi-token prediction).** V3's and V4's drafting approach: extra heads trained jointly with the backbone to predict several future tokens. DSpark replaces it in V4.1 with a separately trained drafter: [chapter 28](../chapters/28-dspark-drafting-ahead.md).

**On-policy distillation (OPD).** Distilling a teacher into a student on trajectories the student itself generates, usually by matching next-token distributions. V4.1 uses more than 40 teachers: [chapter 24](../chapters/24-post-training-v41.md).

**PagedAttention.** Managing the KV cache as fixed-size blocks or pages, as an operating system manages memory, instead of requiring one contiguous allocation per request: [chapter 26](../chapters/26-running-the-model.md).

**Pipeline parallelism (PP).** Assigning consecutive layers to different GPUs and passing activations along stages in micro-batches. Pipeline bubbles are idle periods while a stage waits: chapters [6](../chapters/06-training-on-many-machines.md) and [20](../chapters/20-splitting-the-model-across-gpus.md).

**Prefill.** The parallel pass over the input prompt that fills the cache and, in an encoder-decoder, runs the encoder once. It is compute-heavy and reads the whole prompt: [chapter 26](../chapters/26-running-the-model.md).

**RMSNorm.** A normalisation that divides a vector by the root mean square of its entries and multiplies by a learned weight. It has no mean subtraction: [chapter 4](../chapters/04-the-transformer.md).

**RoPE (rotary position embedding).** Encoding position by rotating pairs of coordinates in queries and keys, so their dot products depend on relative position. V4.1 keeps rotary frequencies separately for compressed entries and stretches context to one million tokens with YaRN: chapters [4](../chapters/04-the-transformer.md) and [8](../chapters/08-fewer-entries.md).

**Speculative decoding.** A small drafter proposes several tokens, and the main model verifies them in one pass. Tokens matching its own distribution are accepted; the first mismatch is corrected. The output distribution is preserved under the standard rejection-sampling rule: [chapter 28](../chapters/28-dspark-drafting-ahead.md).

**SwiGLU.** See gated activation / SwiGLU.

**SWA (sliding-window attention).** Attention limited to the most recent window of tokens, here 128. V4.1's bounded replay reconstructs the windows approximately from only the last 128 tokens: chapters [8](../chapters/08-fewer-entries.md), [9](../chapters/09-reading-with-half-the-network.md) and [27](../chapters/27-keeping-the-cache-for-days.md).

**Tensor parallelism (TP).** Splitting individual matrices across GPUs and combining their partial results inside each layer: chapters [6](../chapters/06-training-on-many-machines.md) and [20](../chapters/20-splitting-the-model-across-gpus.md).

**Top-k selection.** Keeping only the *k* highest-scoring candidates. DeepSeek uses it for sparse attention (512 entries), expert routing (six experts) and the top-k kernel itself: chapters [8](../chapters/08-fewer-entries.md), [12](../chapters/12-experts.md) and [19](../chapters/19-kernels.md).

**YaRN.** A rotary-position scaling method that stretches context windows by adjusting frequencies. The released 1214 configuration applies it with factor 16 from 65,536 positions to 1,048,576; neither model report describes it: [chapter 8](../chapters/08-fewer-entries.md).

**ZeRO.** Sharding optimiser states, gradients and optionally parameters across data-parallel replicas to remove redundant memory. Its first stage is what V3 used: chapters [6](../chapters/06-training-on-many-machines.md) and [20](../chapters/20-splitting-the-model-across-gpus.md).
