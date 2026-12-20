# Appendix B. Worked numbers

*A single place to reproduce the book's load-bearing calculations. First draft, 20 December 2026.*

Each chapter shows its own working. This appendix gathers the numbers that recur across chapters, states the convention being used and gives a formula a reader can enter on a calculator. Unless a binary unit is named (`GiB`, `MiB`), **GB** and **MB** are decimal: 10⁹ and 10⁶ bytes. Token counts use T = 10¹² and M = 10⁶. Rounding is stated where it occurs; an exact integer from the files is not silently replaced by a rounded one.

Status labels keep their meaning: **reported** means DeepSeek states the figure, **in the code** means the released files show it, and **calculated** means the arithmetic below. A value can be both reported and reproduced by calculation; the table says so.

## 1. Cache sizes and memory

| Model | Formula | Bytes per token | Published or reported |
|---|---|---:|---|
| DeepSeek-V1 67B | 95 layers × 8 KV groups × 128 numbers × 2 (key and value) × 2 bytes | 389,120 | Reported; exact |
| DeepSeek-V3.2 | 61 layers × (528 entry + 128 position key + 132 indexer key) | 48,068 | Reported; exact |
| DeepSeek-V4-Flash | 21 CSA layers × (584 + 68) ÷ 4 + 20 HCA layers × 584 ÷ 128 | 3,514.25 | Report says 3,514; matches when rounded |
| DeepSeek-V4.1-Flash-1214, long-range store | 3 storing layers × 356 ÷ 2 + 1 storing layer × 356 | 890 | Reported in Figure 1; exact |

*Calculated, except the published column. Sources: V4.1 report Figure 1 and §2.4.4; V3.2-Exp code and chapter 7; V4-Flash's FlashMLA layout and chapter 8.*

The V4-Flash figure deserves its footnote. Using 583 bytes for the compressed entry gives 3,508.84 bytes per token, five below the report. FlashMLA's documented layout rounds each entry's seven scale bytes up to eight, making the entry 584 and restoring 3,514.25. The five-byte gap is a layout padding difference, not a hidden cache. [Chapter 8](../chapters/08-fewer-entries.md) gives both calculations.

### One entry of V4.1's long-range store

| Component | Numbers | Storage | Bytes |
|---|---:|---|---:|
| Main entry | 512 | E2M1, half a byte each → 256; 32 E4M3 scales at one byte each → 32 | 288 |
| Index key | 128 | E2M1 → 64; four E8M0 scales → 4 | 68 |
| **One stored entry with its index key** | | | **356** |

*From the layouts in [chapter 11](../chapters/11-fewer-bits.md), confirmed by the cache arithmetic and the report.*

The shared entry grows by its index key in the counted 890 bytes. Four layers build long-range stores: layers 2, 8 and 14 compress two tokens into one entry, and layer 20 stores one entry per token. Hence 3 × 356 ÷ 2 + 356 = **890 bytes per token**.

### Memory at one million tokens

| Quantity | Formula | Result |
|---|---|---:|
| Long-range cache, 1,048,576 tokens | 890 × 1,048,576 | 933,232,640 bytes = 933.23 MB (890 MiB) |
| V1 layout at the same length, for comparison | 389,120 × 1,048,576 | 408,021,893,120 bytes = 408.02 GB |
| Fixed short windows in V4.1's HBM | 40 layers × 128 tokens × 528 bytes | 2,703,360 bytes = 2.70 MB |
| Long-range plus every HBM window | 933,232,640 + 2,703,360 | 935,936,000 bytes ≈ 935.94 MB |
| Active windows in DeepInfer's serving layout | 20 stored windows × 134 tokens × 528 bytes | 1,415,040 bytes |
| Persistent footprint relative to V4 | (1 − α) × 1/4, with α ≈ 0.5 | about 1/8 |

*Calculated. The 890 bytes are long-range cache only. The persistent ratio concerns the stored cache on SSD or host memory and uses the report's two factors: removing SWA KV halves it (1 − α with α ≈ 0.5), and the global store is one quarter of V4's. It is not 890 bytes × a million converted to SSD size. At α = 0.48 the ratio is about 1/7.7; at α = 0.52, about 1/8.3. Sources: V4.1 §§3.2.1 to 3.2.2; [chapters 26](../chapters/26-running-the-model.md) and [27](../chapters/27-keeping-the-cache-for-days.md).*

### Replay arithmetic

| Rebuild | Formula | Tokens replayed |
|---|---|---:|
| Encoder, exact bound used in the report | L × n_win = 40 × 128 | 5,120 |
| Encoder, bounded replay | n_win | 128 |
| Decoder, exact bound | (L/2) × n_win = 20 × 128 | 2,560 |
| Decoder, bounded replay | n_win | 128 |
| Exact decoder layer-step staircase in chapter 9 | 1 + Σ from k=1 to 19 of (1 + 127k) | 24,150 layer steps |

*Calculated from the report's L × n_win and (L/2) × n_win bounds (§§3.2.1 to 3.2.2) and [chapter 9](../chapters/09-reading-with-half-the-network.md). Bounded replay is approximate; it is not a cheaper exact rebuild.*

## 2. What the whole model holds

The released files contain 48 safetensors shards and 96,085 named tensors. Counting each FP4 code as one parameter and excluding the stored scales gives **763,205,315,794 parameters** (in the code, exact; matches Hugging Face's count). The grouping is:

| Part | Parameters | Share |
|---|---:|---:|
| Routed experts, 384 in each of 40 layers | 543,581,798,400 | 71.22% |
| Engram tables | 196,613,849,600 | 25.76% |
| Drafter, three DSpark layers | 14,225,362,530 | 1.86% |
| Attention in 40 layers, with compressors and indexers | 5,126,564,864 | 0.67% |
| Shared experts, one in each layer | 1,415,577,600 | 0.19% |
| Embedding and output head with its norm | 1,323,832,320 | 0.17% |
| Path for pictures | 485,268,480 | 0.06% |
| Engram projections | 314,654,720 | 0.04% |
| Gates, mHC and norms | 118,407,280 | 0.02% |
| **In all** | **763,205,315,794** | **100%** |

*Calculated from all shard headers, independently re-summed in the audit of [chapter 16](../chapters/16-the-whole-model.md). Percentages may not add exactly because of rounding.*

### Rebuilding the expert count

One routed expert has three matrices of shape 5,120 × 2,304: the gate, the up projection and the down projection. Its count is 3 × 5,120 × 2,304 = **35,389,440**. Multiplying by 384 experts in each of 40 main layers plus 128 experts in each of three DSpark blocks gives (15,360 + 384) × 35,389,440 = **557,171,343,360** routed experts in all. The main 40 layers hold 15,360 × 35,389,440 = **543,581,798,400** of them; the other 13,589,544,960 belong to the drafter. One shared expert adds 35,389,440 in each of 40 layers: 1,415,577,600.

### Backbone and active counts

| Quantity | Formula | Result |
|---|---|---:|
| Backbone without Engram, drafter and picture path | 763,205,315,794 − 196,928,504,320 − 14,225,362,530 − 485,268,480 | 551,566,180,464 |
| The same with the picture path counted | 551,566,180,464 + 485,268,480 | 552,051,448,944 |
| One main layer, all parameters | Attention 126,617,408 + 385 experts × 35,389,440 + other 2,960,182 | 13,754,511,990 |
| One transformer layer's used parameters for one token | 126,617,408 + 7 × 35,389,440 + gate 1,966,464 + mHC 983,094 + norms 10,240 | 377,303,286 |
| Active parameters, reading a token | Sum over layers 0 to 19, plus embedding, Engram and layer 20's 2,692,736 stored-entry terms | 7,895,577,912 (about 8B) |
| Active parameters, writing a token | Sum over all 40 layers, plus embedding, Engram, final norm, head and the 61,868,544 compressors and indexers | 16,130,590,832 (about 16B) |
| Active parameters writing without the output head | 16,130,590,832 − 661,918,720 | 15,468,672,112 |

*Calculated from shard shapes in [chapter 16](../chapters/16-the-whole-model.md). The first backbone row excludes the 314.65M Engram projections as well as tables, drafter and picture path; including both the projections and the picture path also rounds to 552B.*

### Counting weight bytes

| Format | Parameters or scales | Bytes each | Bytes |
|---|---:|---:|---:|
| BF16 | 1,976,441,856 | 2 | 3,952,883,712 |
| FP32 | 42,307,282 | 4 | 169,229,128 |
| FP8 E4M3 | 204,015,223,296 | 1 | 204,015,223,296 |
| FP4 E2M1 | 557,171,343,360 | 0.5 | 278,585,671,680 |
| E8M0 scales | 23,563,015,184 | 1 | 23,563,015,184 |
| **Tensor data** | | | **510,286,023,000** |
| Tensor headers and their length prefixes | | | 10,689,944 |
| **All 48 files** | | | **510,296,712,944** |

*Calculated from shard headers; the data total equals the index file's `metadata.total_size`. HF's API `totalFileSize` adds the 7,470,294-byte index JSON itself. Average storage is 8 × 510,286,023,000 ÷ 763,205,315,794 = 5.35 bits per parameter. The tensors hold 96,085 named entries.*

## 3. Work for one written token

With *R* = 24,576 entries read per token across layers (2 × 128 window + 38 × 640 long-range, with the stored count matching layer by layer) and *S*(*n*) the average entries scored by the long-range indexers:

- *S*(4,096) = 26,624.
- *S*(1,048,576) = 2,686,976 because the hierarchical pool caps the four Reindex layers at 16,384 candidates.
- Multiplying each selected-entry score's matmul by 4,096 operations gives an added **27.3 million operations** per token at 4K and **2.75 billion** at 1M.
- Adding the expert, indexer and reading work gives **10.774 billion operations** at 4K and **13.498 billion** at 1M, a rise of **25.3%**. Other defensible conventions give 24% to 38%; the report says "about a quarter" with a different weighting.

*Calculated in [chapter 16](../chapters/16-the-whole-model.md), where the variants appear. The report does not list which operations it counts.*

At 100,000 tokens, the sparse indexers score 3 × (100,000 ÷ 2) + 100,000 + 4 × 16,384 = **315,536** entries per new token; without the four Reindex layers' pool cap they would score 650,000, and with an own indexer in every long-range layer **2,900,000**. At a million tokens that last count would be 30,408,704. These are entries scored, not attention operations; [chapter 10](../chapters/10-fewer-layers-that-store.md) derives them.

## 4. Pre-training arithmetic

| Quantity | Formula | Result |
|---|---|---:|
| Steps in 45T run | 45 × 10¹² ÷ 100.6 × 10⁶ | 447,316.1, rounded to 447,316 |
| Warm-up tokens | 2,000 × 100.6 × 10⁶ | 201.2B = 0.447% of 45T |
| Tokens in the learning-rate hold, to 28T | 28T − 0.2012T | 27.7988T = 61.8% |
| Tokens in cosine decay, 28T to 40T | 12T | 26.7%; 119,284 steps |
| Tokens at the floor, 40T to 45T | 5T | 11.1%; 49,702 steps |
| Steps to 28T, 34T, 40T | divide each by 100.6M | 278,330; 337,972; 397,614 |
| Sequences per 64K batch | 100.6M ÷ 65,536 | 1,535.03 |
| Sequences per 1M batch | 100.6M ÷ 1,048,576 | 95.94 |
| Midpoint learning rate at 34T | usual cosine interpolation: (2.6 × 10⁻⁴ + 2.6 × 10⁻⁵) ÷ 2 | 1.43 × 10⁻⁴ |
| Training operations | 45T × 16B × 6 | 4.32 × 10²⁴ FLOPs |
| Tokens per backbone parameter | 45T ÷ 552B | 81.5 |
| Tokens per released parameter | 45T ÷ 763.205B | 59.0 |
| Tokens per active decode parameter | 45T ÷ 16B | 2,812.5 |
| Tokens per active prefill parameter | 45T ÷ 8B | 5,625 |
| Dense Chinchilla-style budget at 20 tokens per parameter | 20 × 552B | 11.04T; actual is 4.1× as many |
| Training compute from the exact write-active count | 45T × 16.130590832B × 6 | 4.355 × 10²⁴, 0.8% above the 16B convention |

*Calculated in [chapter 21](../chapters/21-the-pre-training-run.md). The 2,000-step warm-up ends at step 2,000, so the first full step at the peak rate follows it; the decimal milestones are computed without rounding each batch, and a final partial step can cross a token milestone. See the chapter for those rounding notes.*

### Training state in NVIDIA's fine-tuning recipe

| Quantity | Formula | Result |
|---|---|---:|
| Trained parameters in recipe | 763,205,315,794 − drafter 14,225,362,530 − picture path 485,268,480 | 748,494,684,784 |
| Bytes each | weight 2 + gradient 2 + two Adam moments 2×2 + int16 remainder 2 | 10 |
| Total training state | 748,494,684,784 × 10 | 7,484,946,847,840 bytes = 7.485 TB |
| Per GPU on 64 GPUs | ÷ 64 | 116.95 GB |
| Number of 80 GB GPUs for state alone | 7.485 TB ÷ 80 GB | 93.6 → at least 94 |

*Calculated in [chapter 20](../chapters/20-splitting-the-model-across-gpus.md) from NVIDIA's recipe. The modelled state is weights, gradients and optimiser state, not activations.*

## 5. Post-training and DSpark

| Quantity | Formula | Result |
|---|---|---:|
| Penalty multiplier when effort rises by τ | exp(−1) | 0.367879 = 36.79%; falls to 1/e |
| Two more τ steps | exp(−2), exp(−3) | 0.135335, 0.049787 |
| Reverse KL, two-token example: student (0.5, 0.5), teacher (0.9, 0.1) | 0.5 log(0.5/0.9) + 0.5 log(0.5/0.1) | 0.510826 nats |
| Sampled-token contributions in that example | log(0.5/0.9), log(0.5/0.1) | −0.5878, +1.6094 |
| Expected tokens per round, five drafts at independent acceptance p = 0.8, all checked | Σ from j=0 to 5 of 0.8ʲ = (1 − 0.8⁶) ÷ 0.2 | 3.68928, about 3.7 |
| Expected accepted drafts alone in that convention | Σ from j=1 to 5 of 0.8ʲ | 2.68928 |

*Calculated in [chapter 24](../chapters/24-post-training-v41.md) from V4.1 Equations 9 and 10 and in [chapter 28](../chapters/28-dspark-drafting-ahead.md). The 3.7-token figure includes the target model's own next token; it assumes independent acceptance and verification of all five drafts. DSpark's Markov dependence and its scheduler mean it is an arithmetic expectation, not a measured speed-up.*

## 6. Reading a reported number against a calculation

Three recurring reasons make a careful calculation differ from a printed report:

1. **Layout padding.** V4-Flash's cache is 3,508.84 bytes from the raw fields but 3,514.25 when scale rows are padded to eight bytes. The report prints 3,514. The difference is explained, not rounded away.
2. **What was counted.** The report's "552B" backbone can include or exclude the picture path, and its "8B/16B active" counts omit or include different parts. The exact tensors decide the total; the chapter states its convention for active counts.
3. **Round numbers in a schedule.** 45T ÷ 100.6M is not an integer. Token milestones occur at step boundaries, so the last step can cross a milestone and a reported rate or time can be rounded. [Chapter 21](../chapters/21-the-pre-training-run.md) shows the remainders.

Where a report gives only a qualitative claim (FP4 quality loss, negligible replay error, faster tool calls), no calculation here turns it into a measurement. Those remain in [appendix E](E-what-is-not-public.md).

## Sources

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Shard headers, index, configuration and every exact parameter or byte count | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969) | Reported cache sizes, architecture counts, training schedule and headline efficiencies | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348) | V4's layouts, formulas and comparisons | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) | Earlier cache, parameter and training labels used for comparison | `deepseek2024v3` |
| [DeepSeek-V4.1-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | Confirmation that September tensors have the same count and shapes | `deepseek2026v41flashrepo` |
| [NVIDIA NeMo AutoModel V4.1-Flash documentation](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash) | Training-state recipe: 748B trainable, 10 bytes each | `nvidia2026automodel` |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | V4-Flash's 584-byte padded entry layout | `deepseek2025flashmla` |
| [Epoch AI DeepSeek-V4.1-Flash entry](https://epoch.ai/models/deepseek-v4-1-flash) | Independent cross-check of training compute | `epoch2026v41` |
