# Appendix C. Number formats

*A reference for the formats used in this book and in DeepSeek-V4.1-Flash-1214. First draft, 20 December 2026.*

A number format is a rule for spending bits on precision and range. This appendix collects the formats named in [chapter 11](../chapters/11-fewer-bits.md) and [chapter 16](../chapters/16-the-whole-model.md), gives their exact normal and subnormal ranges where they matter, and explains the two kinds of shared scale that DeepSeek uses. It is a lookup page; the derivations and the model's choices are in chapter 11.

## How a floating-point format is laid out

A floating-point number stores three things: a **sign** (one bit, positive or negative), an **exponent** (which sets the magnitude's power of two) and a **mantissa** or **fraction** (which sets the multiplier within that power of two). For an ordinary, or **normal**, value with *e* exponent bits, *f* fraction bits and exponent bias *b*, the numerical value is:

`(-1)^sign × (1 + fraction ÷ 2^f) × 2^(exponent − b)`

The leading 1 is not stored. It is the **implicit bit**. A format with *f* fraction bits therefore has *f* + 1 bits of precision for normal numbers. An **exponent field of all zeros** marks a subnormal, with the implicit bit 0 and a fixed exponent of 1 − *b*; subnormals lose leading fraction bits as they get smaller. The smallest positive subnormal is 2^(1 − *b* − *f*).

An exponent field of all ones normally marks infinity or not-a-number (NaN). The FP8 E4M3 format used here is a special case: it reserves its largest exponent patterns for NaN and has no infinity. That is what lets its largest finite value be 448 rather than the 240 an IEEE-style rule would give.

## The formats used or compared here

| Format | Sign, exponent, fraction bits | Bias | Largest finite | Smallest positive normal | Smallest positive subnormal | Precision bits (normal) |
|---|---|---:|---:|---:|---:|---:|
| FP32 | 1, 8, 23 | 127 | 3.4028 × 10³⁸ | 1.1755 × 10⁻³⁸ | 1.4013 × 10⁻⁴⁵ | 24 |
| BF16 | 1, 8, 7 | 127 | 3.3895 × 10³⁸ | 1.1755 × 10⁻³⁸ | 9.1835 × 10⁻⁴¹ | 8 |
| FP16 | 1, 5, 10 | 15 | 65,504 | 6.1035 × 10⁻⁵ | 5.9605 × 10⁻⁸ | 11 |
| FP8 E4M3 | 1, 4, 3 | 7 | 448 | 2⁻⁶ = 0.015625 | 2⁻⁹ = 0.001953125 | 4 |
| FP8 E5M2 | 1, 5, 2 | 15 | 57,344 | 2⁻¹⁴ ≈ 6.1035 × 10⁻⁵ | 2⁻¹⁶ ≈ 1.5259 × 10⁻⁵ | 3 |
| FP4 E2M1 | 1, 2, 1 | 1 | 6 | 1.0 | 0.5 | 2 |
| E8M0 scale | 0, 8, 0 | 127 | 2¹²⁷ | 2⁻¹²⁷ | none | 1 (a power of two only) |

*Calculated from the bit layouts in the cited format specifications. FP8 E4M3 is the OCP E4M3 variant used by DeepSeek: no infinities, one sign, four exponent bits and three fraction bits ([FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433), §3). E5M2 follows the IEEE convention, with infinities and NaNs. E2M1 values are from [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). E8M0 is the shared-exponent format of the [OCP microscaling specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).*

FP32 and BF16 have the same eight exponent bits, so they cover the same range at the top and bottom. BF16 gives up precision for that range: 8 significant bits instead of 24. FP16 has 11 significant bits but only five exponent bits, so its largest value is 65,504. This is why BF16 is used for training state and for values whose scale is uncertain, while FP16 is used where its narrow range is enough.

### The sixteen FP4 codes

FP4 E2M1 has 16 bit patterns in all. Their decoded values are exactly:

| Sign and exponent bits | Fraction 0 | Fraction 1 |
|---|---:|---:|
| 000 | +0 | +0.5 |
| 001 | +1.0 | +1.5 |
| 010 | +2.0 | +3.0 |
| 011 | +4.0 | +6.0 |
| 100 | −0 | −0.5 |
| 101 | −1.0 | −1.5 |
| 110 | −2.0 | −3.0 |
| 111 | −4.0 | −6.0 |

*Calculated by the E2M1 rule: bias 1, one fraction bit. The positive zero and negative zero behave as the same real number in arithmetic; only the sign bit differs.*

The values are not evenly spaced. They are widely spaced between 2 and 6 because two exponent bits have to cover the whole range. The gap from 4 to 6 cannot be filled by a midpoint value: the next representable number below 6 is 4. That coarseness is why chapter 11 spends a scale for each small group of numbers and why the model keeps its short-attention windows in FP8 instead of FP4.

## Shared scales

Storing a small number of low-precision codes is only useful if the group can be mapped back to real magnitudes. A **scale** does that: each code *q* is multiplied by a scale *s* to give an approximation *s* × *q*. The scale can be one number for a row, a block, a tensor or a whole group. A smaller group can follow its values more closely, at the cost of storing more scales.

Two families of scale appear in this book:

- **A power-of-two scale.** The scale is 2^e, stored as the exponent *e* in E8M0. Multiplication by a power of two changes only the exponent of an ordinary binary floating-point number, so it introduces no rounding error of its own. The E8M0 format has eight exponent bits, no sign, no fraction and a bias of 127; it represents powers from 2⁻¹²⁷ to 2¹²⁷. E8M0 is used for FP8 weights and activations and for the MXFP4 expert weights and indexer keys.
- **A fitted FP8 scale.** The scale is itself an FP8 E4M3 number. It can be any value the format represents, not only a power of two, so it can sit closer to the largest magnitude in its group. A non-power-of-two scale makes the reconstructed steps unevenly spaced in general, and its own rounding has to be counted. DeepSeek's FP4 stores use one E4M3 scale per 16 numbers and no second-level global scale. That is the NVFP4 idea without NVFP4's outer FP32 scale.

The **MX** formats of the OCP specification share one E8M0 scale across each block of 32 values. MXFP8 uses E4M3 or E5M2 codes with that shared exponent; MXFP4 uses E2M1 codes with it. **NVFP4**, by contrast, uses E2M1 codes, one E4M3 scale per 16 values and one FP32 scale for the whole tensor. DeepSeek's FP4 main cache takes the first two of those ideas and omits the third ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)).

### Which scale each part uses

| Part | Codes | Group | Scale | Bits per value including scales |
|---|---|---|---|---:|
| Routed experts' weights | E2M1 | 32 inputs | E8M0 | 4.25 |
| Other FP8 weights | E4M3 | 32 × 32 block | E8M0 | 8.01 |
| Engram tables | E4M3 | 32 in a row | E8M0 | 8.25 |
| Linear-layer inputs | E4M3 | 32 values | E8M0 | 8.25 |
| Short-window KV entries | E4M3 | 32 values | E8M0 | 8.25 |
| Long-range KV entries | E2M1 | 16 values | E4M3 | 4.5 |
| Indexer keys and queries | E2M1 | 32 values | E8M0 | 4.25 |

*From [chapter 11](../chapters/11-fewer-bits.md), where the layouts, checkpoint evidence and report sections are given. The bit counts are calculated; for example, E2M1 at 4 bits per value plus one 8-bit E4M3 scale per 16 values is 4.5 bits.*

## Worked conversions

### One E4M3 value

Take the eight E4M3 bits `0 1010 110`: sign 0, exponent field 10, fraction field 6. For a normal value the exponent is 10 − 7 = 3 and the fraction is 6 ÷ 8 = 0.75. Its value is 1.75 × 2³ = **14**. The bit pattern `0 0000 100` is subnormal: sign 0, exponent field 0, fraction 4. Its value is (4 ÷ 8) × 2⁻⁶ = 0.5 ÷ 64 = **0.0078125**. The largest pattern, `0 1111 110`, is 1.75 × 2⁸ = **448**; the all-ones mantissa patterns in the top exponent row are the NaNs that replace E4M3's infinities.

### One stored KV entry

A long-range KV entry in V4.1 has 512 E2M1 codes (256 bytes) and 32 E4M3 scales (32 bytes), one scale for each run of 16 values. An index key beside it has 128 E2M1 codes (64 bytes) and four E8M0 scales (4 bytes), one for each run of 32. One stored layer entry with its index key is therefore 288 + 68 = **356 bytes** (calculated). Three storing layers keep one entry per two tokens and the fourth keeps one per token, so 3 × 356 ÷ 2 + 356 = **890 bytes per token** ([chapter 11, the reader's check](../chapters/11-fewer-bits.md#the-readers-check)).

### Why a 4-bit entry can exceed 6

A group of E2M1 codes holds numbers up to 6 only if its scale is 1. A scale is itself an E4M3 number, whose largest finite value is 448. Multiplying the largest code, 6, by the largest possible scale, 448, gives **2,688** ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)). That is the format's ceiling, not a value observed in the model. The report says the largest RMSNorm weight magnitude in V4.1 is about 1, after RMSNorm the 512-number latent has length at most about √512, or 22.6, before rotation, and the largest observed magnitude during training is around 10, so 2,688 is far above the numbers the cache meets.

## Rounding and addition order

Shared scales decide which values are representable; rounding decides which representable value a calculation reaches. The rule for the common round-to-nearest mode is: choose the nearest representable value, and when two are equally near choose the one with an even last bit. A number below the smallest positive subnormal rounds to zero; a value above the largest finite number becomes infinity where the format has one.

Precision also makes arithmetic non-associative. In BF16, at 256 the spacing between adjacent values is 2^(8 − 7) = 2. Adding 1 to 256 lies halfway between 256 and 258 and ties to even, which is 256. Thus `(256 + 1) + 1 = 256`, while `256 + (1 + 1) = 258` (calculated). The same numbers give a unique real answer in exact arithmetic and two different BF16 answers in two parenthesizations. This is one reason [chapter 19](../chapters/19-kernels.md) distinguishes a deterministic kernel from a unique mathematical answer: a deterministic kernel fixes the order, and the order fixes the rounded result.

## Quick distinctions

- **BF16 is not a small FP16.** It trades precision for FP32's exponent range.
- **FP8 E4M3 is not integer int8.** Its values include fractions and powers of two; its largest finite value is 448, not 255.
- **FP4 is not int4.** E2M1's sixteen codes are signed floating-point values from −6 to 6, not the integers −8 to 7.
- **MXFP4 and the KV store's FP4 are different layouts.** MXFP4 uses one E8M0 scale per 32 values. The main KV cache uses one E4M3 scale per 16 values and no global FP32 scale. Both use E2M1 codes.
- **Power-of-two scales and fitted scales trade range for accuracy.** E8M0 is exact and simple; an E4M3 scale can be closer to the data, as Figure 11.2 in [chapter 11](../chapters/11-fewer-bits.md) shows.

## Sources

| Source | Used for | Key |
|---|---|---|
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2 layouts, ranges and finite-value conventions | `micikevicius2022fp8` |
| [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) | MX block size, shared E8M0 exponent, subnormals and rounding | `rouhani2023mx` |
| [OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Normative E8M0 and MX definitions | `ocp2023mx` |
| [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | E2M1 values and the two-level NVFP4 scale | `nvidia2025nvfp4` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.4.2, §2.4.4 | DeepSeek's chosen formats, scale groups and magnitude bound | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.2.1 | FP4 experts and indexer quantisation-aware training | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `quantization_config` and cached-entry layouts | `deepseek2026v41flash1214` |
