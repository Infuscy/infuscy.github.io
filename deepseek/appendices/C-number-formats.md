# Appendix C. Number formats

*Appendix. First draft, 22 December 2026. [The outline](../outline.md) lists all chapters and appendices.*

A number format is a rule for what a row of bits means. [Chapter 11](../chapters/11-fewer-bits.md) explains which formats V4.1 uses, and why. This appendix is for looking things up: how to read the bits, what each format can hold, what the released files call it, and how a group of numbers is rounded.

## Reading the bits

The bits of a number are split into a sign, an exponent and a mantissa. One rule covers all the formats here:

```text
value = ±(1 + m / 2^M) × 2^(e − b)      if e isn't 0
value = ±(m / 2^M) × 2^(1 − b)          if e is 0

e     the bits of the exponent, read as a whole number
m     the bits of the mantissa, read as a whole number
M     how many bits the mantissa has
b     a fixed offset, so that the range lies around 1
```

Take the byte `01010110` in E4M3, the format of most FP8 numbers. The first bit is the sign, here plus. The next four, `1010`, are the exponent, which is 10. The last three, `110`, are the mantissa, which is 6. The offset is 7, so the value is (1 + 6 ÷ 8) × 2³ = 14.

The second line is for the smallest numbers. The byte `00000100` has an exponent of 0 and a mantissa of 4, so it stands for 4 ÷ 8 × 2⁻⁶ = 0.0078125. Without this line, no row of bits would mean zero.

Some rows of bits are kept for infinity, and for *not a number*, the result of something like 0 ÷ 0. FP32, BF16, FP16 and E5M2 give up their highest exponent for these. E4M3 has no infinity, and gives up only the row in which all bits after the sign are 1. That's why it reaches 448 and not just 240 ([FP8 paper, §3.1](https://arxiv.org/html/2209.05433v2#S3.SS1)). E2M1 has neither.

## What each format can hold

| Format | Sign, exponent and mantissa bits | Offset | Largest | Smallest above 0 | Values from 1 up to 2 |
|---|---|---|---|---|---|
| FP32 | 1, 8, 23 | 127 | 3.4 × 10³⁸ | 1.4 × 10⁻⁴⁵ | 8,388,608 |
| BF16 | 1, 8, 7 | 127 | 3.4 × 10³⁸ | 9.2 × 10⁻⁴¹ | 128 |
| FP16 | 1, 5, 10 | 15 | 65,504 | 6.0 × 10⁻⁸ | 1,024 |
| FP8, E5M2 | 1, 5, 2 | 15 | 57,344 | 1.5 × 10⁻⁵ | 4 |
| FP8, E4M3 | 1, 4, 3 | 7 | 448 | 0.0020 | 8 |
| FP4, E2M1 | 1, 2, 1 | 1 | 6 | 0.5 | 2 |
| E8M0 | 0, 8, 0 | 127 | 1.7 × 10³⁸ | 5.9 × 10⁻³⁹ | 1 |

*Calculated from the bits.*

V4.1 uses all of these but FP16 and E5M2. BF16 is FP32 with the last 16 bits cut off, so it reaches as far, in coarser steps. FP16 has finer steps than BF16 but stops at 65,504. E8M0 has no sign, no mantissa and no zero. It holds powers of two, and serves only as a scale ([microscaling paper, §2.2](https://arxiv.org/html/2310.10537v3#S2.SS2)).

E2M1 has so few values that they fit in one table. The top row gives the exponent and the mantissa:

| Sign | `000` | `001` | `010` | `011` | `100` | `101` | `110` | `111` |
|---|---|---|---|---|---|---|---|---|
| `0` | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |
| `1` | −0 | −0.5 | −1 | −1.5 | −2 | −3 | −4 | −6 |

## Names in the released files

The settings file and the weight files use names of their own ([1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)):

| Format | In `config.json` | In the weight files | Which weights |
|---|---|---|---|
| FP32 | | `F32` | The gates' biases, the mixing of the copies, attention's sinks |
| BF16 | `bfloat16` | `BF16` | The word table, the output head, the gates, the compressors, the index keys' matrices, the norms, the path for pictures |
| FP8, E4M3 | `fp8` | `F8_E4M3` | Engram's tables, attention, the shared experts |
| FP4, E2M1 | `fp4` | `I8` | The routed experts |
| E8M0 | `ue8m0` | `F8_E8M0` | The scales of all FP8 and FP4 weights |

`I8` usually means whole numbers of 8 bits. Here each byte holds two FP4 numbers instead, because the file format has no name for them ([chapter 16](../chapters/16-the-whole-model.md#counting-the-parameters)).

## One scale for a group

Eight bits, or even four, can't cover the range of the numbers in a model. So each group of neighbours shares a scale, and each number is its code times that scale. The scales cost a little space:

| Used for | Numbers | Group | Scale | Bits for each number |
|---|---|---|---|---|
| Matrices in FP8 | E4M3 | 32 × 32 | E8M0 | 8.01 |
| Engram's tables, windows, inputs of matrices | E4M3 | 32 | E8M0 | 8.25 |
| Routed experts, index keys and index queries | E2M1 | 32 | E8M0 | 4.25 |
| Long-range entries | E2M1 | 16 | E4M3 | 4.5 |

The third row is the standard format MXFP4 ([microscaling paper, §2.2](https://arxiv.org/html/2310.10537v3#S2.SS2)). The fourth is close to NVIDIA's NVFP4, which adds one more scale for the whole tensor ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). V4.1 leaves that scale out ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)).

Here are four numbers, rounded to FP4 with both kinds of scale. Real groups have 16 or 32.

| | First | Second | Third | Fourth |
|---|---|---|---|---|
| Number | 0.7 | −2.1 | 3.3 | 0.2 |
| **Scale in E8M0: 1** | | | | |
| Divided by the scale | 0.7 | −2.1 | 3.3 | 0.2 |
| Nearest code | 0.5 | −2 | 3 | 0 |
| Read back | 0.5 | −2 | 3 | 0 |
| **Scale in E4M3: 0.5625** | | | | |
| Divided by the scale | 1.24 | −3.73 | 5.87 | 0.36 |
| Nearest code | 1 | −4 | 6 | 0.5 |
| Read back | 0.5625 | −2.25 | 3.375 | 0.28125 |

The largest number, 3.3, should become the largest code, 6. That asks for a scale of 3.3 ÷ 6 = 0.55. E8M0 has only powers of two, and the next one up is 1. E4M3 has 0.5625, which is much closer. The typical error is 0.21 with the first scale and 0.12 with the second. [Chapter 11](../chapters/11-fewer-bits.md#one-multiplier-for-many-numbers) makes the same comparison with groups of real size.

## Why the order of a sum matters

In BF16, the numbers from 256 on come in steps of 2: 256, 258, 260. So 256 + 1 lies halfway between two of them. The rule for such ties is to take the one whose last bit is 0, which is 256. Adding another 1 gives 256 again. But 1 + 1 is 2, and 256 + 2 is 258. The same three numbers, added in another order, give another sum.

That's harmless in itself. But a program that adds in a different order each time gives different results each time. [Chapter 19](../chapters/19-kernels.md#the-same-bits-every-time) shows how DeepSeek's kernels avoid this.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433), §3.1 | The two FP8 formats, and how E4M3 reaches 448 | `micikevicius2022fp8` |
| [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537), §2.2 | E8M0 as a scale, and the format MXFP4 | `rouhani2023mx` |
| [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | NVFP4 and its two scales | `nvidia2025nvfp4` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.4.4 | The format of the long-range entries, without a scale for the whole tensor | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Names of the formats in the settings file and the weight files | `deepseek2026v41flash1214` |
