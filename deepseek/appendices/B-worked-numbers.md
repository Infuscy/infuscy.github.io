# Appendix B. Worked numbers

*Appendix. First draft, 22 December 2026. [The outline](../outline.md) lists all chapters and appendices.*

The chapters work out many numbers, and some of them come back again and again. This appendix gathers those, each with its working, so that they can be checked with a calculator. The last column links to the chapter that explains where the parts come from.

A GB is 10⁹ bytes here, and an MB is 10⁶. A full session has 1,048,576 tokens, which is 2²⁰. Results are rounded at the end, and exact counts are written out in full.

## Reported numbers, worked out again

DeepSeek reports all of these. The sizes of the cache are in the report's first figure ([V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)), the sizes of the model in [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), and the last row in [§1](https://arxiv.org/html/2609.19969v1#S1). The third column comes from the released files.

| Number | Reported | Worked out | Chapter |
|---|---|---|---|
| Cache for each token, V1 67B | 389,120 bytes | 95 × 8 × 128 × 2 × 2 = 389,120 | [4](../chapters/04-the-transformer.md#what-can-be-kept) |
| Cache for each token, V3.2 | 48,068 bytes | 61 × (528 + 128 + 132) = 48,068 | [7](../chapters/07-smaller-entries.md#leaving-it-packed) |
| Cache for each token, V4-Flash | 3,514 bytes | 21 × (584 + 68) ÷ 4 + 20 × 584 ÷ 128 = 3,514.25 | [8](../chapters/08-fewer-entries.md#merging-neighbours) |
| Cache for each token, V4.1-Flash | 890 bytes | 3 × 356 ÷ 2 + 356 = 890 | [11](../chapters/11-fewer-bits.md#the-main-cache-in-4-bits) |
| Parameters of the main network | 552 billion | 551,566,180,464 | [16](../chapters/16-the-whole-model.md#counting-the-parameters) |
| Parameters of Engram | 196 billion | 196,928,504,320 | [16](../chapters/16-the-whole-model.md#what-the-reports-figures-count) |
| Parameters at work when a token is read | 8 billion | 7,895,577,912 | [16](../chapters/16-the-whole-model.md#the-parameters-a-token-uses) |
| Parameters at work when a token is written | 16 billion | 16,130,590,832 | [16](../chapters/16-the-whole-model.md#the-parameters-a-token-uses) |
| Extra work for a token at a million tokens, against 4,096 | 1/4 | 13.50 ÷ 10.77 − 1 = 25% | [16](../chapters/16-the-whole-model.md#the-work-of-writing-a-token) |

Two of them need a remark. The figure for Engram is a little low, since its tables alone hold 196.6 billion. And the 25% depends on what counts as work. Other readings of the code give between 24% and 38%.

## The cache

| Number | Working | Result | Chapter |
|---|---|---|---|
| One long-range entry | 512 ÷ 2 + 512 ÷ 16 | 288 bytes | [11](../chapters/11-fewer-bits.md#the-main-cache-in-4-bits) |
| Its index key | 128 ÷ 2 + 128 ÷ 32 | 68 bytes | [11](../chapters/11-fewer-bits.md#the-main-cache-in-4-bits) |
| Both together | 288 + 68 | 356 bytes | [11](../chapters/11-fewer-bits.md#the-main-cache-in-4-bits) |
| One entry in a window | 512 + 512 ÷ 32 | 528 bytes | [11](../chapters/11-fewer-bits.md#why-the-window-stays-in-fp8) |
| Long-range entries of a full session | 890 × 1,048,576 | 933 MB | [1](../chapters/01-the-model-youre-going-to-build.md#the-readers-check) |
| All windows of a session | 40 × 128 × 528 | 2.7 MB | [1](../chapters/01-the-model-youre-going-to-build.md#the-memory) |
| All windows, with room for the drafts | 40 × 134 × 528 | 2.8 MB | [26](../chapters/26-running-the-model.md#the-cache-in-pages) |
| The windows saved at one place of a text | 20 × 134 × 528 | 1.4 MB | [27](../chapters/27-keeping-the-cache-for-days.md#two-caches-two-lifetimes) |
| Entries that a new token reads | 2 × 128 + 38 × (128 + 512) | 24,576 | [16](../chapters/16-the-whole-model.md#the-work-of-writing-a-token) |
| Entries that are scored for it at a million tokens | 3 × 1,048,576 ÷ 2 + 1,048,576 + 4 × 16,384 | 2,686,976 | [10](../chapters/10-fewer-layers-that-store.md#what-sharing-saves-in-scoring) |
| Layer steps to rebuild the decoder's windows exactly | 20 + 127 × 19 × 20 ÷ 2 | 24,150 | [9](../chapters/09-reading-with-half-the-network.md#what-an-exact-rebuild-costs) |
| Layer steps with bounded replay | 20 × 128 | 2,560 | [9](../chapters/09-reading-with-half-the-network.md#bounded-replay) |

## The weights

| Part | Working | Parameters | Chapter |
|---|---|---|---|
| One expert | 3 × 5,120 × 2,304 | 35,389,440 | [12](../chapters/12-experts.md#what-one-layer-holds) |
| Experts that the gates choose from | 40 × 384 × 35,389,440 | 543,581,798,400 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| Shared experts | 40 × 35,389,440 | 1,415,577,600 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| Attention | 40 × 126,617,408 | 5,064,696,320 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| Compressors and indexers | 3 × 10,715,776 + 8,094,336 + 4 × 5,406,720 | 61,868,544 | [10](../chapters/10-fewer-layers-that-store.md#weights-by-job) |
| Gates, mixing of the copies and norms | 78,673,920 + 39,323,760 + 409,600 | 118,407,280 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| Word table and output head, with the last norm | 2 × 129,280 × 5,120 + 5,120 | 1,323,832,320 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| **The main network** | The six rows above | **551,566,180,464** | [16](../chapters/16-the-whole-model.md#counting-the-parameters) |
| Engram's tables | (384,006,168 + 384,016,682) × 256 | 196,613,849,600 | [14](../chapters/14-engram.md#what-the-tables-hold) |
| Engram's other weights | 2 × (25,600 × 6,144 + 40,960) | 314,654,720 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| The drafter | From the files | 14,225,362,530 | [16](../chapters/16-the-whole-model.md#what-the-model-holds) |
| The path for pictures | From the files | 485,268,480 | [15](../chapters/15-images.md#what-the-path-holds) |
| **All** | The main network and the four rows below it | **763,205,315,794** | [16](../chapters/16-the-whole-model.md#counting-the-parameters) |

The total is the number that Hugging Face shows for the files ([1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)). In their formats, with all scales, the weights take 510,286,023,000 bytes. That's 5.35 bits for each parameter ([chapter 16](../chapters/16-the-whole-model.md#counting-the-bytes)).

## Time and memory

| Number | Working | Result | Chapter |
|---|---|---|---|
| Time to read the weights for one token on a B200 | 12.7 ÷ 8,000 | 1.6 milliseconds | [5](../chapters/05-the-machine.md#the-readers-check) |
| Time for their arithmetic | 2 × 15.8 billion ÷ (4.5 × 10¹⁵) | 7 microseconds | [5](../chapters/05-the-machine.md#the-readers-check) |
| Tokens a second for one text, at most | 1 ÷ 0.0016 | about 630 | [5](../chapters/05-the-machine.md#the-readers-check) |
| One expert in FP4, with its scales | 35,389,440 × (1 ÷ 2 + 1 ÷ 32) | 18.8 MB | [26](../chapters/26-running-the-model.md#few-gpus-read-many-write) |
| What a token carries from one pipeline stage to the next | 4 × 5,120 × 2 | 40,960 bytes | [20](../chapters/20-splitting-the-model-across-gpus.md#four-copies-at-every-cut) |
| Training state for each of 64 GPUs in NVIDIA's recipe | 10 × 748.5 billion ÷ 64 | 117.0 GB | [20](../chapters/20-splitting-the-model-across-gpus.md#the-open-recipes) |

## The training run

| Number | Working | Result | Chapter |
|---|---|---|---|
| Steps | 45 × 10¹² ÷ (100.6 × 10⁶) | 447,316 | [21](../chapters/21-the-pre-training-run.md#one-batch-size) |
| Sequences of 65,536 tokens in a step | 100.6 × 10⁶ ÷ 65,536 | 1,535 | [21](../chapters/21-the-pre-training-run.md#long-sequences-late) |
| Sequences of 1,048,576 tokens in a step | 100.6 × 10⁶ ÷ 1,048,576 | 96 | [21](../chapters/21-the-pre-training-run.md#long-sequences-late) |
| Learning rate at 34 trillion tokens | (2.6 × 10⁻⁴ + 2.6 × 10⁻⁵) ÷ 2 | 1.43 × 10⁻⁴ | [21](../chapters/21-the-pre-training-run.md#the-learning-rate-up-level-down-level) |
| Operations | 6 × 16 billion × 45 trillion | 4.3 × 10²⁴ | [6](../chapters/06-training-on-many-machines.md#size-or-data) |
| Tokens by Chinchilla's rule, for the whole main network | 20 × 552 billion | 11 trillion | [6](../chapters/06-training-on-many-machines.md#the-readers-check) |
| Tokens by the same rule, for the weights at work | 20 × 16 billion | 0.3 trillion | [6](../chapters/06-training-on-many-machines.md#the-readers-check) |

The number of steps is less exact than it looks. The report gives the batch as 100.6 million tokens, a rounded figure, so rounding alone could move the result by a few hundred steps.

## Chances and errors

| Number | Working | Result | Chapter |
|---|---|---|---|
| Tokens from a round of five drafts, if each is right in 80% of the cases | 1 + 0.8 + 0.8² + 0.8³ + 0.8⁴ + 0.8⁵ | 3.69 | [28](../chapters/28-dspark-drafting-ahead.md#the-readers-check) |
| What's left of the price for length when the effort rises by τ | 1 ÷ e | 37% | [24](../chapters/24-post-training-v41.md#why-the-price-falls-this-way) |
| Standard error of 453 right answers in 480 | √(0.944 × 0.056 ÷ 480) | 1.05 points | [29](../chapters/29-measuring-the-model.md#the-readers-check) |
| Smallest clear gap between two such scores | 2 × √(1.05² + 1.05²) | 3 points | [29](../chapters/29-measuring-the-model.md#the-readers-check) |
| How far December's weights should be from September's, if the training went on from October's | √(1.76² + 2.36²) | 2.94% | [30](../chapters/30-what-changed-in-1214.md#how-far-the-weights-moved) |

## Why a careful calculation can differ

- **Empty space.** An entry of V4-Flash needs 583 bytes and takes 584, because its 7 bytes of scales are filled up to 8. With 583, the cache would come to 3,508.84 bytes for each token instead of 3,514.25 ([chapter 8](../chapters/08-fewer-entries.md#merging-neighbours)).
- **What was counted.** With the path for pictures, the main network has 552,051,448,944 parameters. That also rounds to 552 billion, so the report's figure can't tell which count it is ([chapter 16](../chapters/16-the-whole-model.md#what-the-reports-figures-count)).
- **Unknown choices.** The report doesn't say which operations it counts, or with what weights. Where that matters, the chapters say which reading they use, and what other readings would give.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.1, Figure 1 | The reported sizes of the cache and of the model, and the extra work at a million tokens | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, the shapes and formats of all weights, and the total that Hugging Face shows | `deepseek2026v41flash1214` |
