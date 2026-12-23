# 11. Fewer bits: FP8 and FP4

*Part II, A smaller memory. First draft, 15 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 10](10-fewer-layers-that-store.md) left DeepSeek-V4.1-Flash-1214 with 2.5 stored entries per token. This chapter spends fewer bits on each of their numbers. V4.1 keeps its stores in 4-bit numbers, its windows in 8-bit numbers, and nearly all its weights in one or the other. It gets there in two steps. It trains with 8-bit arithmetic. Then, during post-training, it rounds to 4 bits, so that the model learns to live with them. That brings the book's main number to its final value: 890 bytes per token.

**New to this?** Read [chapter 5](05-the-machine.md) first, for number formats, though this chapter repeats what it needs. Stores, windows and index keys are in [chapter 8](08-fewer-entries.md).

**Already know FP8 training and 4-bit block formats?** Skip to [The main cache in 4 bits](#the-main-cache-in-4-bits), then go to [the blueprint page](#the-blueprint-page).

## The problem

Each of the 2.5 entries holds 640 numbers: the 512 of the entry itself and the 128 of its index key ([chapter 8](08-fewer-entries.md)). All of them are kept for the whole session, and read whenever a layer chooses or attends.

Training usually keeps numbers like these in BF16, at 2 bytes each ([chapter 7](07-smaller-entries.md)). At that size, the entries would take 3,200 bytes per token. That's nearly as much as the 3,514 that V4-Flash needs for all its layers. V4 already stored less. It kept most of each entry in FP8, at 1 byte per number, and its index keys in FP4, at half a byte. But even in V4's formats, V4.1's entries would take 1,630 bytes per token (chapter 10).

Fewer bits mean fewer possible values. A number in 8 bits can take one of 253 values, and a number in 4 bits one of only 15. Every value has to be rounded to one of them, and the model has to work with what's left. So how few bits can each kind of number have? And how can it be rounded so that the model hardly notices?

Fewer bits also make arithmetic cheaper, where the hardware supports it. V4.1's report counts an FP8 operation as half a BF16 one, and an FP4 operation as a quarter ([Figure 2](https://arxiv.org/html/2609.19969v1#S1.F2)). This chapter is mostly about storage.

## How it works

The first two subsections explain what a number of a few bits can hold, and how a shared multiplier stretches its range. The next two cover training in few bits. The others go through V4.1: which part uses which format, how the two kinds of cache are stored, and how the model runs.

### What a number in bits can hold

The formats in this chapter are all floating-point numbers. Their bits are split into a sign, an **exponent** and a **mantissa**. The exponent picks a power of two, which sets how large the number is. The mantissa picks a point between that power and the next, which sets how precise it is.

For all but the smallest numbers, the value is ±(1 + m) × 2 to the power e − b. Here, e is the exponent, m is the mantissa read as a fraction, and b is a fixed offset that centres the range around 1.

More exponent bits give a wider range, and more mantissa bits give finer steps. BF16 has 8 exponent bits and 7 mantissa bits, so it covers a huge range with 128 values between each power of two and the next.

NVIDIA, Arm and Intel proposed two 8-bit formats in 2022. **E4M3**, with 4 exponent bits and 3 mantissa bits, is meant for weights and activations. E5M2, with 5 and 2, is meant for gradients, which need the wider range. E4M3 gives up infinity, and keeps only the all-ones pattern for not-a-number. That raises its largest value from 240 to 448 ([§3.1](https://arxiv.org/html/2209.05433v2#S3.SS1)).

DeepSeek-V3 used E4M3 for everything, gradients included. It found the range it needed another way, which the next section describes ([V3 report, §3.3.2](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS2)).

FP4 here means **E2M1**: a sign, 2 exponent bits and 1 mantissa bit. It holds 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and their negatives. That's 15 values in all, since 0 and −0 are the same ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). The steps double as the numbers grow, and the largest is only 12 times the smallest above 0.

**E8M0** has no sign and no mantissa. All 8 bits are exponent, so it holds only powers of two, from 2⁻¹²⁷ to 2¹²⁷ ([microscaling paper, §2.2](https://arxiv.org/html/2310.10537v3#S2.SS2)). That's no use for data. It serves as a multiplier for other numbers, since multiplying by a power of two only shifts their exponent.

Between 1 and 2, BF16 has 128 values, E4M3 has 8 and E2M1 has 2:

| Format | Sign, exponent and mantissa bits | Largest | Smallest above 0 | Values from 1 up to 2 | Used in V4.1 for |
|---|---|---|---|---|---|
| BF16 | 1, 8, 7 | 3.4 × 10³⁸ | 9.2 × 10⁻⁴¹ | 128 | Some weights, and the arithmetic of attention |
| FP8, E4M3 | 1, 4, 3 | 448 | 2⁻⁹, about 0.002 | 8 | Attention weights, windows, the inputs of linear layers |
| FP8, E5M2 | 1, 5, 2 | 57,344 | 2⁻¹⁶ | 4 | Nothing |
| FP4, E2M1 | 1, 2, 1 | 6 | 0.5 | 2 | Experts, stores, index keys and queries |
| E8M0 | 0, 8, 0 | 2¹²⁷ | 2⁻¹²⁷ | 1 | The multipliers of the next section |

*Calculated from each format's bits. The two FP8 formats are as defined in [§3](https://arxiv.org/html/2209.05433v2#S3) of their paper.*

Figure 11.1 draws the bits of each format.

![Figure 11.1. The bits of four number formats, drawn as rows of boxes. BF16 has 16 bits: 1 sign bit, 8 exponent bits and 7 mantissa bits, and its largest value is about 3.4 × 10³⁸. FP8 in its E4M3 form has 8 bits: 1 sign, 4 exponent and 3 mantissa, and its largest value is 448. FP4 in its E2M1 form has 4 bits: 1 sign, 2 exponent and 1 mantissa, and its largest value is 6. E8M0 has 8 exponent bits and nothing else, so it holds only powers of two, from 2⁻¹²⁷ to 2¹²⁷. Below, a number line from −6 to 6 marks the 15 values FP4 can hold: 0, and plus and minus 0.5, 1, 1.5, 2, 3, 4 and 6. The gaps between them double as the values grow.](figures/11-1-formats.svg)

*Figure 11.1. What the bits of each format hold, and the 15 values of FP4.*

### One multiplier for many numbers

On its own, FP4 covers 0.5 to 6. The numbers in a model spread much wider. So each stored number becomes a code times a **scale**, and a **group** of neighbouring numbers shares one scale. Chapters 7 and 8 called these groups runs.

To round a group, take its largest magnitude and pick the scale that maps it onto the format's largest value: 6 for E2M1, 448 for E4M3. Divide every number by the scale and round it to the nearest value the format holds. To read a number back, multiply its code by the scale.

A scale costs a byte per group. That's half a bit per number in groups of 16, and a quarter of a bit in groups of 32. What it buys is a range for each group. A large number then coarsens the steps of its own group only. A single scale for a whole tensor makes training sensitive to outliers. So DeepSeek-V3's FP8 training scaled activations in groups of 128 along each row, and weights in blocks of 128 × 128 ([§3.3.2](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS2)).

Two families of formats set out how groups and scales fit together:

- **MX** stands for the microscaling formats of the Open Compute Project. Researchers from Microsoft, AMD, Intel, Meta, NVIDIA and Qualcomm evaluated them in 2023. Every MX format has groups of 32 and an E8M0 scale. MXFP8 holds E4M3 or E5M2 numbers, MXFP6 holds 6-bit ones and MXFP4 holds E2M1 ([§2.2](https://arxiv.org/html/2310.10537v3#S2.SS2)). With 6-bit weights, activations and gradients, the paper's language models trained to the quality of 32-bit training. With MXFP4 weights, there was a small loss ([§1](https://arxiv.org/html/2310.10537v3#S1)).
- **NVFP4** came from NVIDIA in 2025. Its groups of 16 share an E4M3 scale, which needn't be a power of two. E4M3 covers a narrower range than E8M0, so NVFP4 adds a second scale in FP32 for the whole tensor. It takes 4.5 bits per number ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)).

The kind of scale matters. A power-of-two scale has to be rounded up, or the largest number would land above 6 and be clipped. So the largest number lands anywhere between 3 and 6, and the top of FP4's range can go unused. An E4M3 scale can come within about 6% of the exact one, half of one of its steps. NVIDIA's description of NVFP4 makes the same comparison ([NVIDIA](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)).

The MX paper has a recipe of its own. It takes the scale from the exponent of the largest number alone. That puts the largest number between 4 and 8, and anything above 6 is clipped ([§3](https://arxiv.org/html/2310.10537v3#S3)). DeepSeek's code rounds the scale up instead, so nothing is clipped ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L36)). Figure 11.2 rounds one group of 16 with both kinds of scale.

![Figure 11.2. One group of 16 numbers, between −3.64 and 2.71, rounded to FP4 in two ways, drawn on two number lines from −4 to 4. Each number is a dot above the line, joined to the value it rounds to. Top: with a scale in E4M3 of 0.625, FP4 reaches 0, and plus and minus 0.3125, 0.625, 0.9375, 1.25, 1.875, 2.5 and 3.75, so the steps stretch to just past the largest number, −3.64, which rounds to −3.75. The typical error is 0.112. Bottom: with a power-of-two scale of 1, FP4 reaches 0, and plus and minus 0.5, 1, 1.5, 2, 3, 4 and 6. The largest number rounds to −4, the 6 lies beyond every number and goes unused, and the steps near the top are coarser. The typical error is 0.166, about 1.5 times as large.](figures/11-2-one-group.svg)

*Figure 11.2. One group of 16 numbers rounded to FP4, with a fitted scale and with a power of two.*

The same comparison over many random vectors gives a rough guide to what each choice costs:

| Format | Used in V4.1 for | Bits per number | Error, bell-curve numbers | Error, more outliers |
|---|---|---|---|---|
| FP8, 32 per power-of-two scale | Windows | 8.25 | 2.7% | 2.7% |
| FP4, 16 per E4M3 scale | Stores | 4.5 | 9.5% | 9.2% |
| FP4, 32 per E4M3 scale | Nothing | 4.25 | 10.2% | 10.4% |
| FP4, 16 per power-of-two scale | Nothing | 4.5 | 11.3% | 12.5% |
| FP4, 32 per power-of-two scale (MXFP4) | Index keys, experts | 4.25 | 11.5% | 13.8% |

*Calculated: the error left after rounding 4,000 random vectors of 512 numbers, each scaled as RMSNorm leaves it, as a share of the vectors' size. The second set, drawn from Student's t distribution with 4 degrees of freedom, has more large values. Neither is the model's own data.*

A fitted scale gains more than halving the group, and both gains grow when there are outliers. FP8 leaves under a third of the error of the best FP4 format.

### Training in FP8

DeepSeek-V3, released in December 2024, was trained in FP8 ([§3.3](https://arxiv.org/html/2412.19437v2#S3.SS3)). Its report describes the framework:

- **Multiplications in FP8.** A training step has three matrix multiplications in each linear layer: the forward pass, and the gradients for the activations and for the weights. In most of these layers, all three take FP8 inputs and give BF16 or FP32 outputs. In theory, that doubles the speed of BF16 ([§3.3.1](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS1)).
- **The rest kept wider.** The embedding, the output head, the gates that pick experts, the normalisation and attention stay in BF16 or FP32 ([§3.3.1](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS1)). The master copy of the weights and the gradients are kept in FP32, and the optimiser's two running averages in BF16 ([§3.3.3](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS3)).
- **Scales from current values.** Each group's scale comes from its largest value at that moment, not from a history of earlier steps ([§3.3.2](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS2)).
- **Sums moved to FP32.** On the H800, the sums inside an FP8 multiplication keep only about 14 bits. On sums of 4,096 products, that gave errors of up to nearly 2%. So every 128 products, the partial sum is added into FP32 ([§3.3.2](https://arxiv.org/html/2412.19437v2#S3.SS3.SSS2)).

What did FP8 cost? In tests at two smaller sizes, on about a trillion tokens, the loss stayed within 0.25% of the loss of BF16 training ([§3.3](https://arxiv.org/html/2412.19437v2#S3.SS3)).

The V4 and V4.1 reports say little about the precision of pre-training. V4's refers to "the existing FP8 training framework" when it adds FP4 ([V4 report, §5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1)). V4.1's adds only that during training, the tables of Engram ([chapter 14](14-engram.md)) are stored and read in FP8 ([§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)).

The released checkpoint shows the formats that training produced ([one of its files](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/model-00005-of-00048.safetensors)). In 1214's layers, three parts are in E4M3, with one E8M0 scale for every block of 32 × 32 weights. They are the attention projections, the weights that make index queries, and the shared expert. The compressor, the weights that make index keys, the gate, the embeddings, the output head and the norms are in BF16. A few small parameters are in FP32.

In the code, every number entering a linear layer with FP8 or FP4 weights is first rounded to E4M3. One power-of-two scale serves every 32 numbers ([`linear`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L181)). That's MXFP8. V4 used blocks of 128 × 128 and groups of 128 ([V4 code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L17), [V4 config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)).

### Getting used to FP4

Why not just round the weights once the model is trained? That works for large models, but it can cost small ones a lot of accuracy, a Google team noted in 2017. Its answer was to train with the rounding in place: **quantisation-aware training**, or QAT ([§3](https://arxiv.org/html/1712.05877v1#S3)). The forward pass rounds weights and activations exactly as the inference engine will, and at the same points. The backward pass runs as usual. The weights are kept in full precision, so that small updates can add up. That way, the model learns to work with the rounded values.

But rounding has no useful gradient. A small change in its input usually changes nothing in its output. So the backward pass skips the rounding and passes the gradient through unchanged. V4's report calls this the **straight-through estimator** ([§5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1)).

V4 used QAT in post-training, for two parts in MXFP4 ([§5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1)):

- **The routed experts' weights,** a large share of the GPU's memory. The FP32 master weights are rounded to FP4, then converted to FP8 for the multiplication. The training framework already used FP8 weights, so QAT needed no other change. The gradient computed for the FP8 weights goes straight to the FP32 master weights.
- **The indexer's queries and keys.** The keys are cached in FP4, and both are multiplied in FP4. The index scores also went from FP32 to BF16. That made picking the top entries twice as fast and kept 99.7% of the same entries.

Does the conversion from FP4 to FP8 lose anything? No. E4M3 has 2 more exponent bits than E2M1, so FP8 blocks of 128 × 128 can absorb the finer FP4 scales. That works as long as those scales don't spread too far within a block. The report gives no limit. With power-of-two scales at both levels, the scales in one block could differ by a factor of up to 2¹⁴ = 16,384 (calculated).

The teacher and reference models of post-training were rounded the same way. Generating answers for reinforcement learning needs no backward pass. There, V4 used real FP4 weights rather than simulated ones, so that the model behaved as it would in service.

The report adds that with this method, the weights needn't be rounded again for the backward pass, which reads them transposed. A square block covers the same weights after transposing, but a group of 32 along a row doesn't. The MX paper makes the same point about its groups. Rounding and transposing don't commute, so a matrix and its transpose have to be rounded separately ([§3](https://arxiv.org/html/2310.10537v3#S3)).

V4's code adds a step that the report doesn't mention. Before rounding an index query or key, it applies a Hadamard transform, which mixes all 128 numbers into each other ([V4 code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L247)). One large number is then spread across the whole group. The scores don't change, because queries and keys are transformed alike and the transform keeps lengths and angles. V4.1's code no longer does it.

V4.1 extends QAT to the stores, again in post-training ([§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)). Here, FP4 saves storage rather than speeding up multiplication, because attention converts the stored numbers back before using them. So the format needs no FP4 arithmetic in the hardware, and V4.1 could choose a more accurate one than MXFP4. The report's introduction calls the cost of the FP4 cache marginal ([§1](https://arxiv.org/html/2609.19969v1#S1)).

The index keys stay in MXFP4, because they're multiplied in FP4. Other formats were more accurate in DeepSeek's tests. But it kept the standard one, so that as many kinds of hardware as possible can run it ([§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)).

Outside teams do the same when they train V4.1 further. Miles, a framework for reinforcement learning, rounds stored entries, index queries and index keys to FP4, and window entries to FP8. That's exactly what the serving engine does. Gradients pass straight through ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)).

NVIDIA has gone further. The two larger Nemotron 3 models are pre-trained in NVFP4, with weights, activations and gradients in 4 bits, for up to 25 trillion tokens. The last 15% of the network and a few other layers stay in wider formats. In NVIDIA's comparisons, made with two smaller models, the loss stayed within 1% of BF16 training ([§2.4](https://arxiv.org/html/2512.20856v1#S2.SS4)).

Is FP4 arithmetic faster? On NVIDIA's GB300, it peaks at 3 times the speed of FP8 ([§2.4](https://arxiv.org/html/2512.20856v1#S2.SS4)). But V4's report notes that on current hardware, multiplying FP4 by FP8 is no faster than FP8 by FP8. Future hardware could make it a third more efficient ([§1](https://arxiv.org/html/2606.19348v1#S1)).

### Which parts use which format

| Part | Numbers | Numbers per scale | Scale | Bits per number | Status |
|---|---|---|---|---|---|
| Routed experts' weights | E2M1 | 32 inputs | E8M0 | 4.25 | In the checkpoint |
| Attention projections, index queries' weights, shared expert, Engram's projections | E4M3 | A block of 32 × 32 | E8M0 | 8.01 | In the checkpoint |
| Engram's tables | E4M3 | 32 in a row | E8M0 | 8.25 | Reported, and in the checkpoint |
| Compressor, index keys' weights, gate, embeddings, output head, norms | BF16 | | | 16 | In the checkpoint |
| The inputs of linear layers with FP8 or FP4 weights | E4M3 | 32 | E8M0 | 8.25 | In the code |
| Window entries | E4M3 | 32 | E8M0 | 8.25 | Reported, and in the code |
| Stored entries | E2M1 | 16 | E4M3 | 4.5 | Reported, and in the code |
| Index keys and queries | E2M1 | 32 | E8M0 | 4.25 | Reported, and in the code |
| Index scores | BF16 | | | 16 | Reported for V4, and in the code |
| The arithmetic inside attention | BF16 | | | 16 | In the code |

*Bits per number include the scales. Engram is covered in [chapter 14](14-engram.md), and its use of FP8 is in [§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2).*

The routed experts of the 40 layers hold 40 × 384 × 3 × 5,120 × 2,304 = 543.6 billion weights, 98.5% of the backbone's 552 billion (calculated). In FP4 with their scales they take 289 GB, against 544 GB in FP8. [Chapter 12](12-experts.md) covers the experts, and [chapter 16](16-the-whole-model.md) counts the whole model.

### The main cache in 4 bits

V4.1 stores each entry of a store in E2M1, with one E4M3 scale for every 16 numbers. That's NVFP4 without its second, global scale ([§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)). The report picked it from the roughly 4-bit formats it tried, and left out the global scale to balance accuracy and simplicity.

Why can the global scale go? The stored numbers are small. Without a global scale, the largest number the format can hold is 448 × 6 = 2,688. The report works out a limit for what the cache needs. The largest RMSNorm weight in the trained model is about 1. So after RMSNorm, the 512 numbers of an entry have a length of at most about √512. RoPE turns pairs of numbers without changing their length. So no number can exceed about 22.6, and the largest seen during training was around 10.

Dropping the global scale cost no measurable accuracy and made the layout simpler. At the other end, the code keeps every scale at least 2⁻⁹, the smallest E4M3 value. So even a group of zeros gets a scale above 0 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L161)).

The 64 numbers that carry position are rounded like the rest, after RoPE. Rounding them before RoPE was only marginally more accurate in DeepSeek's tests, and would have added work at every step of decoding. In V4, those 64 numbers stayed in BF16, and took 128 of its 584 bytes (chapter 8).

Figure 11.3 shows where the bytes go. FlashMLA, DeepSeek's library of attention kernels, stores 256 bytes of codes. There are two to a byte, with the even-numbered one in the low 4 bits. The 32 scales follow ([FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L139)). The index key adds 64 bytes of codes and 4 scales. So an entry takes 356 bytes, against 652 in V4's formats. The main part alone takes 288 bytes instead of 584. The report describes that as nearly halving the storage, in GPU memory and on SSD alike.

![Figure 11.3. The 356 bytes of one stored entry in V4.1, drawn as a bar divided to scale. The first 256 bytes hold the entry's 512 numbers in FP4, two to a byte, and the next 32 bytes hold their scales in E4M3, one for every 16 numbers: together the 288 bytes of the main entry. The next 64 bytes hold the index key's 128 numbers in FP4, and the last 4 bytes hold their scales in E8M0, one for every 32 numbers: together the 68 bytes of the index key. A detail shows that each byte holds two numbers, the even-numbered one in its low 4 bits. Below, three bars drawn to one scale compare the same entry in three sets of formats: 356 bytes in V4.1's, 652 bytes in V4's, which keep 448 numbers in FP8 with 8 bytes of scales and 64 numbers in BF16, and 1,280 bytes in BF16.](figures/11-3-one-entry.svg)

*Figure 11.3. The 356 bytes of one entry, and the same entry in V4's formats and in BF16.*

### Why the window stays in FP8

Each layer's window keeps its last 128 tokens in E4M3, with one power-of-two scale for every 32 numbers, the position numbers included. That's 528 bytes per entry ([FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L138)). Why not FP4 here too? The report's only reason is that the window is sensitive to rounding ([§2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)), and it gives no measurements. Two calculations show why the choice costs little:

- **There is little to save.** The windows of all 40 layers take 2.7 MB per session, however long the session. FP4 would save 1.2 MB, as much as the stores need for about 1,400 tokens.
- **FP8 is far more precise.** On random numbers, the window's format leaves under a third of the error of the stores' format, as the table above shows.

V4 kept its windows in the same format as its stores, 584 bytes per entry (chapter 8). V4.1's windows round the position numbers too, which saves 56 bytes per entry.

### Running the model

The reference code doesn't store FP4. It rounds each entry and converts it straight back, so its cache holds rounded values in BF16 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L761)). The values match an engine's, but no memory is saved, just as the same code doesn't save the pool's work (chapter 10). FlashMLA stores the packed 288 bytes, and its notes expect the windows in FP8 and the stores in FP4.

DeepInfer, DeepSeek's inference framework, keeps the stores in FP4 unless told to use MXFP8 instead ([code](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/deepseek.py#L504)). Its deployment notes list the three uses of FP4: the stores, the index keys and the routed experts ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L269)).

An engine that merges steps into fewer kernels must keep every rounding the model was trained with. A merged kernel still has to round wherever the separate steps rounded, the SGLang team points out. That's true even when it no longer writes the rounded values to memory ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)).

vLLM uses MegaAttention, a FlashMLA kernel that reads the FP4 cache. It reports the format as 45% smaller than the FP8 cache it replaced ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)). That fits: the same entry takes 528 bytes in FP8, and 1 − 288 ÷ 528 = 45.5%.

## The blueprint page

This page has the number formats of DeepSeek-V4.1-Flash-1214: its settings, how one entry is rounded and stored, and what changed since V4. Which part uses which format is in [the table above](#which-parts-use-which-format). Where each part sits in the network is on the blueprint pages of [chapter 8](08-fewer-entries.md) and [chapter 10](10-fewer-layers-that-store.md).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `quant_method` | fp8 | Weights are FP8 unless stated otherwise | In the code |
| `activation_scheme` | dynamic | Scales for activations come from their current values | In the code |
| `weight_block_size` | 32, 32 | One scale for each block of 32 × 32 FP8 weights | In the code |
| `scale_fmt` | ue8m0 | Scales of weights and activations are powers of two | In the code |
| `expert_dtype` | fp4 | The routed experts' weights are FP4 | In the code |

These settings sit under `quantization_config` ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The code adds the sizes of the groups: 32 for the inputs of linear layers and for windows ([`fp8_block_size`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L27)), 32 for index keys and queries, and 16, with E4M3 scales, for stored entries ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L760)).

### Order of steps

Status: in the code, from [`fp4_quant_kernel`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L128) in `inference/kernel.py` and `Attention` in `inference/model.py`, with the layout from FlashMLA's notes. The steps round and store one entry of a store.

1. **Make the entry.** The compressor merges tokens and applies RMSNorm, giving 512 numbers (chapter 8).
2. **Rotate.** RoPE turns the last 64 numbers for the entry's position.
3. **Group.** Split the 512 numbers into 32 groups of 16 neighbours.
4. **Scale.** For each group, take the largest magnitude and raise it to at least 6 × 2⁻⁹. Divide it by 6 and round the result to the nearest E4M3 value.
5. **Round.** Divide each number by its group's scale, clip it to between −6 and 6, and round it to the nearest E2M1 value.
6. **Pack.** Put two codes in each byte, the even-numbered one in the low 4 bits, and append the 32 scales: 288 bytes.
7. **Read.** When a layer attends, multiply each code by its group's scale, and work in BF16.

An index key follows steps 3 to 5 with groups of 32 and a scale rounded up to a power of two, stored as E8M0. Its 128 codes and 4 scales take 64 + 4 = 68 bytes. Index queries are rounded the same way but never stored. A window entry has groups of 32, a power-of-two scale worked out with 448 in place of 6, and E4M3 codes: 512 + 16 = 528 bytes ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L708)).

### Formulas

The same steps again, for one group `g` of a stored entry:

```text
a        = the largest |x| over the 16 numbers of g, at least 6 · 2^-9
s        = E4M3(a ÷ 6)                                       stored, 1 byte
c        = E2M1(clip(x ÷ s, −6, 6))      for each x in g     stored, 4 bits
x'       = c · s                                             what attention reads

index keys:   32 numbers per group,   s = 2^ceil(log2(a ÷ 6)),   stored as E8M0
windows:      32 numbers per group,   s = 2^ceil(log2(a ÷ 448)), c = E4M3(x ÷ s)
```

### What is stored

| Part of one entry | Numbers | Format | Bytes |
|---|---|---|---|
| Codes of the entry | 512 | E2M1, 2 per byte | 256 |
| Scales of the entry | 32 | E4M3, 1 per 16 numbers | 32 |
| Codes of the index key | 128 | E2M1, 2 per byte | 64 |
| Scales of the index key | 4 | E8M0, 1 per 32 numbers | 4 |
| **One entry** | | | **356** |

*Calculated, with the layout also in the code and in FlashMLA's notes. The 890 bytes per token that it leads to are reported ([Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)).*

Each layer also keeps a window of 128 entries of 528 bytes, which makes 2,703,360 bytes per session for the 40 layers.

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Stored entries | 448 numbers in E4M3 with a scale per 64, and 64 in BF16: 584 bytes | 512 numbers in E2M1 with an E4M3 scale per 16: 288 bytes |
| Window entries | As the stored entries: 584 bytes | 512 numbers in E4M3 with a scale per 32: 528 bytes |
| Index keys | MXFP4: 68 bytes | MXFP4: 68 bytes |
| Transform before rounding index queries and keys | Hadamard | None |
| Blocks of FP8 weights | 128 × 128 | 32 × 32 |
| Inputs of linear layers | A scale per 128 | A scale per 32 |
| Routed experts | MXFP4 | MXFP4 |
| QAT in post-training | Experts, index queries and keys | V4's, extended to stored entries |
| Cache per token | 3,514 bytes | 890 bytes |

*Status: in the code and configuration of both releases, with the post-training reported.*

## The reader's check

Work out the size of one entry from its formats, then V4.1's cache per token. Then check how much room the format leaves. You need:

- An entry of 512 numbers in E2M1, with one 1-byte scale per 16, and an index key of 128 numbers in E2M1, with one 1-byte scale per 32.
- Chapter 10's 4 stores: three with an entry for every 2 tokens, and one with an entry for every token.
- The largest E2M1 value, 6, and the largest E4M3 value, 448.

Try it before reading on.

| Part | Working | Bytes |
|---|---|---|
| The entry's codes and scales | 512 × 4 ÷ 8 + 512 ÷ 16 | 288 |
| The index key's codes and scales | 128 × 4 ÷ 8 + 128 ÷ 32 | 68 |
| One entry | 288 + 68 | 356 |
| **Per token** | 3 × 356 ÷ 2 + 356 | **890** |

That's the published 890 bytes. The largest number an entry can hold is 448 × 6 = 2,688. That's 119 times the most the stored numbers can reach, √512 ≈ 22.6, and 269 times the largest seen in training, around 10. That headroom is why the global scale could go.

**A second check.** A window entry takes 512 × 8 ÷ 8 + 512 ÷ 32 = 528 bytes. With 128 of them in each of the 40 layers, the windows take 2,703,360 bytes, however long the session.

## What isn't public

- **How V4 and V4.1 were trained in FP8.** V3's report describes its framework in detail. V4's mentions an FP8 framework without describing it, and V4.1's mentions only Engram's tables.
- **Why the blocks shrank.** `weight_block_size` is 32×32 in 1214, where V4 used 128×128. The inputs of linear layers share a scale per 32 instead of per 128. Smaller blocks follow outliers more closely, and 32 is the MX group size, but neither report gives a reason. V4's report also gives no limit for the spread of FP4 scales within an FP8 block.
- **Which formats were compared.** DeepSeek tried other formats of about 4 bits for the stores. For the index keys, it found formats more accurate than MXFP4. The report names none of them and gives no scores.
- **What FP4 costs in quality.** The report calls the drop in performance marginal, and the window sensitive, with no numbers for either.
- **How the QAT of post-training ran:** at which stage, for how long, and whether teacher and reference models simulated the rounding too, as V4's did.
- **Why V4.1 dropped the Hadamard transform.** V4's code applies it before rounding index queries and keys, and V4.1's doesn't. Neither report mentions it.

## Next

Part II ends here. Smaller entries, fewer entries, fewer layers that store and fewer bits take V4.1's cache to 890 bytes per token. That's about a quarter of V4-Flash's 3,514. [Chapter 12](12-experts.md) turns to the rest of the network. It starts with the experts, whose weights make up most of the model and are stored in FP4.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.4.2, §2.4.4, §3.1.3, Figures 1 and 2 | The FP4 stores, the bound on their numbers, the window in FP8, QAT, the 890 bytes | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1, §5.2.1 | QAT for experts and the indexer, the straight-through estimator, FP4 speed | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §3.3 | Training in FP8 | `deepseek2024v3` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Settings, the rounding code, the checkpoint's formats | `deepseek2026v41flash1214` |
| [V4-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4's blocks, groups and Hadamard transform | `deepseek2026v4flash` |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2 | `micikevicius2022fp8` |
| [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) | MX groups and scales, E8M0, rounding and transposing | `rouhani2023mx` |
| [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | E2M1's values, and NVFP4's two scales | `nvidia2025nvfp4` |
| [Jacob et al., integer-only inference](https://arxiv.org/abs/1712.05877) | Quantisation-aware training | `jacob2017qat` |
| [NVIDIA Nemotron 3](https://arxiv.org/abs/2512.20856) | Pre-training in NVFP4 | `nvidia2025nemotron3` |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | The byte layouts of stored and window entries | `deepseek2025flashmla` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | The stores' format in DeepSeek's engine | `deepseek2026deepinfer` |
| [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | The three uses of FP4 in DeepSeek's service | `deepseek2026deployqa` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | QAT in Miles, and keeping roundings when merging kernels | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | The FP4 cache, 45% smaller than FP8 | `vllm2026v41` |
