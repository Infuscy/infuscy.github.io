# 5. The machine

*Part I, Foundations. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

DeepSeek-V4.1-Flash-1214 is 510 GB of numbers, and each token it writes must pass through about 16 billion of them. The arithmetic is fast: a datacenter GPU can do nearly a thousand trillion operations a second. Fetching the numbers from memory is slower, and the gap between the two shapes the design of the model and of the service that runs it. This chapter explains the machine: what a GPU is good at, how its memory is arranged, why reading a prompt and writing an answer run into different limits, what the number formats from FP32 to FP4 trade, and how to put a time or a size on a step before running it.

**Can you answer these three questions?** If you can, skip this chapter.

1. For one request writing one token, does arithmetic or memory bandwidth set the pace, and what changes when a whole prompt is read at once?
2. A dense model has 16 billion parameters in BF16. On an H100 SXM with 3.35 TB/s of memory bandwidth and 9.89 × 10¹⁴ BF16 FLOP/s, what is the least time to read its weights for one token, and how long would the arithmetic take?
3. What do BF16, FP8 E4M3 and FP4 E2M1 spend their bits on, and why does FP4 need a scale shared by a group of values?

If you cannot answer one, read on. The chapter uses the Transformer layer and the KV cache from [chapter 4](04-the-transformer.md) and the idea of a parameter from [chapter 2](02-networks-that-learn.md), and recalls each term where it first matters.

## The problem

An agent has finished a long turn in a codebase. The service has read a 200,000-token conversation: source files, test output and earlier attempts. Now it writes the next token. It does not read the conversation again. It keeps a record of each token seen so far, the **KV cache**, and runs the new token through the model's active weights. For DeepSeek-V4.1-Flash-1214 the report puts those at about 16 billion parameters for a token written and about 8 billion for a token read ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)).

A single arithmetic step on these numbers is a **floating-point operation**, or FLOP; a multiply followed by an add counts two. At 16 billion parameters, each used in one multiply and one add, the token needs about 32 billion FLOPs. An H100 SXM, a datacenter GPU introduced in 2022, performs 9.89 × 10¹⁴ BF16 FLOPs a second at peak. Dividing one number by the other gives 3.2 × 10⁻⁵ seconds, about 0.032 ms (calculated). A service that ran at that pace would write 30,000 tokens a second for one request.

It does not. The arithmetic cannot begin until the weights arrive. A modern GPU keeps its weights in **high-bandwidth memory**, or HBM, the fast memory beside the processor. Its **bandwidth**, the number of bytes it can deliver each second, is 3.35 TB/s on the H100 SXM, or 3.35 × 10¹² bytes a second. If the 16 billion parameters were BF16 numbers of 2 bytes each, they would occupy 32 GB, and reading them once would take 32 × 10⁹ ÷ (3.35 × 10¹²) = 9.55 ms (calculated). That is 295 times longer than the arithmetic. The input is ready long after the arithmetic units have finished and gone idle.

The whole model makes the point louder. Its 763.2 billion parameters occupy 510.3 GB of tensor data, an average of 5.35 bits each ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); [chapter 16](16-the-whole-model.md)). Reading all 510 GB once at the H100's bandwidth would take 152 ms (calculated), even though the arithmetic for a single token is 32 billion FLOPs. The model does not fit in one H100's 80 GB of HBM, and the active part must be fetched again for every token and every request. The gap between faster arithmetic and slower memory is the **memory wall**. The question is which resource runs out first, and how to tell before running anything.

## How it works

Figure 5.1 is the ladder under everything that follows: where numbers live on a GPU and its neighbours, how much room each place has, how quickly it gives bytes back, and how far it sits from the arithmetic.

![Figure 5.1. A five-rung memory ladder for representative datacenter hardware, top to bottom, with an arrow from closer to the arithmetic to further, larger and slower. Each rung gives a level, a capacity bar on a log scale from 1 MB to 1 PB, a bandwidth and a rounded latency. On-chip registers, L1/shared memory and L2: 256 KB of registers and a 256 KB L1/shared pool per SM, about 120 MB across an H100 with its 50 MB L2, L2 measured near 5.5 TB/s, clock-scale latency. HBM: 80 GB and 3.35 TB/s on an H100 (2022), 141 GB and 4.8 TB/s on an H200, 192 GB and 8 TB/s on a B200 (2024), latency about 100 ns. Host DRAM: about 450 GiB in an example server beside 128 GiB of HBM; about 1 TB/s of node memory bandwidth would feed 160 PCIe 5.0 lanes; latency about 100 ns plus a PCIe crossing. SSD: DeepSeek's recommended KV-store server has 20 × 30.73 TB drives and at least 40 GB/s read, with latency of tens of microseconds or more. Network: no storage; 50 GB/s per 400 Gbit/s InfiniBand NIC, 450 GB/s each way per H100 NVLink, 400 GB/s of node egress, microseconds per hop.](figures/05-1-memory-ladder.svg)

*Figure 5.1. The memory ladder: five rungs from on-chip SRAM to the network, with representative sizes, bandwidths and latencies.*

### The memory ladder

A computer's memory is a hierarchy, not one store: fast memory is small and close to the arithmetic, and large memory is slow and far from it. Figure 5.1 arranges the rungs.

At the top are the on-chip stores. Each of an H100's 132 streaming multiprocessors has 256 KB of registers and a 256 KB L1 cache/shared-memory pool; up to 228 KB of the pool can serve as shared memory, a programmable cache called **SRAM**. Registers and the pool each total about 33 MiB across the chip. A 50 MB L2 cache is shared by all the SMs, and its bandwidth has been measured at about 5.5 TB/s, greater than HBM's 3.35 TB/s ([How to Scale Your Model, Part 12](https://jax-ml.github.io/scaling-book/gpus/)). These are the stores a kernel keeps its tile in before multiplying; their small size is why matrix multiplication is cut into tiles and loaded in pieces.

HBM is the GPU's main memory: the weights, the caches of requests in flight and intermediate values. The representative parts in Figure 5.1 have 80 GB and 3.35 TB/s on an H100, 141 GB and 4.8 TB/s on an H200, and 192 GB and 8 TB/s on a B200 ([How to Scale Your Model, Part 12](https://jax-ml.github.io/scaling-book/gpus/); [Inference Engineering, §3.2](https://www.baseten.co/inference-engineering/book/03-hardware/gpu-architecture-generations/)). Every compute unit reaches it through the same interface, whose bandwidth caps every layer that reloads weights or activations.

Host DRAM is ordinary server memory: larger and much slower. The scaling book's example of an eight-accelerator server has 128 GiB of HBM and about 450 GiB of host DRAM, and calls host memory "much slower than HBM", too slow for a decode step but useful for keeping a cache between requests ([Part 7](https://jax-ml.github.io/scaling-book/inference/)). DeepSeek's V3 hardware paper estimates that feeding 160 lanes of PCIe 5.0, the usual host-to-GPU link, would demand over 640 GB/s per node and about 1 TB/s of node memory bandwidth ([Insights into DeepSeek-V3, §6.2](https://arxiv.org/html/2505.09343v2#S6.SS2)). Host memory is where a service parks data that need not arrive this microsecond.

SSDs and the network are the outer rungs. DeepSeek's deployment notes recommend a KV-store server with 20 × 30.73 TB of SSDs, at least 40 GB/s of read and 5 GB/s of write throughput; the 3FS cluster holds about 100 PiB for the persistent cache ([deployment Q&A, server sizing](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L99-L101), [capacity](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L187)). The network moves data between machines and GPUs. On an H100 node, NVLink carries about 450 GB/s in each direction per GPU, and eight 400 Gbit/s InfiniBand cards carry 50 GB/s each, about 400 GB/s of node egress ([How to Scale Your Model, Part 12](https://jax-ml.github.io/scaling-book/gpus/); [Insights into DeepSeek-V3, §4.1](https://arxiv.org/html/2505.09343v2#S4.SS1)). Vendors often quote the sum of both directions: the 900 GB/s NVLink figure is 450 GB/s each way, and Blackwell's 1,800 GB/s is 900 GB/s each way ([Inference Engineering, §3.3](https://www.baseten.co/inference-engineering/book/03-hardware/instances/)).

The details depend on the part and what is counted. DeepSeek does not name the GPUs its own service uses, so the specifications here are representatives from outside sources, not a description of its deployment. Two rules survive: moving down the ladder makes capacity larger and access slower by orders of magnitude, and the right home for data depends on how often it is read and how long it must live. Both return when the chapter turns to the KV cache.

### What a GPU is good at

A central processing unit, or CPU, is built to finish one stream of instructions quickly: a few powerful cores, large caches, branch prediction and out-of-order execution. A graphics processing unit, or GPU, is built for the other job: to apply the same simple operation to thousands of independent pieces of data. Inference Engineering calls GPUs "throughput machines" and CPUs better at "complex sequential execution" ([§3.1](https://www.baseten.co/inference-engineering/book/03-hardware/gpu-architecture/)). A Transformer is mostly matrix multiplication, which is exactly the many-identical-operations shape a GPU rewards.

Inside a GPU are many **streaming multiprocessors**, or SMs: 132 on an H100 and 148 on a B200 ([How to Scale Your Model, Part 12](https://jax-ml.github.io/scaling-book/gpus/)). Each SM has three kinds of arithmetic unit. **CUDA cores** do scalar and vector arithmetic. **Tensor Cores** do the matrix multiply-and-accumulate that the Transformer mostly needs. Special function units handle operations such as the exponentials inside softmax ([Inference Engineering, §3.1](https://www.baseten.co/inference-engineering/book/03-hardware/gpu-architecture/)). The Tensor Cores dominate: an H100 can do about 990 trillion BF16 FLOPs a second through them, compared with about 66 trillion FP32 FLOPs through its vector cores, about 15 to one. Some sources quote 33.5 trillion for the vector cores by counting each fused multiply-add once; NVIDIA counts it as two FLOPs ([How to Scale Your Model, Part 12](https://jax-ml.github.io/scaling-book/gpus/)).

A GPU is therefore not simply a faster CPU. It wins by doing the same operation in bulk, and it pays for that with a need for bulk work. When one token arrives, each weight matrix does a matrix-vector product: one use of every weight and a single column of arithmetic. When a thousand tokens arrive together, the same weight is used a thousand times. The Tensor Cores are fed in both cases; only in the second is there enough arithmetic to occupy them.

The CPU still matters. It tokenises text, prepares the next batch, launches the GPU's kernels and moves data across the host link. The V3 hardware paper notes that latency-sensitive kernel launches and network processing need CPUs with base frequencies above 4 GHz and enough cores per GPU ([§6.2](https://arxiv.org/html/2505.09343v2#S6.SS2)). The CPU is the conductor; it does not play the notes.

### Bytes, FLOPs and the ridge point

A FLOP is an amount of arithmetic; FLOP/s is a rate. This book uses decimal units: 1 GB is 10⁹ bytes and 1 TB/s is 10¹² bytes a second. Where a source uses binary units, the chapter says GiB or MiB and means powers of 1,024.

Specification sheets compound the confusion. They often quote a rate with 2:4 structured sparsity, which doubles the dense rate by skipping half the values; inference on dense weights gets no discount. The H100's 1.979 × 10¹⁵ BF16 FLOP/s is its sparse rate; 9.89 × 10¹⁴ is dense ([How to Scale Your Model, Part 1](https://jax-ml.github.io/scaling-book/roofline/); [Inference Engineering, §3.1](https://www.baseten.co/inference-engineering/book/03-hardware/gpu-architecture/)). They also quote peaks that ordinary kernels do not reach: the scaling book estimates H100s and B200s typically achieve 80% to 85% of claimed peak ([Part 1](https://jax-ml.github.io/scaling-book/roofline/)). Peak is a ceiling, not a forecast.

| GPU | Introduced | HBM | HBM bandwidth | BF16 dense | FP8 dense | FP4 dense | BF16 ridge |
|---|---|---:|---:|---:|---:|---:|---:|
| H100 SXM | 2022 | 80 GB | 3.35 TB/s | 9.89 × 10¹⁴ FLOP/s | 1.98 × 10¹⁵ FLOP/s | none | 295 FLOPs/byte |
| H200 | 2023 | 141 GB | 4.8 TB/s | 9.89 × 10¹⁴ FLOP/s | 1.98 × 10¹⁵ FLOP/s | none | 206 FLOPs/byte |
| B200 | 2024 | 192 GB | 8.0 TB/s | 2.25 × 10¹⁵ FLOP/s | 4.50 × 10¹⁵ FLOP/s | 9.0 × 10¹⁵ FLOP/s | 281 FLOPs/byte |

*From [How to Scale Your Model, Part 12](https://jax-ml.github.io/scaling-book/gpus/) for the specifications. H100 and B200 dates are from [Inference Engineering, §3.2](https://www.baseten.co/inference-engineering/book/03-hardware/gpu-architecture-generations/); 2023 is the H200's announcement year. Dense means without sparsity. The H100 BF16 figure is 9.89 × 10¹⁴ in [Part 1](https://jax-ml.github.io/scaling-book/roofline/) and rounds to 9.9 × 10¹⁴ in Part 12. Ridges are calculated: dense BF16 FLOP/s ÷ HBM bandwidth. Vendor figures vary with the SKU and clock.*

Divide peak FLOP/s by bandwidth: 9.89 × 10¹⁴ ÷ (3.35 × 10¹²) = 295 FLOPs per byte on the H100. This is the **ridge point**, the ratio of arithmetic to bytes at which a machine is equally limited by both. An algorithm doing fewer than 295 FLOPs per byte fetched is held back by the byte rate. The 295 matches the critical batch size the scaling book derives for a BF16 matrix multiplication on an H100 ([Part 1](https://jax-ml.github.io/scaling-book/roofline/)). A lower-precision Tensor Core raises the ceiling: the H100's FP8 rate of 1.98 × 10¹⁵ FLOP/s doubles the ridge to 590 FLOPs per byte. B200's BF16 ridge is 2.25 × 10¹⁵ ÷ (8.0 × 10¹²) = 281 FLOPs per byte. The machine changed; the ridge stayed in the same neighbourhood.

### Arithmetic intensity and the roofline

The other half belongs to the algorithm. Its **arithmetic intensity** is the FLOPs it performs divided by the bytes it reads from or writes to memory. A BF16 dot product of length *N* does 2*N* − 1 FLOPs for 4*N* + 2 bytes: about 0.5 FLOP per byte ([How to Scale Your Model, Part 1](https://jax-ml.github.io/scaling-book/roofline/)). Decode attention has that shape, and 0.5 is far below 295.

A matrix multiplication sits at the other end because each loaded number is reused. Multiply a batch of *B* token vectors *X* of shape *B* × *D* by a weight matrix *W* of shape *D* × *F*, in BF16. The arithmetic is 2*BDF* FLOPs; the bytes are 2(*BD* + *DF* + *BF*) for activations, weights and output. When *B* is much smaller than *D* and *F*, the weights dominate and the intensity is about *B* FLOPs per byte ([How to Scale Your Model, Part 1](https://jax-ml.github.io/scaling-book/roofline/)). At 64 tokens, about 64; at 1,024 tokens, about 1,024. Only the second passes the H100's ridge. The batch counts tokens, not conversations: 64 sequences of 1,000 tokens make a token batch of 64,000 and an intensity in the thousands.

Figure 5.2 draws the comparison as a **roofline**. On a log-log plot of attainable FLOP/s against intensity, the memory limit is a diagonal line, bandwidth times intensity, and the compute limit is a horizontal line, peak FLOP/s. The lower of the two is the ceiling. Left of the ridge the diagonal wins and the algorithm is memory-bandwidth-bound; right of it the flat line wins and it is compute-bound.

![Figure 5.2. A log-log roofline chart for one H100 SXM, from 989 TFLOP/s of dense BF16 arithmetic and 3.35 TB/s of HBM bandwidth. The horizontal axis is arithmetic intensity in FLOPs per byte, 0.1 to 10,000; the vertical axis is attainable throughput in TFLOP/s, 0.1 to 2,000. The blue BF16 roof rises with the bandwidth line to 989 TFLOP/s at 295 FLOPs per byte, then runs flat. An orange dashed FP8 roof does the same to 590 FLOPs per byte and 1,978 TFLOP/s. The area left of the BF16 ridge is shaded pale blue, memory-bandwidth-bound; right is pale green, compute-bound. Three blue dots on the BF16 roof mark batch 1 at intensity 1 (3.35 TFLOP/s), a 64-token matrix at 64 FLOPs per byte (214 TFLOP/s), and a 1,024-token prefill matrix at 1,024 FLOPs per byte (989 TFLOP/s). A footer gives the source and B200's BF16 ridge of 281.](figures/05-2-roofline.svg)

*Figure 5.2. The H100's roofline in BF16 and FP8, with three points on the BF16 roof: a single token, a 64-token batch and a 1,024-token batch.*

A roofline is an upper bound, not a measurement. It assumes peak bandwidth for exactly the bytes listed, peak arithmetic and complete overlap. Real kernels fall short because they reload tiles, wait on dependencies or leave SMs idle. The roofline's use is to show which ceiling an algorithm is near, and therefore which number would pay to improve.

Attention has its own curve. For one head with *T* queries and *S* keys of width *D*, the two matrix products *QK*ᵀ and *AV* perform about 4*STD* FLOPs. Reading the queries, keys, values and output at 2 bytes each moves 4*D*(*S* + *T*) bytes, so the arithmetic intensity is about *ST*/(*S* + *T*) ([How to Scale Your Model, Part 7](https://jax-ml.github.io/scaling-book/inference/)). In prefill, *S* = *T* = the prompt length, so the intensity is about *T*/2: a 4,096-token prompt gives about 2,048 FLOPs per byte, well inside the compute-bound region. In decode, *T* = 1 and *S* is the cache length; *S*/(*S* + 1) approaches 1. Decode attention stays near 1 FLOP per byte whatever the context. Each request also has its own cache, so adding requests adds cache bytes as well as arithmetic. Attention during decode is therefore almost always memory-bandwidth-bound; the softmax and causal mask do not change the conclusion.

### Reading a prompt and writing an answer

The two phases of serving fall on opposite sides of the ridge. In **prefill**, the model reads the prompt: all its tokens are known, so they pass through each layer together as a matrix-matrix product with a large token batch. Its arithmetic intensity is high and its time is largely compute-bound; the wait is measured as **time to first token**, or TTFT. In **decode**, the model writes the answer: one token per step per request, each fed back as the next input. A token batch of one makes matrix-vector products with low intensity, and the step is memory-bandwidth-bound; the pace is measured as **time per output token**, or TPOT ([DistServe, §2.1](https://arxiv.org/html/2401.09670v3#S2.SS1); [Inference Engineering, §2.4](https://www.baseten.co/inference-engineering/book/02-models/calculating-inference-bottlenecks/)).

The asymmetry has a price tag. A dense 16-billion-parameter BF16 model, the size of V4.1's written-token count if every parameter were active and stored in 16 bits, is 32 GB of weights. At 3.35 TB/s that is 9.55 ms to read once for one token; its 32 billion FLOPs take 0.032 ms. Prefill of 4,096 tokens by a dense 8-billion-parameter BF16 model, the size of V4.1's read-token count in the same toy, does 2 × 8 × 10⁹ × 4,096 = 6.55 × 10¹³ FLOPs. At 9.89 × 10¹⁴ FLOP/s that is 66 ms, against 4.8 ms to read its 16 GB of weights once (calculated). The readiness of the arithmetic has flipped: the prompt is compute-bound. Even at a few hundred tokens, the scaling book finds dense prefill normally compute-bound, with decode the phase that struggles to fill the units ([Part 7](https://jax-ml.github.io/scaling-book/inference/)).

For a decode step at small batch, the scaling book gives a lower bound on the time: weight bytes read plus KV cache bytes read, divided by memory bandwidth ([Part 7](https://jax-ml.github.io/scaling-book/inference/)). The weights are the same for every request; the cache belongs to each request. With no batching the weights dominate. The cache becomes a larger term as context grows, as concurrent requests grow, or as weights shrink. Prefill reads no existing cache for its new tokens, only writes new entries.

V4.1's architecture moves both terms. Its 40 layers are split into 20 encoder and 20 decoder layers; most prompt tokens stop after layer 20, which the report says nearly halves prefill computation and is why about 8 billion parameters are active per token read versus 16 billion per token written ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1); [chapter 9](09-reading-with-half-the-network.md)). Its cache takes 890 bytes per token, a quarter of V4-Flash's, so a million-token session holds 933 MB in HBM ([V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1); [chapter 11](11-fewer-bits.md)). The report's Figure 2 shows that extending context 256-fold, from 4K to 1M, adds only a quarter to single-token decode FLOPs once FP8 and FP4 operations are weighted by cost ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)). The cache still grows linearly, and every extra byte read has a bandwidth price.

### Batching, latency and throughput

A serving GPU has two measures of success. **Latency** is the wait of one request: its time to first token and then its time per output token. **Throughput** is the number of tokens the whole machine produces per second, summed over every request. An offline evaluation may care only about throughput; a person waiting for an answer notices latency.

Batching turns the machine's weakness into its strength. If *B* requests each contribute one token, the same weight read supplies all *B* tokens. The weight bytes stay roughly the same while the FLOPs grow *B*-fold, so the arithmetic intensity of the decode matrix rises from about 1 towards *B*. Throughput rises almost for free until the token batch crosses the ridge; after that, the arithmetic units are full and more tokens add time in proportion. The scaling book's worked example makes the trade concrete: a 30-billion-parameter dense model in int8 on a 16-chip TPU v5e slice, with an 8,192-token context and 100 kB/token caches, has a lower bound of 2.5 ms for a 4-token decode step and 21 ms for a 256-token step. The bigger step does 64 times the work in about 8 times the time, and delivers about 7.8 times the tokens a second from the source's unrounded lower bounds (printed values give 7.6) (calculated). Per-request latency worsened; service throughput improved ([How to Scale Your Model, Part 7](https://jax-ml.github.io/scaling-book/inference/)).

Two qualifications keep the picture honest. First, memory capacity bounds the batch. Each active request holds a KV cache in HBM; at 890 bytes per token, a million-token request takes 933 MB, so an 80 GB H100 can hold only a limited number beside the weights. The report's cache compression is what makes large batches of long requests possible. Second, a sparse mixture-of-experts layer splits its token batch across experts. V4.1 sends each token to 6 of 384 routed experts in each layer ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1); [chapter 12](12-experts.md)). The critical batch of about 295 tokens applies to one weight matrix, not to the server's whole batch: an expert that sees 32 tokens from a batch of 2,048 is still memory-bound. That is why serving systems use wide expert parallelism for decode ([chapter 26](26-running-the-model.md)).

Serving software also fills the gaps between requests. **Continuous batching** lets a request join the batch after the current step and a finished request leave, rather than waiting for a fixed batch to drain ([PagedAttention, §2.3](https://arxiv.org/html/2309.06180v1#S2.SS3)). Prefill and decode interfere when they share a batch: a long prompt delays every decoding request, and continuous decoding stalls prefill's arithmetic. Disaggregating them, running prefill and decode on separate pools, is a common response ([DistServe, §1](https://arxiv.org/html/2401.09670v3#S1)). All of it rests on the same roofline: prefill has many tokens and few bytes, decode few tokens and many bytes.

### From 32 bits down to 4

A floating-point number has a sign bit, an exponent field and a fraction field. For a normal value with *e* exponent bits, *f* fraction bits and bias *b*, it is (−1)^sign × (1 + fraction ÷ 2^f) × 2^(exponent − b). The leading 1 is implicit, so the format has *f* + 1 bits of precision. A smaller exponent means narrower range; a smaller fraction means coarser steps. [Appendix C](../appendices/C-number-formats.md#how-a-floating-point-format-is-laid-out) gives the full tables.

FP32, with 1 sign, 8 exponent and 23 fraction bits, has 24 bits of precision, a range to about 3.4 × 10³⁸, and 4 bytes. BF16 keeps 8 exponent bits and cuts the fraction to 7: 8 bits of precision, the same range, 2 bytes. FP16 has 5 exponent and 10 fraction bits: 11 bits of precision, a largest finite value of 65,504, 2 bytes. FP8 E4M3, with 4 and 3, holds at most 448 and has 4 bits of precision; E5M2, with 5 and 2, holds at most 57,344 and has 3 ([FP8 Formats for Deep Learning, §3](https://arxiv.org/html/2209.05433v2#S3)). FP4 E2M1 has 2 exponent bits, 1 fraction bit and 2 bits of precision; its 16 codes run from −6 to 6, with steps that double as values grow ([Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). Figure 5.3 draws the layouts and codes; [appendix C](../appendices/C-number-formats.md#the-formats-used-or-compared-here) lists the ranges.

![Figure 5.3. Three stacked panels on number formats. The top panel rows of one-bit boxes show FP32 (1 sign, 8 exponent, 23 fraction; 24 bits of precision; largest 3.4 × 10³⁸), BF16 (1, 8, 7; 8 bits; largest 3.4 × 10³⁸), FP16 (1, 5, 10; 11 bits; largest 65,504), FP8 E4M3 (1, 4, 3; 4 bits; largest 448) and FP4 E2M1 (1, 2, 1; 2 bits; largest 6). Sign boxes are orange, exponent boxes blue and fraction boxes green. The middle panel plots the eight non-negative FP4 codes on a line from 0 to 6: 0, 0.5, 1, 1.5, 2, 3, 4 and 6, with steps of 0.5 up to 2 and then 1, 1 and 2. The bottom panel shows 16 four-bit codes, each labelled q, sharing one byte labelled s, an E4M3 scale; decoded values are s × q. A line below works one V4.1 main KV entry: 512 codes = 32 groups, 256 B of codes plus 32 B of scales = 288 B.](figures/05-3-formats-and-scales.svg)

*Figure 5.3. Bits, FP4 codes and a shared scale: how FP32, BF16, FP16, FP8 and FP4 trade range for precision.*

V4.1 uses the wider formats for small, sensitive tensors: FP32 for mHC's fixed parameters, attention sinks and gate biases, and BF16 for normalisation weights and the rest. Most dense matrices are FP8, and the routed experts are FP4. The short sliding windows stay in FP8 and the main KV entry is FP4; the report calls the drop in quality from the FP4 cache marginal, while the window is more sensitive ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4); [chapter 11](11-fewer-bits.md)). A parameter takes 4 bytes in FP32, 2 in BF16 or FP16, 1 in FP8 and half a byte in FP4, before scales.

FP4 needs help with range. Its non-zero codes run only from 0.5 to 6, so a weight of 0.003 has no 4-bit code. The fix is a **scale**, a multiplier shared by a group of neighbours: each value is stored as a code *q* and decoded as *s* × *q*. In V4.1's main cache, 16 values share one E4M3 scale; 512 values make 32 groups, or 256 bytes of codes and 32 bytes of scales. The largest possible value is the largest code times the largest scale, 6 × 448 = 2,688, far above the cache's values ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4); [appendix C](../appendices/C-number-formats.md#shared-scales)). The OCP MX formats use one power-of-two E8M0 scale per 32 values; NVFP4 uses an E4M3 scale per 16 plus one FP32 scale for the tensor. V4.1's cache takes the 16-value grouping of NVFP4 without the global scale. Appendix C's [table of scales](../appendices/C-number-formats.md#which-scale-each-part-uses) lists the scale for each part of the model.

Formats buy speed in two places. Fewer bits mean fewer bytes, so the same bandwidth delivers more parameters a second and more fit in HBM. Lower precision also means a higher Tensor Core rate: the H100's FP8 rate is twice its BF16 rate, and the B200's FP4 rate is four times its BF16 rate. The gain is not a clean doubling: scales add bytes and take arithmetic to apply. Inference Engineering reports that moving down one precision step generally yields 30% to 50% better performance rather than 100% ([§5.1](https://www.baseten.co/inference-engineering/book/05-techniques/quantization/)). V4.1's FP4 main cache is a storage and bandwidth saving above all: its values are dequantised before attention rather than multiplied in FP4 ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)). The roofline moves with the format: FP8 doubles the ridge, but if both the arithmetic and the weights drop to half their bytes, the critical batch is roughly unchanged.

### The memory wall

The ladder is not a fixed backdrop. The V3 hardware paper reports that model memory demands have grown by more than 1,000% a year while high-speed memory capacity, HBM included, has grown by less than 50% a year ([Insights into DeepSeek-V3, §2.1](https://arxiv.org/html/2505.09343v2#S2.SS1)).

The effect is sharpest in decode. A matrix-matrix product in prefill is a **GEMM**, general matrix multiplication; one token's decode turns the same layer into a **GEMV**, a matrix-vector product. The paper describes the result: "the computation shifts from GEMM to GEMV, which has a much lower compute-to-memory ratio. With modern hardware offering hundreds of TFLOPS, GEMV quickly becomes limited by memory bandwidth" ([§2.1.2](https://arxiv.org/html/2505.09343v2#S2.SS1.SSS2)). DeepSeek's models respond in the language of this chapter. Multi-head latent attention compresses the KV cache, FP8 halves the bytes of many weights, and sparse experts keep the active count small: V3 had 671 billion parameters but about 37 billion active per token ([§2.2](https://arxiv.org/html/2505.09343v2#S2.SS2)). V4.1's backbone has 552 billion parameters, Engram another 196 billion, and about 8 or 16 billion active; its global cache is 890 bytes per token and its persistent cache about an eighth of V4-Flash's ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). The cache has been cut 437-fold from V1, but the gap between arithmetic and memory has not gone away.

The ladder also appears inside a single service. V4.1 keeps the live global KV in HBM at 890 bytes per token; the short sliding-window states in a pool from 10% of host DRAM, with a lifetime of minutes; and the persistent global KV on SSD in a 3FS cluster, with a promised lifetime of at least 72 hours. Caches travel between prefill and decode machines over the network ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1); [chapter 27](27-keeping-the-cache-for-days.md)). Each home matches the speed of a rung to the lifetime and reuse of the data. Putting everything in HBM would run out of room or money; trusting SSDs for live decode would be too slow.

### Estimating on paper

The arithmetic of the roofline is simple enough to do in the margin. Count the bytes that must move, count the FLOPs, and divide each by the rate of the resource that must move it. The larger time is a lower bound on the step, approached when the two overlap. If a weight sits on a slower rung, use that rung's bandwidth.

The same counts as formulas, where *B* is the number of tokens in a batch, *D* inputs and *F* outputs describe a weight matrix, and the factor 2 is one FLOP for a multiply and one for an add:

```text
T_math   = FLOPs ÷ (FLOPs per second)
T_memory = bytes ÷ (bytes per second)
T_step  ≥ max(T_math, T_memory)                  with perfect overlap

intensity = FLOPs ÷ bytes
ridge     = (FLOPs per second) ÷ (bytes per second)

a BF16 matrix multiplication  X[B, D] × W[D, F] → Y[B, F]
  FLOPs = 2·B·D·F
  bytes = 2·(B·D + D·F + B·F)
  intensity = B·D·F ÷ (B·D + D·F + B·F)  ≈ B   when B ≪ D, F

decode at small batch, with a cache:
  T_memory ≈ (weight bytes + batch × cache bytes per token) ÷ bandwidth
  T_math   ≈ 2 × batch × active parameters ÷ (FLOPs per second)
```

The block leaves out attention's growing FLOPs, writes of activations and outputs, kernel start-up, imperfect overlap and the extra traffic of a model split across chips. "Small batch" matters because the cache term becomes comparable to the weights when the batch is large or the context is long. Every weight is assumed read once.

A worked scale for V4.1: it writes a token with about 16 billion active parameters. At the checkpoint's average storage of 5.35 bits, they would take 16 × 10⁹ × 5.35 ÷ 8 = 10.7 GB (calculated). At the H100's 3.35 TB/s that reads in 3.2 ms; at the B200's 8 TB/s, in 1.34 ms. This is an order-of-magnitude check, not the real figure: the average mixes 4-bit experts, 8-bit matrices and 16- or 32-bit leftovers, the active subset may differ, and Engram's rows are read from host memory. [Chapter 16](16-the-whole-model.md) counts the actual active parameters, and [chapter 26](26-running-the-model.md) gives measured serving times.

DeepSeek's hardware paper shows how a paper estimate can steer a design. For V3's decode, with each device holding one expert and about 32 tokens a step, the two all-to-all communications over a 400 Gbit/s InfiniBand link take 120.96 µs. Under dual micro-batch overlap the paper counts two a layer: 61 × 2 × 120.96 µs = 14.76 ms per output token, about 67 tokens a second, as the communication-limited ceiling. With a GB200 NVL72 fabric at 900 GB/s the communication time falls to 6.72 µs, giving 0.82 ms a token, about 1,200 tokens a second ([Insights into DeepSeek-V3, §2.3.2](https://arxiv.org/html/2505.09343v2#S2.SS3.SSS2)). The authors call the second figure "purely theoretical" and say real throughput is significantly lower because GPU efficiency drops at small batches. The estimate is a map of which rung will limit the design next.

## The reader's check

Work out the least time an H100 SXM needs to read a dense model's weights for one token, and compare it with the time for the arithmetic. You need:

- A dense model with 16 billion parameters, each stored in BF16 at 2 bytes. Think of this as V4.1's written-token count in a simpler world where every parameter is active and all are BF16.
- H100 SXM figures: 3.35 TB/s of HBM bandwidth and 9.89 × 10¹⁴ BF16 FLOP/s dense, not the doubled sparse figure.
- Each parameter takes part in one multiply and one add per token, so 2 FLOPs per parameter.
- 1 TB/s = 10¹² bytes a second and 1 ms = 10⁻³ seconds.

Try it before reading on.

| Step | Working | Result |
|---|---|---:|
| Weight bytes | 16 × 10⁹ × 2 | 32 × 10⁹ bytes (32 GB) |
| Arithmetic for one token | 16 × 10⁹ × 2 | 32 × 10⁹ FLOPs (32 GFLOPs) |
| Time to read the weights | 32 × 10⁹ ÷ (3.35 × 10¹²) | 9.55 × 10⁻³ s (9.55 ms) |
| Time for the arithmetic | 32 × 10⁹ ÷ (9.89 × 10¹⁴) | 3.24 × 10⁻⁵ s (0.032 ms) |
| **Least time per token** | **max(9.55, 0.032)** | **9.55 ms, at most about 105 tokens/s** |

*Calculated from the H100 SXM figures in the bullets above, with 1 TB/s = 10¹² bytes a second and 1 ms = 10⁻³ seconds. Times are rounded.*

The answer is a floor, not a forecast. It assumes one full pass over the weights, at full bandwidth, perfect overlap and no reads of the KV cache, activations or outputs. Under those assumptions a single request could write at most 1 ÷ 0.00955 = 104.7 tokens a second. The arithmetic finishes about 295 times sooner (9.55 ÷ 0.0324). That factor is the H100's ridge point divided by the algorithm's intensity: 295 FLOPs per byte for the machine, about 1 FLOP per byte for the batch-one matrix-vector product (2 FLOPs for each 2-byte weight). Memory dominates by exactly that ratio, which is why decode at small batch is memory-bound. A newer B200, at 8 TB/s and 2.25 × 10¹⁵ BF16 FLOP/s, would take 4.0 ms for the same weight pass. Real decode reads a cache and falls short of peak; the floor is what remains true whatever the kernel.

**A second check.** How large is V4.1's global KV cache at its full context, and how long would one end-to-end pass over it take? The report gives 890 bytes per token and a context of 1,048,576 tokens ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)). The product is 890 × 1,048,576 = 933,232,640 bytes. That is 933 MB in decimal units, or exactly 890 MiB, since 890 × 2²⁰ = 933,232,640. At 3.35 TB/s the read takes 933,232,640 ÷ (3.35 × 10¹²) = 0.000279 s, or 0.279 ms. At the 40 GB/s read rate DeepSeek recommends for a KV-store server, the same bytes take 23.3 ms, 84 times longer ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L101)). A decode step does not read every byte of the cache; [chapter 10](10-fewer-layers-that-store.md) shows which entries are selected. The second check is the bandwidth-time rule again: time = bytes ÷ bandwidth, with the rung chosen by where the bytes live.

## What this chapter leaves out

- **Real kernels and their overheads.** The bounds assume peak bandwidth, peak arithmetic and perfect overlap. Real kernels tile their work, reload some data, launch many operations and wait on dependencies; [chapter 19](19-kernels.md) opens them, and [chapter 26](26-running-the-model.md) gives measured serving times.
- **A model split over many GPUs.** The ladder treats one accelerator. Splitting weights and caches across GPUs adds collective communication, partly overlapped with arithmetic; [chapter 6](06-training-on-many-machines.md) introduces the ways to split, and [chapter 20](20-splitting-the-model-across-gpus.md) gives DeepSeek's arrangement. The bounds here describe one rung of that larger machine.
- **A mixture of experts, in full.** The batch-size rule is stated for one dense matrix. In V4.1, six of 384 routed experts per layer see each token, so a batch is divided among many weight matrices and each expert's batch is smaller than the nominal batch. [Chapter 12](12-experts.md) explains routing; [chapter 26](26-running-the-model.md) shows why decode uses wide expert parallelism.
- **Training and optimiser state.** Only inference is estimated: one forward pass, 2 FLOPs per parameter per token. Training adds a backward pass and an optimiser state, roughly three times the FLOPs and much more memory ([chapter 18](18-optimisers.md); [chapter 21](21-the-pre-training-run.md)).
- **DeepSeek's production hardware.** Neither the V4.1 report nor the 1214 files name the GPUs, memory sizes or achieved bandwidth of its serving system. The deployment notes describe pool sizes and parallelism but not the GPU model; every device specification in this chapter is an outside representative. [Chapter 26](26-running-the-model.md) records what the deployment notes do say.

## Next

One GPU holds tens of gigabytes and reads them at a few terabytes a second. A model with a 552-billion-parameter backbone, 196 billion Engram parameters and long caches does not stay within those limits, and training adds gradients and optimiser state to the same bill. [Chapter 6](06-training-on-many-machines.md) turns to the many-GPU machine: five ways to split a model, and what each split costs in communication.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.1, §2.4.4, §3.2.1, Figure 1, Figure 2 | Active parameters, cache tiers, FP4 format, decode FLOPs with context | `deepseek2026v41` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), `config.json`, weight files | Checkpoint formats and 510 GB of weight data | `deepseek2026v41flash1214` |
| [Insights into DeepSeek-V3](https://arxiv.org/abs/2505.09343), §2.1, §2.2, §2.3.2, §4.1, §6.2, §6.6 | Memory wall, GEMV, the V3 decode estimate, NVLink and PCIe, CPU limits | `zhao2025insights` |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book), Parts 1, 7, 12 | Rooflines, arithmetic intensity, inference bounds, GPU memory hierarchy and specs | `austin2025scaling` |
| [Inference Engineering](https://www.baseten.co/inference-engineering/), §§2.4, 3.1 to 3.3, 5.1 | GPU and CPU comparison, bottlenecks, memory hierarchy, links, number formats | `kiely2026inference` |
| [PagedAttention](https://arxiv.org/abs/2309.06180), §2.3 | Continuous batching and paged KV cache | `kwon2023paged` |
| [DistServe](https://arxiv.org/abs/2401.09670), §1, §2.1 | Prefill and decode bottlenecks, TTFT and TPOT, disaggregation | `zhong2024distserve` |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433), §3 | E4M3 and E5M2 layouts and ranges | `micikevicius2022fp8` |
| [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | E2M1 codes and the per-16 E4M3 scale | `nvidia2025nvfp4` |
| [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md), SSD capacity and read rate | The recommended KV-store server | `deepseek2026deployqa` |
