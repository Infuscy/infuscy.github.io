# 19. Kernels

*Part IV, Pre-training. First draft, 19 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 18](18-optimisers.md) finished the recipe for a training step. That recipe and the model itself run on GPUs as **kernels**. A kernel is a small program that a GPU runs on thousands of threads at once, each on its own share of the data. Written step by step, V4's design would have needed hundreds of small operations ([V4 report, §3.2](https://arxiv.org/html/2606.19348v1#S3.SS2)). DeepSeek merges them instead. So most of V4.1's layers run as 15 kernels during prefill and 11 during decode ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)). This chapter explains how, and why the same input must always give the same bits.

**New to this?** Read [chapter 5](05-the-machine.md) first, for how a GPU is built and what limits its speed.

**Already know how GPU kernels work?** Skip to [Hiding the network behind the arithmetic](#hiding-the-network-behind-the-arithmetic) and [The same bits every time](#the-same-bits-every-time), then go to [the blueprint page](#the-blueprint-page).

## The problem

A GPU is fastest when each of its **streaming multiprocessors**, or SMs, is busy with arithmetic. An H800 has 132 of them ([V3 report, §3.5.1](https://arxiv.org/html/2412.19437v2#S3.SS5.SSS1)). Three things keep them idle, or make them disagree:

- **Small steps.** Each kernel reads its inputs from the GPU's main memory and writes its results back there, and the CPU has to start every one. For a small step, the traffic and the start take longer than the arithmetic.
- **Waiting for the network.** A layer's experts can be spread across GPUs, which is called **expert parallelism** ([chapter 20](20-splitting-the-model-across-gpus.md)). Then each token's numbers travel to the GPUs that hold its 6 experts, and the results travel back. A GPU that waits for them does nothing. Comet's authors found that this traffic can take 47% of a model's running time ([Comet](https://arxiv.org/abs/2502.19811)).
- **Different bits for the same input.** A GPU rounds after every addition, so the order of a sum changes its result. Many kernels pick that order by the size of the batch. The same prompt then gives slightly different numbers, and sometimes different words, depending on what else is being served with it ([He](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)).

V4 answered all three. It merged its kernels, and wrote them in a language made for the job ([V4 report, §3.2](https://arxiv.org/html/2606.19348v1#S3.SS2)). Its expert layer overlaps its traffic with its arithmetic ([§3.1](https://arxiv.org/html/2606.19348v1#S3.SS1)). And its kernels give results that don't depend on the batch ([§3.3](https://arxiv.org/html/2606.19348v1#S3.SS3)). V4.1 adds more merged kernels and names the libraries that hold them ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)).

## How it works

The first three subsections explain what a kernel is, how it multiplies matrices, and a language for writing one. The next three take one problem each: waiting for the network, results that depend on the batch, and choosing the best 512 entries. The last one lists V4.1's kernels.

### What a kernel does

A GPU runs a kernel as a grid of **thread blocks**. Each block is a group of threads that runs on one SM and shares a small, fast **shared memory** there. When a grid has more blocks than the GPU has SMs, the blocks run in rounds called **waves**. Each starts as SMs come free. Data that a kernel doesn't keep in its SMs lives in the GPU's main memory, which is large but much slower to reach.

A kernel that finishes writes its results to main memory, and the next kernel reads them back. **Kernel fusion** merges several steps into one kernel, so the values between them stay in the SMs. [Chapter 13](13-the-residual-stream.md) gave an example. V4's four kernels for mHC move 20 times a token's width through memory, and V4.1's single kernel moves 10.

**DeepGEMM**, DeepSeek's library of CUDA kernels, now has an experimental kernel for V4.1-Flash. It turns each token into its query and its new cache entry in one launch ([test](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/experimental/test_v41_flash.py#L209-L219)). It replaces four kernels:

1. Multiply once, to make both the query's first projection and the entry.
2. Normalise the entry, apply RoPE and write it to the cache.
3. Normalise the query and convert it to FP8.
4. Do the query's second multiplication.

### Tiles: how a kernel multiplies matrices

Most of the arithmetic is matrix multiplication. 1214's code includes simple versions of the kernels it needs, and its FP8 multiplication shows how a kernel splits the work ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L208-L274)). Figure 19.1 follows it through the query's first projection, which turns each token's 5,120 numbers into 1,280.

The output is a row of 1,280 numbers for each token. It's cut into **tiles** of 32 tokens by 128 outputs, and each tile gets its own thread block of 128 threads. A block walks along the 5,120 inputs in 160 steps of 32. At each step, it copies a 32 × 32 piece of the tokens and a 128 × 32 piece of the weights into shared memory. The **tensor cores**, the parts of an SM built for small matrix products, multiply the two pieces into a tile of FP32 numbers.

The block then multiplies that tile by the scales of the step's pieces. There's one for each of the 32 tokens, and one for each of the 4 blocks of 32 × 32 weights ([chapter 11](11-fewer-bits.md)). It adds the result to a second FP32 tile that holds the running sum. Only at the end is the tile rounded to BF16 and written out.

![Figure 19.1. Two matrices of FP8 numbers, the tokens with 5,120 inputs each and the weights with 1,280 rows of 5,120, are cut along the inputs into 160 steps of 32. One thread block computes one tile of the output, 32 tokens by 128 outputs. At each step it copies a 32 × 32 piece of the tokens and a 128 × 32 piece of the weights into shared memory, multiplies them on the tensor cores, scales the product and adds it to a running sum in FP32.](figures/19-1-tiles.svg)

*Figure 19.1. One tile of 1214's FP8 multiplication, for the query's first projection.*

Two details make it fast. The loop is **pipelined**: the copies for the next step run while the tensor cores multiply this one. And a tile of 32 tokens uses each weight it copies 32 times. So the block does 51.2 operations for every byte it reads (calculated). Taller tiles reuse more, which is why a kernel wants many tokens at once.

Decoding gives it few. With 32 tokens, the projection has just 10 tiles, so 122 of an H800's 132 SMs would sit idle (calculated). The usual cure is **split-K**: cut the 5,120 inputs into parts, give each part its own block, and add the parts at the end. [The same bits every time](#the-same-bits-every-time) shows why DeepSeek mostly avoids it.

### TileLang

**TileLang** is a language, written inside Python, for building kernels out of tiles ([TileLang paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html)). The programmer states where each tile lives, how data moves between memories and which loops run in parallel. From partial annotations, TileLang works out the rest of each tile's configuration. It can also suggest configurations that suit the hardware. Its authors write fused attention kernels in under 80 lines of Python. On an NVIDIA H100, they report up to 5 times the speed of Triton, another kernel language.

1214's multiplication is written in TileLang, and reads almost like the description above. There's a grid of blocks, two tiles in shared memory and a pipelined loop over the steps. A call multiplies on the tensor cores, and a loop scales and adds ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L208-L274)).

V4 replaced the vast majority of its small PyTorch operations with merged TileLang kernels. It also used the language to try out attention variants quickly ([V4 report, §3.2](https://arxiv.org/html/2606.19348v1#S3.SS2)). It added three things to TileLang:

- **Cheaper launches.** Checking a call's arguments in Python costs tens or hundreds of microseconds. **Host Codegen** generates that checking code alongside each kernel, which brings it under a microsecond a call.
- **A solver for index arithmetic.** The Z3 solver proves facts about the integer arithmetic that indexes tensors, such as whether an access stays in bounds. That lets the compiler vectorise loops, place barriers and simplify code, for a few seconds more of compiling.
- **Exact arithmetic by default.** Fast approximations of functions such as exp are off unless a kernel asks for them. Operations with a stated IEEE rounding are available. TileLang's rules for rewriting arithmetic follow those of NVCC, NVIDIA's compiler, and layout annotations can pin the order of a sum. So a TileLang kernel can match a hand-written CUDA kernel bit for bit.

**TileKernels** is DeepSeek's library of TileLang kernels, for expert routing, quantisation with SwiGLU merged in, Engram's gate, mHC and RoPE ([TileKernels](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/README.md?plain=1#L13-L17)). Since September 2026, the same Python calls also run on Huawei's Ascend chips ([TileKernels](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/README.md?plain=1#L9)).

### Hiding the network behind the arithmetic

With expert parallelism, an expert layer has four stages ([V4 report, §3.1](https://arxiv.org/html/2606.19348v1#S3.SS1)):

1. **Dispatch** moves each token's numbers, in FP8, to the GPUs that hold its experts.
2. **Linear-1** multiplies them by each expert's gate and up matrices.
3. **Linear-2** multiplies the activation by the down matrix.
4. **Combine** sends each expert's result back, in BF16, where the token's 6 results are added with their weights.

Dispatch and Combine wait on the network, and the two Linears on arithmetic. What if the two overlap? V4's profiling found the network's share of the time smaller than the arithmetic's. So with overlap, the network costs nothing extra.

Comet overlaps Dispatch with Linear-1, and Linear-2 with Combine, each pair on its own. V4 goes further and splits the experts into small groups, which it also calls waves. A group's arithmetic starts as soon as its own tokens have arrived. In the steady state, one group computes while the next group's tokens arrive and finished experts send their results back (Figure 19.2).

![Figure 19.2. Two timelines of one expert layer on one GPU, each with a network lane and an arithmetic lane. Without overlap, Dispatch, Linear-1, Linear-2 and Combine run one after another. In waves, the experts are split into 4 groups. Once the first group's tokens arrive, the arithmetic runs without a gap while later tokens arrive and finished results leave, so the layer ends sooner.](figures/19-2-waves.svg)

*Figure 19.2. One expert layer, without overlap and in waves.*

How much does that gain? V4's Figure 5 puts it in theory, on V4-Flash's shapes, at 1.42 times for Comet's overlap and 1.92 times for waves. Measured against strong kernels that don't merge, the merged kernel is 1.50 to 1.73 times as fast for general serving. It reaches up to 1.96 times where latency matters most, such as rollouts in reinforcement learning, which often run small batches.

The kernel was tested on NVIDIA GPUs and on Huawei's Ascend chips. Its CUDA version is in DeepGEMM as **Mega-MoE** ([V4 report, §3.1](https://arxiv.org/html/2606.19348v1#S3.SS1)).

How fast must the network be? V4 gives a rule. Call the GPU's speed of arithmetic C and the network's speed B. Now send a token of width h to one expert of width d. The expert's gate, up and down matrices are each h by d, and every weight costs a multiply and an add. That's 6hd operations. The visit moves 3h bytes: h out in FP8 and 2h back in BF16.

So the traffic hides behind the arithmetic as long as C/B is at most 6hd/3h = 2d. For V4-Pro, with experts 3,072 wide, that's 6,144 operations per byte. Then 1 GB/s of network hides 6.1 trillion operations a second. Past that point, more bandwidth brings little. [The reader's check](#the-readers-check) works out V4.1-Flash's number.

V4 adds three lessons for chip makers:

- **Power.** Such merged kernels load the arithmetic, the memory and the network all at once, so power becomes a main limit on speed.
- **Signals.** Dispatch pulls, with each GPU reading tokens from the others, because signalling each push takes too long.
- **Activations.** SwiGLU's exponential and division slow the work after each multiplication, so V4 suggests a cheaper activation.

In DeepGEMM, Mega-MoE takes FP8 tokens and FP8 or FP4 weights ([README](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md?plain=1#L116-L131)). A function run once before serving reorders each expert's gate and up matrices, so that their rows alternate in groups of 8 ([code](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/inference.py#L97-L132)). That keeps each gate value in the same tile as the up value SwiGLU pairs it with.

Since November, Mega-MoE can also apply an RMSNorm to the combined result in the same kernel. With a BF16 output, it normalises the sum after rounding it to BF16. That's what a separate RMSNorm kernel would read ([code](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe/inference.py#L135-L158)).

### The same bits every time

Rounding makes the order of a sum matter. Say every result keeps three significant digits. Then (1000 + 4) + 4 gives 1000, because each 1004 rounds back down. But 1000 + (4 + 4) = 1008 rounds to 1010. A kernel that splits a sum one way for a large batch and another way for a small one gives the same token different bits.

Does it matter in practice? Horace He and colleagues at Thinking Machines sampled 1,000 answers to one prompt from Qwen3-235B. They set the temperature to 0, which should always give the same answer, and got 80 different ones ([He](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)). The cause wasn't threads racing each other, as is often assumed. It was the server's load, which sets the batch size, which sets the order of the sums. With kernels that don't depend on the batch, all 1,000 answers matched.

V4's goal is "bitwise alignment among pre-training, post-training, and inference pipelines" ([V4 report, §3.3](https://arxiv.org/html/2606.19348v1#S3.SS3)). That takes two properties. **Batch invariance** means a token's output is the same, bit for bit, whatever its position in the batch. **Determinism** means running the same work twice gives the same bits.

V4 names two main obstacles to batch invariance. The first is matrix multiplication, which turns to split-K for small batches, as above. NVIDIA's cuBLAS library isn't batch-invariant, so V4 replaced it everywhere with DeepGEMM, and gave up split-K in most cases. Other optimisations let its multiplications match or beat split-K in most of the main cases.

The second is attention. During decoding, it usually turns to **split-KV**: it spreads one sequence's entries over several SMs and merges their partial results ([He](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)). How many parts there are depends on the batch, and so does the order of the merge. Without split-KV, one SM handles each sequence, and a batch that doesn't fill its last wave leaves SMs idle. This is called **wave quantisation**.

V4 decodes with two kernels (Figure 19.3). The first gives each sequence its own SM, for every full wave. The second handles the last, partly filled wave. It spreads each sequence over several SMs, which swap partial results through the shared memory of a cluster of SMs. It's built so that its sums run in the same order as the first kernel's. V4 calls the cost negligible.

![Figure 19.3. A batch of 11 sequences decoded on a GPU with 8 SMs. With one SM for each sequence, a second wave runs 3 sequences while 5 SMs sit idle. V4's second kernel spreads those 3 sequences over all 8 SMs, adding in the same order as one SM would, so the batch finishes sooner.](figures/19-3-dual-kernel.svg)

*Figure 19.3. Decoding a batch that doesn't fill its last wave, with one kernel and with V4's two.*

He's post gives another answer: fix the size of each part rather than the number of parts. A sequence of 1,000 entries then always splits into 256, 256, 256 and 232, whatever the batch.

1214's own attention kernel stays batch-invariant the simple way. One block of 256 threads handles each query position. It has up to 640 entries to read, the 512 chosen and the window of 128. It walks through them in 10 blocks of 64, always in the same order ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/kernel.py#L311-L389)).

In training, the order usually varies because of **atomic additions**, where many threads add into one place in whatever order they arrive. V4 fixes the order in three places:

- **Attention's backward pass.** Gradients for each stored entry were summed with atomic adds. Now each SM sums into its own buffer, and one sum in a fixed order combines the buffers.
- **The experts' backward pass.** SMs on different GPUs wrote into one buffer, claiming places as they came. Now each GPU puts its tokens in a fixed order first, and each sender writes to its own part of the buffer.
- **mHC's small multiplication.** It has only 24 outputs, (2 + 4) × 4 for V4.1-Flash, from 20,480 inputs (calculated). Small batches need split-K here, so each part writes its own result and a later kernel adds them in a fixed order.

DeepGEMM's test of that last kernel splits inputs of up to 28,672 numbers into 16 parts, each written separately, and sums the parts afterwards ([test](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_hyperconnection.py#L24-L34)).

The same bits also matter for reinforcement learning. Starting an interrupted rollout again from scratch favours short answers, because they survive interruptions more often. With batch-invariant, deterministic serving, re-running it with the same random seed would give back the same tokens. V4 does something cheaper, and saves each token as it's made ([V4 report, §5.2.3](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS3)). He's post adds another reason. When the sampler and the trainer compute the same bits, the learning is truly on-policy.

### Choosing the best 512

The lightning indexer scores every stored entry and keeps the best 512 for each query ([chapter 8](08-fewer-entries.md)). At a million tokens, layer 2 scores 524,288 entries. The sampler, at the end of the model, also takes a top-k, over 129,280 token scores. 1214's code takes PyTorch's top-k and then sorts the 512 by position ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L579-L580)).

V4.1 uses **DeepSelect**, a top-k kernel 2 to 20 times as fast as PyTorch's ([DeepSelect](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md?plain=1#L3)). It's tuned for a k of 512, V4's ([README](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md?plain=1#L24)). It can return the chosen positions in order, as attention wants them. Skipping the scores themselves saves about 10% ([usage](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/README.md?plain=1#L96-L98)).

How does it find the best k? It keeps a threshold, the smallest score among the best k found so far, starting at minus infinity ([deep dive](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md?plain=1#L9-L38)). It reads the scores in blocks of B, taking the blocks in a random order. From each block, it keeps only the scores above the threshold, as candidates.

Once there are at least k + B₂ candidates, it cuts them back to the best k with a radix select in shared memory. It then raises the threshold to the smallest of those. As the threshold rises, fewer and fewer scores get through.

Every score is read from memory once. The random order guards against unlucky inputs: scores that rise steadily, read in order, would all get through. Take 16,384 such scores, with k = 512 and B = B₂ = 1,024. The cuts handle 24,064 candidates in order, but 5,449 on average in a random order (calculated). DeepSelect's authors prove a bound on the average for any input, given in [the formulas](#formulas). For layer 2's 524,288 scores, it comes to 26,175, 5% of the scores (calculated).

Two tricks speed up the scan ([deep dive](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md?plain=1#L108-L114)):

- **A mask of bits.** Each thread records which of its scores passed as the bits of a 32-bit mask. It then visits them by finding the lowest bit that's set.
- **Integer sums as floating-point sums.** Integer additions compete with the kernel's many comparisons for the same parts of the SM. So some of them run as floating-point additions instead. Two whole numbers no larger than 2²² add to the same bits as their bit patterns added as FP32 numbers. That holds for all of a million random pairs tried here (calculated).

For small batches, or a short last wave, DeepSelect splits a sequence across a cluster of SMs. Each finds the top k of its part, and one of them picks the top k of those. The idea is close to V4's second attention kernel.

### V4.1's merged kernels

V4.1 names the merged kernels that run its layers ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)):

- **Attention**, in **FlashMLA**, DeepSeek's library of attention kernels, which gained V4.1's kernels in September 2026 ([FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L21)). One kernel applies RoPE to the queries, runs the sparse attention, undoes RoPE on the outputs and converts them to FP8 for the next projection ([FlashMLA](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L62)). It runs as fast as the attention alone, or slightly faster. On a B200, that's up to 1,430 trillion operations a second in prefill and 670 in decode. For V4, it also normalises the queries.
- **Mega-Gate**, in DeepGEMM: the gate, all in one kernel ([test](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_mega_gate.py#L119-L141)). It does the multiplication, √softplus, the bias (a separate one for image tokens), the choice of 6 of the 384 experts, and their weights, scaled to sum to 1.5. At medium batch sizes, the vLLM team measured it at 1.18 to 1.31 times the speed of a multiplication followed by a separate top-k ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).
- **Mega-mHC**, in DeepGEMM: mHC's whole step in one pass ([chapter 13](13-the-residual-stream.md)). On a GB200, vLLM measured it at 1.14 to 1.51 times the speed of the TileLang version.
- **Mega-MoE**, in DeepGEMM: the whole expert layer, as above.
- **TileKernels**, for much of the rest, such as quantisation and Engram's gate.
- **DeepSelect**, for the top-k.

Together they run each Reuse layer, 30 of V4.1-Flash's 40 ([chapter 10](10-fewer-layers-that-store.md)), as 15 kernels in prefill and 11 in decode. In decode, those 30 layers make 330 kernel launches for each pass (calculated).

Training has merged kernels of its own. V4's merged mHC kernels, with recomputation and a reworked pipeline schedule, held mHC's extra time to 6.7% of a pipeline stage ([V4 report, §3.4.2](https://arxiv.org/html/2606.19348v1#S3.SS4.SSS2)). V4.1 stores and reads Engram's tables in FP8, and passes their values and scales straight to the next multiplication.

Sinkhorn balancing for the tables ([chapter 18](18-optimisers.md)) keeps a scale for each row and column across its rounds. That saves writing out the whole balanced update each time. A single kernel normalises the rows and accumulates the columns' partial sums ([V4.1 report, §3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)).

DeepGEMM's November release adds experimental kernels written for V4.1-Flash. One is the attention input above. Another merges the attention's two output projections ([test](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/experimental/test_v41_flash.py#L283-L288)).

## The blueprint page

This page has the kernels: the settings they read, the values DeepSeek reports, the order of steps in one expert layer, the formulas, the libraries, and what changed since V4. Only some of DeepSeek's kernels are public, and its training kernels least of all. The settings come from `config.json` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)), and the simple reference kernels from 1214's `inference/kernel.py`.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `hidden_size` | 5120 | h: the inputs of most projections, and the bytes each token sends to an expert in FP8 | In the code |
| `moe_intermediate_size` | 2304 | d: an expert's width, which sets how much arithmetic hides each byte of traffic | In the code |
| `n_routed_experts` | 384 | Experts that Mega-Gate scores for each token | In the code |
| `num_experts_per_tok` | 6 | Experts it picks, and the results Combine adds | In the code |
| `scoring_func` | sqrtsoftplus | The gate's score, √softplus | In the code |
| `routed_scaling_factor` | 1.5 | What the 6 weights sum to | In the code |
| `index_topk` | 512 | Entries DeepSelect picks for each query | In the code |
| `sliding_window` | 128 | Window entries that attention reads as well | In the code |
| `vocab_size` | 129280 | Token scores the sampler's top-k chooses from | In the code |
| `head_dim` | 512 | The width of each entry that the attention kernel reads | In the code |
| `hc_mult` | 4 | Copies in mHC, so (2 + 4) × 4 = 24 outputs from 4 × 5,120 inputs | In the code |
| `hc_sinkhorn_iters` | 20 | Rounds of Sinkhorn-Knopp in mHC's kernel | In the code |

*In the code, from `text_config` in `config.json` ([file](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). 1214's FP8 weights carry one scale for each block of 32 × 32 ([chapter 11](11-fewer-bits.md)), so its multiplication steps along the inputs 32 at a time.*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Kernels in a Reuse layer | 15 in prefill, 11 in decode | V4.1 §3.2 |
| Merged kernels named | FlashMLA's attention, Mega-Gate, Mega-mHC, Mega-MoE, TileKernels and DeepSelect's top-k | V4.1 §3.2 |
| Engram's tables in training | Stored and read in FP8. Balancing keeps row and column scales, with one kernel for the rows and the column sums | V4.1 §3.1.3 |
| Expert layer in waves, against strong separate kernels | 1.50 to 1.73 times as fast in general serving, up to 1.96 where latency matters most | V4 §3.1 |
| Gain in theory, on V4-Flash's shapes | 1.42 times for Comet's overlap, 1.92 for waves | V4 §3.1, Figure 5 |
| Compute that 1 GB/s of network hides, V4-Pro | 6.1 TFLOP/s, from 2d = 6,144 operations per byte | V4 §3.1 |
| Checking a kernel call's arguments | From tens or hundreds of µs to under 1 µs | V4 §3.2 |
| Compile time the Z3 solver adds | A few seconds | V4 §3.2 |
| Cost of batch-invariant decoding | Negligible | V4 §3.3 |
| mHC's multiplication | 24 outputs, split-K with a fixed-order sum in a later kernel | V4 §3.3 |
| mHC's share of a pipeline stage | 6.7% | V4 §3.4.2 |
| DeepSelect against PyTorch's top-k | 2 to 20 times as fast | DeepSelect's README |
| FlashMLA's merged attention on a B200 | Up to 1,430 TFLOP/s in prefill, 670 in decode | FlashMLA's README |

### Order of steps

Status: the four stages and the waves are reported, from the V4 report's §3.1. The gate's steps, the formats and the reordered weights are in the code, from DeepGEMM at the version linked. How many experts make a wave isn't stated.

1. **Gate, with Mega-Gate.** Multiply each token by the gate's 384 × 5,120 weights, take √softplus, add each expert's bias, and pick the top 6. Weight them by their scores without the bias, divided by the sum of the 6 and multiplied by 1.5.
2. **Quantise.** Convert each token's 5,120 numbers to FP8, with their scales. Mega-mHC does this as it prepares the layer's input ([chapter 13](13-the-residual-stream.md)).
3. **Dispatch, group by group.** Each GPU pulls the tokens for its experts from the GPUs that hold them.
4. **Linear-1.** Multiply by each expert's gate and up matrices, 2 × 2,304 outputs, with their rows alternating in groups of 8.
5. **Activation.** Combine each gate and up pair with SwiGLU, giving 2,304 numbers.
6. **Linear-2.** Multiply by the down matrix, 2,304 numbers in and 5,120 out.
7. **Combine.** Send each result back in BF16, and add the token's 6 results with their weights. The shared expert can run in the same kernel.
8. **Optionally**, in the same kernel, apply RMSNorm to the sum.

Steps 3 to 7 overlap from group to group, so that the arithmetic of one group hides the traffic of others.

### Formulas

This chapter's rules and counts as formulas:

```text
Overlap rule, for one token and one of its experts (V4 §3.1):
V_comp = 6·h·d                                  gate, up and down: 3 products of h × d
V_comm = h + 2·h = 3·h                          bytes: out in FP8, back in BF16
C / B ≤ V_comp / V_comm = 2·d                   operations per byte that the overlap hides
V4-Pro:  2 × 3,072 = 6,144                      6.1 TFLOP/s for each GB/s
V4.1-Flash:  2 × 2,304 = 4,608                  4.6 TFLOP/s for each GB/s (calculated)

FP8 multiplication, C = A·Bᵀ, in tiles (1214's fp8_gemm_kernel):
P = Aₛ·Bₛᵀ                                      one step of 32 inputs, FP32, on tensor cores
C ← C + aₛ·bₛ·P                                 aₛ: a scale per token, bₛ: per 32 × 32 block
tiles = ⌈M/32⌉ × ⌈N/128⌉                        one block of 128 threads for each
steps = K/32                                    160 for K = 5,120

mHC's small multiplication:
outputs = (2 + 4) × 4 = 24                      input weights, output weights, mixing table
inputs = 4 × 5,120 = 20,480                     a token's 4 copies

DeepSelect, the top k of N scores, read in blocks of B, cut back at k + B₂:
E[W] ≤ (1 + k/B₂)·(k + B + B₂)·Hₘ               W: the candidates its cuts handle
m = ⌈N/B⌉,  Hₘ = 1 + 1/2 + ... + 1/m            the harmonic number of the block count
k = 512,  B = B₂ = 1,024,  N = 524,288          E[W] ≤ 26,175, 5% of N
```

The overlap rule ignores the scales that travel with the FP8 tokens. It assumes V4's formats, FP8 out and BF16 back.

### The libraries

| Library | Written in | What it holds for V4.1 | Version checked |
|---|---|---|---|
| FlashMLA | CUDA | Sparse attention for prefill and decode, with an FP8 or FP4 cache, and the merged attention kernel | 15 September 2026 |
| DeepGEMM | CUDA, compiled at run time | Multiplications in FP8 and FP4, the indexer's scoring, Mega-Gate, Mega-mHC and Mega-MoE | 26 November 2026 |
| TileKernels | TileLang | Routing, quantisation with SwiGLU, Engram's gate, mHC and RoPE | 27 November 2026 |
| DeepSelect | CUDA | Top-k for the indexer and the sampler | 26 November 2026 |
| 1214's `inference/kernel.py` | TileLang | Six simple kernels: two quantisations, multiplication in FP8 and in FP4, sparse attention, and mHC's Sinkhorn-Knopp | 1214's release |

*In the code, from each library at the version linked in this chapter. V4.1 §3.2 names the first four. At the versions checked, TileKernels and DeepSelect also run on Huawei's Ascend chips, and DeepGEMM has a separate version for them.*

### Changed since V4

| | With V4 | With V4.1 |
|---|---|---|
| Expert layer | Mega-MoE, added to DeepGEMM in April 2026 | An RMSNorm merged in, and lower latency, in November |
| Gate | Not in DeepGEMM | Mega-Gate, added to DeepGEMM in September |
| mHC | Four kernels, moving 20 times a token's width | Mega-mHC for serving, one pass moving 10 times ([chapter 13](13-the-residual-stream.md)) |
| Attention | The queries are normalised first | No query normalisation, and an FP4 cache as well as FP8 ([chapter 11](11-fewer-bits.md)). The merged kernel came out in September |
| Top-k | Not yet released | DeepSelect, first released in September |
| Kernels in most layers | Not stated | 15 in prefill, 11 in decode |

*Status: reported, from the V4 report's §3 and the V4.1 report's §3.2. The release dates and the changes to each kernel are in the code, from the libraries' notes at the versions linked.*

## The reader's check

How much arithmetic can 1 GB/s of network hide for V4.1-Flash's experts? Work it out with V4's rule. You need:

- A token's visit to one expert costs 6hd operations and moves 3h bytes.
- h = 5,120 (`hidden_size`) and d = 2,304 (`moe_intermediate_size`).
- 1 GB/s is 10⁹ bytes a second.

Try it before reading on.

| | V4-Pro | V4.1-Flash |
|---|---|---|
| Expert width d | 3,072 | 2,304 |
| Operations per byte, 2d | 6,144 | 4,608 |
| Arithmetic that 1 GB/s hides | 6.1 TFLOP/s | 4.6 TFLOP/s |

For V4.1-Flash, one visit costs 6 × 5,120 × 2,304 = 70,778,880 operations and moves 3 × 5,120 = 15,360 bytes. The ratio is 4,608 operations per byte, so 1 GB/s hides 4.6 trillion operations a second (calculated).

The width h cancels, so only the expert's width matters. V4.1-Flash's narrower experts do less arithmetic for each byte they move. So the same arithmetic needs a third more network than V4-Pro's, 6,144 / 4,608 = 1.33 times.

**A second check.** In BF16, a number keeps 8 significant bits. So between 256 and 512, only even numbers exist. A sum that lands exactly halfway rounds to the neighbour whose last bit is 0. What do 256, 1 and 1 add up to in BF16, first as (256 + 1) + 1, then as 256 + (1 + 1)?

In the first order, 256 + 1 = 257 lies halfway between 256 and 258. It rounds to 256, whose last bit is 0. Adding the second 1 does the same, so the answer is 256. In the second order, 1 + 1 = 2 is exact, and 256 + 2 = 258 is a BF16 number, so the answer is 258 (calculated).

The same three numbers give two answers. A kernel that splits a sum differently for another batch size changes the order in just this way.

## What isn't public

- **The training kernels.** FlashMLA's public sparse attention runs forward only, and DeepGEMM's Mega-MoE and Mega-mHC are versions for serving. So the attention backward pass with its buffer for each SM, and the deterministic experts' backward pass of V4 §3.3, can't be read. TileKernels does include backward passes, for Engram's gate.
- **The 15 and the 11.** The report counts the kernels of a Reuse layer but doesn't list them. vLLM's post draws a layer with the merges in its own engine, which need not match DeepSeek's.
- **How the waves are formed.** How many experts make a wave, and in what order do the waves run? V4 doesn't say. Nor does it describe the optimisations that let its multiplications do without split-K.
- **Measurements for V4.1.** The speed-ups in V4 §3.1 are V4's. V4.1 gives kernel counts but no timings, so the only numbers for its new kernels come from the libraries and from vLLM.
- **Whether training and serving match bit for bit.** V4 sets bitwise alignment of pre-training, post-training and serving as its goal. It calls its kernels batch-invariant and deterministic end to end. The V4.1 report mentions neither. And neither report shows the alignment tested, or says whether it holds across NVIDIA and Ascend hardware.

## Next

The kernels run each step on one GPU. [Chapter 20](20-splitting-the-model-across-gpus.md) spreads the model across many. Which GPUs hold which layers and experts? And what traffic between them do kernels like Mega-MoE hide?

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §3.1.3, §3.2 | The merged kernels and their libraries, 15 and 11 kernels in a Reuse layer, and Engram's FP8 tables and merged balancing kernel | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.1, §3.2, §3.3, §3.4.2, §5.2.3 | The expert layer's stages, Comet and waves, the overlap rule and its gains, TileLang's additions, batch invariance and determinism, mHC's cost, and interrupted rollouts | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §3.5.1 | The H800's 132 SMs | `deepseek2024v3` |
| [TileLang: Bridge Programmability and Performance in Modern Neural Kernels](https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html) | What TileLang is, its size and its speed | `wang2026tilelang` |
| [Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts](https://arxiv.org/abs/2502.19811) | The expert layer's traffic, and overlapping it in two pairs | `zhang2025comet` |
| [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | The 80 answers, the batch size as the cause, split-K and split-KV, parts of fixed size, and on-policy learning | `he2025nondeterminism` |
| [DeepGEMM: clean and efficient BLAS kernel library on GPU](https://github.com/deepseek-ai/DeepGEMM) | Mega-MoE, Mega-Gate, mHC's split multiplication, the experimental kernels for V4.1-Flash, and the release notes | `deepseek2025deepgemm` |
| [FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA) | The merged attention kernel and its speed | `deepseek2025flashmla` |
| [TileKernels](https://github.com/deepseek-ai/TileKernels) | DeepSeek's TileLang kernels, and their Ascend versions | `deepseek2026tilekernels` |
| [DeepSelect: High-Performance TopK Kernels for DeepSeek Sparse Attention and Sampling](https://github.com/deepseek-ai/DeepSelect) | The top-k method, its bound, its tricks and its speed | `deepseek2026deepselect` |
| [DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Measured speed-ups of Mega-Gate and Mega-mHC, and its drawing of a layer's kernels | `vllm2026v41` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json`, the reference kernels in `inference/kernel.py`, and the top-k in `inference/model.py` | `deepseek2026v41flash1214` |
