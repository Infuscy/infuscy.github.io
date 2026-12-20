# 26. Running the model

*Part VI, Serving. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

After post-training, DeepSeek-V4.1-Flash is 510 GB of weights (calculated, [chapter 16](16-the-whole-model.md)) and a set of rules for using them. A user sees a reply arrive after a wait, at a certain number of tokens per second. Turning weights into that reply is serving: reading a prompt, keeping a record of what was read, and writing an answer one token at a time. V4.1 divides the work among separate pools for vision, prefill and decode, with caches at three distances from the arithmetic. This chapter follows one request through that arrangement, from its first prefix match to its last streamed token. It explains why reading and writing want different hardware, where 890 bytes of cache per token live, how Engram's tables are fetched from host memory, why a Reuse layer runs in 15 kernels or 11, and what DeepInfer releases.

**New to this?** Read from the top. It uses attention and the KV cache from [chapter 4](04-the-transformer.md), memory bandwidth from [chapter 5](05-the-machine.md) and the layer map of [chapter 10](10-fewer-layers-that-store.md); each term is recalled where first needed.

**Already know inference?** Start at [One request, three kinds of machine](#one-request-three-kinds-of-machine) or at [the blueprint page](#the-blueprint-page), which collects the deployment settings, the reported values and the cache arithmetic.

## The problem

An agent is fixing a bug in a large codebase. Its conversation has reached 200,000 tokens: source files, test output and earlier attempts. Every new tool result resends history that differs only in its last few thousand tokens. DeepSeek cites such input-heavy agent workloads as the reason its serving system is built around prefill cost, cache capacity and the bandwidth to move caches ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)). One cluster serves 155 trillion tokens a day ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L17)).

The work splits into two phases. In **prefill**, the model reads the prompt and builds a record of it. In **decode**, it writes the answer, one **token** at a time. The record is the **KV cache**: the key and value vectors each attention layer keeps for the tokens already seen ([chapter 7](07-smaller-entries.md)). V4.1's global cache takes 890 bytes per token, about a quarter of V4-Flash's ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)). At a million tokens that is 933 MB for one session (calculated).

Reading and writing pull a service in opposite directions. Prefill takes a whole prompt at once, so its arithmetic is mostly large matrix multiplication: it is **compute-bound**, and its wait is **time to first token** (TTFT). Decode advances every active request by one token per step, reading the weights and the request's cache; it is **memory-bandwidth-bound**, and its pace is **time per output token** (TPOT) ([DistServe, §2.1](https://arxiv.org/html/2401.09670v3#S2.SS1); [PagedAttention, §2.2](https://arxiv.org/html/2309.06180v1#S2.SS2)). When both phases share a GPU, a long prefill delays other users' decode steps, while a decode-heavy batch leaves prefill's arithmetic units idle ([DistServe, §1](https://arxiv.org/html/2401.09670v3#S1)). Three problems follow.

- **Reading and writing want different machines.** They have different bottlenecks, batch sizes and tolerance for delay. DeepSeek's answer is **Encoder, Prefill, Decode (EPD) disaggregation**: separate pools for image encoding, prompt reading and answer writing that scale and overlap independently ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)). Small expert-parallel groups suit prefill; wide ones suit decode ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L43-L69)).
- **The cache has three homes and three lifetimes.** A window of recent tokens is needed for seconds or minutes, a compressed prefix for hours or days, and the active state on every decode step. V4.1 keeps them in HBM (the GPU's high-bandwidth memory), host DRAM and a 3FS storage cluster. The global cache is 933,232,640 bytes at a million tokens (calculated); DeepSeek-V1 67B's layout would need 408 GB (calculated) ([chapter 7](07-smaller-entries.md)).
- **Small steps are launch-bound.** A single-token decode gives each GPU kernel little work. A layer written as hundreds of small operations would wait on the CPU to launch them. Fused kernels bring a Reuse layer to 15 launches in prefill and 11 in decode ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2); [chapter 19](19-kernels.md)).

## How it works

Figure 26.1 follows one request through the service. It enters at the entrypoint, which checks the prefix against the block KV store and routes it. Images pass through a vision encoder on separate machines; prompt tokens go through the encoder layers, while the decoder layers above layer 20 see only a short tail. The cache is carried to a decode engine, which writes one token per step. Below the stages are the stores that let a later request skip work: host memory for window states and a 3FS cluster for block KV.

![Figure 26.1. One request's path through the V4.1 service, drawn as four horizontal bands and not to scale. Across the top, a request with prompt tokens and images passes through an entrypoint, a prefill pool and a decode pool, then out as streamed tokens. Prefill is labelled EP2 to EP8 and DP2 to DP8; decode EP64 to EP128 and DP64 to DP128. A double arrow links prefill to a vision encoder under it, one GPU per instance, with images going in and embeddings returning. A dashed arrow labelled prefix match (metadata) goes from the entrypoint to the 3FS block KV store. Its box gives 890 B per token, 1M tokens at 933,232,640 B, a 128-token block at 113,920 B, about 100 PiB of SSD, 10+2 erasure coding, time to live 3 days for agent traffic and 7 days for chatbot traffic. The local host memory box gives SWA window state of 20 layers × 134 × 528 B = 1,415,040 B per sequence, minutes of time to live, fetched block KV in shared memory, GDR swap-in to HBM, windows over a 400G VLAN and Engram tables at 1/ENP per rank. An up arrow labelled swap-in to HBM links host memory to decode. Footer notes give the phase split, the 1M cache and 40-window arithmetic, and what is not drawn: load balancers, entrypoint internals, the fetch process and DSpark drafts.](figures/26-1-request-path.svg)

*Figure 26.1. One request's path through the service.*

### Reading a prompt, writing an answer

During **prefill**, the prompt's tokens are input together. Each layer's projections become matrix-matrix products, and the model computes keys and values for every prompt position in one pass. Sampling the final position's distribution yields the first token. **Decode** feeds that token back and repeats, one new token per request per step, reading the weights and the cache built so far ([PagedAttention, §2.2](https://arxiv.org/html/2309.06180v1#S2.SS2)).

V4.1's **causal encoder-decoder** splits the work further. Its 20 encoder layers run over every prompt token and make the encoder's stores. Layer 20, the first decoder layer, projects the decoder's store from the encoder's output for every token; the layers above reuse it and run only on a short tail, each adding its own window ([V4.1 report, §2.2](https://arxiv.org/html/2609.19969v1#S2.SS2); [chapter 9](09-reading-with-half-the-network.md)). The report says this nearly halves prefill computation. It also explains the two active-parameter counts: about 8B weights take part in each prefill token and about 16B in each decode token ([§1](https://arxiv.org/html/2609.19969v1#S1)). "Active" means the parameters a token uses, not the 552B in the backbone. Chapter 16 counted 16.13B for a written token (calculated).

Batching turns many small steps into useful work. One request's decode step touches its active weights to produce one token. If several requests are at the same step, their tokens go through the model together and each weight is read once for the batch ([PagedAttention, §2.3](https://arxiv.org/html/2309.06180v1#S2.SS3)). **Iteration-level scheduling**, or **continuous batching**, lets new requests join between steps and finished ones leave. Prefill and decode gain differently: a long prompt already fills the arithmetic units, so extra prompts mostly extend the wait, while decode batches benefit until weight reads are amortised ([DistServe, §3.1](https://arxiv.org/html/2401.09670v3#S3.SS1)). The phases are therefore run apart.

V4.1's architecture also makes decode's cost nearly independent of context length. The report says that extending context 256-fold, from 4K to 1M, adds only a quarter to single-token decode FLOPs ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [Figure 2](https://arxiv.org/html/2609.19969v1#S1.F2)). The vLLM team measured the target model's decode forward at 8.93 ms with 131,072 tokens of context and 9.53 ms with 855K on GB300, a rise of 0.6 ms for 6.7 times the context ([vLLM](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)). Prefill still grows with uncached tokens; whether a prompt is cheap depends on its cache hit.

| | Prefill | Decode |
|---|---|---|
| Input in one step | every uncached prompt token | the new token of each active request |
| Work per step | matrix-matrix products, growing with prompt length | weight and cache reads, nearly flat in context length |
| Bound by | arithmetic | memory bandwidth |
| Latency metric | time to first token | time per output token |
| V4.1 active parameters per token | about 8B | about 16B |

*Status: phase descriptions from PagedAttention §2.2 and DistServe §2.1; active counts from V4.1 §1.*

Figure 26.2 sets the phases side by side; its bottom panel follows four illustrative requests through nine steps on one decode pool, with the active rows sharing each step's weight read.

![Figure 26.2. Prefill and decode as two shapes of work above a batching timeline, a schematic. In the top panel, blue token squares labelled N prompt tokens pass through a grey Weights block marked 20 encoder layers and read once, producing a wide blue KV bar and one orange first-token square. Labels call prefill compute-bound, give V4.1 about 8B active parameters per token, and name time to first token. In the middle panel, one orange token and a blue KV cache bar pass through the Weights block, read once per step, and produce one orange token. Labels call decode memory-bandwidth-bound, give about 16B active parameters per token, and name time per output token. A note gives vLLM's measured target decode forward: 8.93 ms at 128K context and 9.53 ms at 855K on GB300, DEP32, 16 requests per rank, six tokens per request, a rise of 0.6 ms for 6.7 times the context. The bottom panel is a nine-step timeline for illustrative requests A to D: A at steps 1 to 9, B at 2 to 8, C at 4 to 9, D at 6 to 9, one token per active orange cell. Active counts per step are 1, 2, 2, 3, 3, 4, 4, 4, 3: 26 token-steps in 9 weight reads rather than 26. A note says cells are illustrative, equally wide and not timed, and prefill runs in its own pool under EPD.](figures/26-2-prefill-decode.svg)

*Figure 26.2. Prefill, decode and decode batching: what each step reads, and what one weight read serves.*

### The cache in pages

The cache makes generation linear rather than quadratic. A layer appends entries for the new token and reads old ones. The cache grows a token at a time by an unknown amount: a request may stop after ten tokens or ten thousand. Reserving one contiguous stretch per request for its maximum length wastes memory and fragments it. In PagedAttention's measurements, existing systems used only 20.4% to 38.2% of their reserved KV memory for actual token states ([PagedAttention, §1](https://arxiv.org/html/2309.06180v1#S1)).

**PagedAttention** borrows the operating system's solution. A request's cache is divided into fixed-size **blocks**, and a **block table** maps its logical block numbers to physical blocks anywhere in GPU memory. Blocks are allocated as needed and shared between sequences with the same prefix ([§4.1](https://arxiv.org/html/2309.06180v1#S4.SS1), [§4.2](https://arxiv.org/html/2309.06180v1#S4.SS2)). A **prefix cache** uses that sharing between requests: blocks for a prompt that begins with an earlier prompt's tokens are read from the store instead of recomputed. A hit is a multiple of 128 tokens; the entrypoint matches a hash chain over metadata before routing ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L191-L199)).

V4's cache is less regular. A layer can hold compressed entries, indexer keys, a sliding window and, in V4, heavily compressed entries; each has a different length and update rule. V4's report says this mixture "violates fundamental assumptions behind PagedAttention", because the policies differ and attention kernels need alignment ([V4 report, §3.5.1](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS1)). Its answer has a paged cache for compressed entries and a per-sequence **state cache** for the sliding window and any uncompressed tail not yet ready to compress ([§3.5.1](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS1)).

V4.1 has four stores of global KV; 30 of its 40 layers borrow both a store and a selection instead of building their own ([chapter 10](10-fewer-layers-that-store.md)). Their paged cache holds compressed main KV and indexer K; the window stays per layer. DeepInfer's `KVCache` shows the split: `ca_cache` and `ica_cache` hold paged compressed KV and indexer K, while `swa_cache` is a separate per-sequence window tensor ([code](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L144-L157)). A `BlockManager` supplies paged blocks and a state manager supplies windows ([`LLMEngine`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L262-L268)). The block is the unit of reuse; the window the unit of recency.

### One request, three kinds of machine

Putting prefill and decode on one GPU makes them share a batch, a memory budget and a parallelism plan. DistServe's authors measured the interference: a prefill job in a decode batch delays every decoding request, and decode jobs slow prefill ([DistServe, §2.3](https://arxiv.org/html/2401.09670v3#S2.SS3)). Their alternative is **disaggregation**: prefill and decoding on separate GPUs, each scaled and parallelised for its own latency target ([§1](https://arxiv.org/html/2401.09670v3#S1)). DeepSeek's V3/R1 service already ran prefill at EP32/DP32 and decode at EP144/DP144, with three load balancers ([V3/R1 overview, EP/DP layout](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md?plain=1#L18-L24), [load balancers](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md?plain=1#L38-L51)). V4.1 keeps the separation, adds a vision stage, and calls it **Encoder, Prefill, Decode (EPD) disaggregation**: three pools that scale independently and overlap ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)).

The deployment notes describe a disaggregated E/P/D architecture plus dedicated storage nodes ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L41-L43)). The **entrypoint** tokenises and routes the request; **vision encoder** instances handle images; **prefill** engines run the encoder and make the first token; **decode** engines write the rest. Vision instances generally use one cheaper GPU each. Prefill uses **expert parallelism** (EP), which divides a mixture-of-experts layer's experts among GPUs, at group size 2 to 8, and **data parallelism** (DP) of 2 to 8, giving each group a share of requests. Decode uses EP64 to EP128 and DP64 to DP128, called **Wide-EP**. Neither tensor parallelism (TP) nor context parallelism (CP) is used in the current service ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L45-L69)). Chapter 20 covers both.

The asymmetry follows from batch size per expert. Prefill already has many tokens per expert, so its batch is large enough for efficient matrix multiplication; smaller groups improve load balance and reduce NVLink traffic. Decode has few tokens per expert and is dominated by reading expert weights; a wider group leaves each GPU fewer experts to read and raises tokens per second ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L55-L63)). The rule is the smallest EP/DP that HBM allows for prefill and the largest the GPUs allow for decode. One prefill plus one decode engine is deployable; the smallest efficient unit is 64 prefill plus 64 decode GPUs, and in practice the GPU ratio is roughly 1:1 ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L89-L91)).

A prefill machine routes each image at machine granularity to a GPU with the fewest image patches, and that vision encoder returns embeddings that join the prompt ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L77-L79), [#L149-L151](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L149-L151)). The decode pool holds the request until generation finishes: a decode engine does not hand a request back mid-answer, and it writes new block KV to the store for later turns ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L157-L161), [#L181-L183](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L181-L183)).

### Where the cache lives

A request's state lives at three distances from the arithmetic. HBM holds the paged block KV of requests in flight and a per-sequence state cache for windows and compression tails. Host DRAM holds the **sliding-window attention (SWA)** state on the machine that produced it. A dedicated 3FS storage cluster holds the paged block KV that outlives a request ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L163-L169)).

In V4 the persistent cache held both global KV and SWA KV; SWA was nearly half its bytes and cached at only two positions, the end of the prompt and the end of the output ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). V4.1 stops persisting windows: they move to a pool carved from 10% of each machine's host DRAM, with a time to live (TTL) of minutes, while global KV keeps a guaranteed lifetime of at least 72 hours ([§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). Removing SWA nearly halves the cache and global KV is a quarter of V4's, so the persistent footprint is about 1/8 (calculated: 1/2 × 1/4). The store has about 100 PiB of SSD, a 3-day TTL for agent traffic and 7 days for chatbot traffic; 72 hours captures almost all reuse ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L185-L211)).

The block KV store is a dedicated 3FS cluster, not local host memory. That lets every prefill machine hit any prefix and decouples cache capacity from compute; DeepSeek says compute nodes fail more than an order of magnitude more often than storage nodes ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L171-L177)). The entrypoint matches a hash chain over metadata; only then is the hit length known and the request routed. A separate process fetches the KV asynchronously into host shared memory, and swap-in moves it to HBM layer by layer during the forward pass. GDR, a direct path from the network card into GPU memory, avoids consuming SMs. The store uses 10+2 erasure coding across 11 nodes; any 10 replies suffice ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L107-L115), [#L189-L191](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L189-L191)). Prefill and decode write new block KV back; the engine validates data when reading it ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L193-L195)).

A prompt of 131,072 tokens has 1,024 blocks of 128. The notes cap a hit at *L* − 134 tokens, leaving the last 128-token window and 6 tokens for speculative backtracking uncached. A hit must end on a block boundary, so the largest usable hit is 130,816 tokens (1,022 blocks), the suffix 256 tokens (calculated). Prefill runs the encoder on the suffix. If the window state exists, the hit stands; if not, it backs off one block to 130,688 and the last 128 cached tokens are replayed ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2); [chapter 27](27-keeping-the-cache-for-days.md)). A 500-token answer adds 499 × 890 = 444,110 bytes (calculated), one entry for each token after the first ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L243-L245)).

### Engram's tables in host memory

Engram is V4.1's conditional memory: two large FP8 embedding tables, one read before layer 1 and one before layer 14 ([chapter 14](14-engram.md)). They hold 196.6 billion parameters and, with scales, take 202.8 GB, or 188.8 GiB (calculated; [chapter 14](14-engram.md); [V4.1 report, §2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)). Keeping them in HBM with the weights and cache would crowd the cache out, while each step reads only 24 rows of 256 bytes per module per token. DeepSeek's deployment puts the tables in host memory, sharded across a separate parallel group ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L81-L87)). The report says this is possible because lookup indices depend only on the input tokens: addresses are known before the layer runs, so reads can be prefetched ([§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2), [§3.1.3](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS3)).

The **Engram parallel group** (ENP) is separate from data and expert parallelism. Each rank holds a 1/ENP shard of the vocabulary in local host memory, registered for remote direct memory access (RDMA). At the start of a forward pass a kernel issues one-sided RDMA reads; the network card copies the requested rows into GPU memory in the background. The scales stay on the GPU and travel over NVLink. Prefill uses ENP8; decode uses an ENP equal to its DP/EP size. On Ascend NPUs, CPU offload for Engram is not supported yet, so all of it stays in NPU memory ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L81-L87)). The report adds that the first module's fetch overlaps computation in the first Transformer block ([§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)).

Outside DeepSeek, SGLang supports two host layouts. On four GB300 GPUs, host-sharded tables raised KV cache capacity by 36%, with comparable decode throughput and time to first token; all 28 greedy probes matched ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)). vLLM fetches CPU-offloaded Engram rows asynchronously and reports huge pages making prefill lookup kernels up to 10 times faster ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)). These are other teams' measurements on their own engines, not properties of DeepSeek's service.

### A Reuse layer's 15 and 11 kernels

Thirty of V4.1's 40 layers are in **Reuse mode**. Each borrows the most recent global store (main KV and indexer K) and the most recent Top-K selection, then runs sparse attention with its own query and window. It has no compressor, no indexer and no top-k step. Four Full layers build stores, four Reindex layers run their own indexer, and two layers keep only a window ([chapter 10](10-fewer-layers-that-store.md); [V4.1 report, §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)). Reuse layers have the shortest dependency chain, and they are the ones for which DeepSeek reports a kernel count: 15 in prefill and 11 in decode ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)).

Each layer still includes several matrix products (query and output projections, the MoE gate and experts), mHC's residual mixing, normalisation, RoPE and attention. Written as separate framework operations, the model would have needed hundreds of small launches ([V4 report, §3.2](https://arxiv.org/html/2606.19348v1#S3.SS2)). V4.1 uses fused kernels from FlashMLA, DeepGEMM, TileKernels and DeepSelect; the report names a fused RoPE-attention-RoPE-cast kernel, Mega-Gate, Mega-mHC, Mega-MoE and the top-k kernel ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2); [chapter 19](19-kernels.md)). A Reuse layer has no indexer, so it does not use DeepSelect; the kernels it does use cover many operations each. In decode, a launch costs time even when its kernel has little to do; fewer, larger kernels keep the GPU busy ([chapter 19](19-kernels.md)).

The counts are not a trace of 15 or 11 named calls. The report gives totals and names the kernel libraries, but lists neither set and does not say what the four extra prefill kernels are ([§3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)). vLLM's post draws its own layer with its own fusions ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)); DeepInfer's code has other fused paths, such as `fused_norm_rope_attn_rope_cast` and `v41f_qkv_lora_decode` ([decode path](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L813-L979), [fused-path switch](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/v4_modules/attn.py#L1005-L1022)). Neither is the report's list. Figure 26.3 places a Reuse layer's jobs and the fusions the report names; it is a schematic, not a kernel trace.

Thirty Reuse layers at 11 kernels each make 330 launches for one decode step, and 30 × 15 = 450 for a full prefill pass; the difference is 120 (calculated). Only the 30 Reuse layers are counted: no count is given for the 2 window-only, 4 Full or 4 Reindex layers. Chapter 19 discusses latency.

![Figure 26.3. A schematic of one Reuse layer, with reported kernel counts above it: 15 in prefill and 11 in decode per Reuse layer. The attention row runs mHC pre, query projection and RoPE, a FlashMLA fused attention box for query RoPE, sparse attention, inverse RoPE and FP8 cast, output projection and mHC post. The MoE row runs mHC pre, Mega-Gate for top-6 routing, Mega-MoE for the shared and six routed experts with dispatch and combine, and mHC post. A blue box says the layer borrows the main KV and indexer K store and the Top-512 choice from below; a grey dashed box says it runs no compressor, indexer or DeepSelect top-k. A strip of 40 cells, layer 0 to 39, is coloured by role: 2 window-only layers grey, 4 Full layers dark blue (2, 8, 14, 20), 4 Reindex layers green (24, 28, 32, 36), and 30 Reuse layers light blue. The arithmetic gives 30 × 15 = 450 prefill launches, 30 × 11 = 330 per decode step, and 120 more in prefill, assuming one pass per Reuse layer. Footer notes say the report names the libraries but lists neither set, that DeepSelect serves the 8 Full and Reindex layers, and that the arrangement is the book's, not a published kernel trace.](figures/26-3-reuse-layer-kernels.svg)

*Figure 26.3. A Reuse layer's jobs and the named fusions, with the reported kernel counts.*

### What DeepInfer releases

DeepInfer is DeepSeek's open-source inference framework, made public in October 2026 under Apache 2.0 ([vLLM](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)). Its README calls it the framework that powers DeepSeek's large-scale production services, then narrows the release: it "provides offline inference with the core features needed for serving at scale" ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L1-L3), [#L100-L102](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L100-L102)). It supports V4.1-Flash on NVIDIA SM100 GPUs and Huawei Ascend 950 NPUs with aarch64 hosts ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L33-L36)). It was originally built primarily on vLLM, with inspiration from SGLang and TensorRT-LLM ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L104-L106)).

The feature list includes fused kernels and a sampler runtime; attention data parallelism and balanced context parallelism; MoE expert parallelism with an expert-parallel load balancer (EPLB); DSpark and confidence-scheduled verification; SWA bounded replay; asynchronous scheduling; batch-invariant inference; deterministic sampling; and structured outputs ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L9-L18)). Benchmark configurations use 4 GPUs for prefill and 64 for decode on SM100, and 8 NPUs and 64 on Ascend 950, each within one scale-up domain ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L87-L94)).

In the code, `LLMEngine` receives requests and schedules them iteration by iteration. It keeps a `BlockManager` for paged blocks and a state manager for per-sequence state ([`LLMEngine`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L131-L142), [manager setup](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L262-L268)). `EngineType` distinguishes `NORMAL`, `PROMPT` and `COMPLETION` engines ([`EngineType`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/engine_type.py#L4-L13)). It has empty hooks for a prefill/decode split: `init_pd_split`, `send_processed_prompts` and KV-save callbacks ([`LLMEngine`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L829-L882)). Its docstring says `LLM` wraps it for offline batched inference and the release "does not include an online-serving wrapper" ([code](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L141-L142)).

Release and deployment differ. The README's quick start downloads DeepSeek-V4.1-Flash-1017, not September or 1214 ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L75-L79)). Context parallelism appears in the feature list and in `ParallelConfig`, while the deployment Q&A says CP and TP are not used in the current service ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L9-L13), [`ParallelConfig`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/config.py#L160-L184), [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L45-L69)); the engine implements options production does not turn on. The Q&A says internal kernel libraries are "broadly the same", with a decode FlashMLA kernel 5% to 10% slower and end-to-end performance at most about 5% apart ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L287-L291)).

The asynchronous scheduler is in the release. `Worker.execute_model_step` runs the current forward, post-processes the previous step and then samples; with zero-overhead scheduling on, it defers the current post-processing to the next call ([`Worker`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L89-L104), [#L188-L197](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/worker.py#L188-L197)). While the GPU runs step *N*, the CPU processes step *N* − 1 and schedules step *N* + 1 ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L326-L336)); the README says it is enabled by default ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L26)).

### What DeepInfer leaves out

The README ends its feature list with what a complete service needs and the release does not include: "A KV cache system", "VE/Prefill/Decode disaggregation (most required engine functionality is already implemented)" and "Load balancing across data-parallel replicas for both prefill and decode" ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L38-L44)). The deployment Q&A attributes the omission to coupling with DeepSeek's internal infrastructure and says the cache management and load-balancing code is "not yet fully open-sourced" ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L21)). What remains is an offline engine: it can run a model over a batch of prompts, hold caches in HBM and host memory, and replay windows. It cannot by itself run the online service described above.

Those missing pieces are not undescribed. The Q&A names four load balancers (prefill, decode, vision encoder and experts). It describes four prefill length tiers, compute quotas, a fitted quadratic cost model and a 32,768-token chunk budget. Prefill engines pull work while decode engines receive dispatched requests: a prefill engine can prepare a batch in spare time before its current step ends, while a decode engine holds a request until generation finishes ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L133-L161)). The decode balancer balances request count and total KV length; the vision balancer sends an image to the GPU with the fewest image patches; EPLB moves hot experts between GPUs ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L121-L151)). EPLB is included in the release's feature list and code. The load balancers that are not included are the ones across replicas for prefill, decode and the vision encoder; those parts, and their production tuning, are described by the Q&A rather than released.

| Part | In the report or deployment notes | In DeepInfer's release |
|---|---|---|
| V4.1 model, fused kernels, sampler | Reported, §3.2 | In the code |
| Paged block cache and per-sequence state cache | Reported, V4 §3.5.1; Q&A | In the code |
| SWA bounded replay | Reported, §3.2.2 | In the code |
| Engine types and prefill/decode hooks | Described as service roles | In the code |
| Persistent KV cache store | Reported, deployment Q&A | Not included |
| Vision, prefill and decode service | Reported, deployment Q&A | Not included; hooks only |
| Load balancers | Reported, deployment Q&A | EPLB in the code; prefill, decode and vision balancers not included |
| Online-serving wrapper | Described as the entrypoint | Not included |

*Status: README lines 38 to 44, the deployment Q&A and the code at the links above. "Not included" means the README lists the part as required and absent from this release.*

### SGLang and vLLM

SGLang and vLLM are general-purpose serving engines developed outside DeepSeek. Both added V4.1 support within days of the September release. Their posts report their own engineering and measurements: evidence that the design can be run by others, not DeepSeek disclosures or checks of DeepSeek's production figures.

The SGLang team and Miles, the reinforcement-learning system, published day-0 support on 10 September 2026. SGLang can place Engram's tables in host memory; dequantisation, gating and projection stay on the GPU. On four GB300 GPUs, host offload left 36% more room for KV cache at comparable decode throughput and time to first token, with all 28 greedy probes matching. Both bounded replay paths are opt-in; the encoder path excludes speculative decoding, and the decoder path does not support input logprobs or full prompt hidden-state capture. In paired tests, decoder replay raised prefill throughput by 1.56 times on eight H200 GPUs and 1.37 times on four GB300 GPUs; AIME 2026 pass@1 was 453 of 480 with replay off and on ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)).

vLLM's first post, on 7 October 2026, reports 1.9 times better low-concurrency performance and 5.3 times the throughput under a 150 tokens/s constraint since day 0. SWA bounded replay with CUDA graphs (pre-recorded GPU launches) for the trimmed layers cuts prefill computation by 30% to 40%; without the graphs, replay could be slower for short prompts. It integrates DeepSeek's MegaAttention, Mega-mHC, Mega-Gate and DeepSelect kernels and prefetches host-resident Engram rows during decode ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)).

The second post, on 23 October 2026, puts the model behind prefill/decode disaggregation and Wide-EP on one GB300 NVL72 rack. It reports 954,000 tokens/s per GPU at a P90 (90th-percentile) of 196 tokens/s per user, 7.9 times its single-node result. vLLM's decode throughput is within 6% of DeepInfer's published curves across batch sizes 8 to 256 at a 131,072-token context with `nextn=3`; its prefill follows DeepInfer's curve. The authors note DeepInfer's prefill curve used EP4DP4, 32 redundant experts and a 140-token replay on unstated hardware. The curves are not an engine-to-engine speedup ([vLLM](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)).

The traffic runs both ways: DeepInfer was built primarily on vLLM ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L104-L106)), and vLLM integrates kernels from DeepSeek's libraries. The report and Q&A state how DeepSeek's service is built; DeepInfer exposes the model-execution core; SGLang and vLLM show the surrounding service can be rebuilt from open parts. None substitutes for the others' evidence.

## The blueprint page

This page covers the serving choices for DeepSeek-V4.1-Flash and the numbers DeepSeek reports: the engine settings, the reported values, the path of one request, where one session's bytes go and what changed from V4. The report and notes describe the September model; chapter 30 finds the inference files unchanged through 1214.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in DeepInfer or the deployment notes | Value | What it sets | Status |
|---|---|---|---|
| Engine type | `NORMAL`, `PROMPT`, `COMPLETION` | Whether an engine prefills, decodes, or does both | In the code |
| Prefill parallelism | EP2 to EP8, DP2 to DP8 | Expert and data-parallel group size for reading prompts | Reported |
| Decode parallelism | EP64 to EP128, DP64 to DP128 | Wide-EP group size for writing answers | Reported |
| Vision encoder | Generally one per instance | Where image patches become embeddings | Reported |
| Tensor and context parallelism | Not used now | Extra ways to split a layer or a sequence | Reported |
| Engram parallel size | 8 in prefill; DP/EP size in decode | How many ranks split the host-memory tables | Reported |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `compact` | DeepInfer's decoder bounded-replay path | Reported, and in the code |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | 140 | Tokens kept for the decoder's replay | Reported, and in the code |
| `DEEPINFER_USE_NEXTN_DECODE` | 5 | Maximum DSpark draft length | Reported, and in the code |
| `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` | On by default | Overlaps CPU scheduling and post-processing with device execution | Reported, and in the code |

*Status: deployment values from the deployment Q&A; engine types and switches from `EngineType` and the README's feature list. `NORMAL` is the default engine type. The README gives 140 for the default V4.1 decoder suffix; the Q&A's cache-hit cap of *L* − 134 is a different quantity ([chapter 27](27-keeping-the-cache-for-days.md)).*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Active parameters per token | 8B in prefill; 16B in decode | V4.1 §1 |
| Global KV cache | 890 B per token, about 1/4 of V4-Flash | V4.1 §1, Figure 1 |
| Persistent KV cache | about 1/8 of V4-Flash | V4.1 §1, §3.2.1 |
| Persistent SWA | none; host DRAM pool from 10% of each machine's DRAM, TTL minutes | V4.1 §3.2.1 |
| Global KV lifetime | at least 72 hours | V4.1 §3.2.1 |
| Reuse-layer kernels | 15 in prefill; 11 in decode | V4.1 §3.2 |
| Stored SWA per sequence | 20 layers × 134 tokens × 528 B = 1,415,040 B | Deployment Q&A |
| Block KV store | about 100 PiB SSD; TTL 3 days agent, 7 days chatbot; 10+2 erasure coding | Deployment Q&A |

*Reported in the sections named. The stored-SWA row repeats the Q&A's product; "minutes", "10%" and "at least 72 hours" are DeepSeek's wording.*

### Order of steps

Status: stages and pools are reported in the deployment Q&A and V4.1 §3.2; the hit rule is in the Q&A; engine types and hooks are in the code. The steps describe one text request that misses part of its prefix.

1. **Match the prefix.** The entrypoint tokenises the request and matches a hash chain over metadata with the block KV store. A usable hit ends on a 128-token block and leaves the last 134 tokens uncached; if window state is missing at the block, the hit backs off one block.
2. **Encode the images.** A prefill machine routes each image to the vision-encoder GPU with the fewest patches; its embeddings join the prompt.
3. **Prefill the new tokens.** Encoder layers process the uncached suffix, replaying the last 128 cached tokens if the window missed. Layer 20 projects the decoder's store for every token; layers 21 to 39 run only on the short tail. The first token is sampled.
4. **Move and write the cache.** Block KV goes to 3FS; windows of the first 20 layers go to local host memory at 128-token boundaries. Active block KV is swapped into decode's HBM; both share the prefill-to-decode path.
5. **Decode the answer.** The decode engine adds one token per request per step, verifying DSpark drafts when used ([chapter 28](28-dspark-drafting-ahead.md)). Each step reads weights and caches; new block KV is written back.
6. **Return and keep.** Tokens stream to the client; when the request finishes, the engine frees its sequence and state. A later request with the same prefix can hit the kept cache, or the entry expires.

The same counts as formulas, for a million-token session and the service around it. Here 356 bytes is one entry with its index key ([chapter 11](11-fewer-bits.md)), 134 is the 128-token window plus 6 tokens of backtracking, and one Engram row is 256 FP8 numbers and 8 scale bytes ([chapter 14](14-engram.md)):

```text
one global entry     = 3 × 356 ÷ 2 + 356 = 890 B
1M tokens, global    = 890 × 1,048,576 = 933,232,640 B
V1 67B layout, 1M    = 389,120 × 1,048,576 = 408,021,893,120 B
40 active windows    = 40 × 128 × 528 = 2,703,360 B
20 stored windows    = 20 × 134 × 528 = 1,415,040 B
Reuse launches       = 30 × 11 = 330 decode; 30 × 15 = 450 prefill
Engram rows, a token = 2 × 24 × 264 = 12,672 B
```

The block summarises counts, not time; it leaves out the 10 non-Reuse layers (no count is reported), the vision encoder, load balancers and timings. V1 stopped at 4,096 tokens ([chapter 7](07-smaller-entries.md)), so its row compares layouts.

### Where the bytes go

| Part | Working | Bytes | Lives in |
|---|---|---|---|
| One token's global KV | 3 × 356 ÷ 2 + 356 | 890 | HBM while in flight; 3FS when kept |
| One million tokens | 890 × 1,048,576 | 933,232,640 | HBM or 3FS |
| Same length, V1 67B layout | 389,120 × 1,048,576 | 408,021,893,120 | not built: V1 stopped at 4,096 |
| One active window set, 40 layers | 40 × 128 × 528 | 2,703,360 | HBM |
| Stored window state, 20 layers | 20 × 134 × 528 | 1,415,040 | local host DRAM |
| One block of 128 tokens | 128 × 890 | 113,920 | one paged block |
| Engram rows read per token | 2 × 24 × 264 | 12,672 | host tables (202.8 GB), moved to GPU by RDMA |
| **One million-token session in HBM, global plus active windows** | 933,232,640 + 2,703,360 | **935,936,000** | HBM |

*Status: 890 B, 528 B and the 128-token window are reported; 389,120 and the 356 B parts are derived in chapter 11; the rest is arithmetic. An Engram row is 256 bytes of FP8 values and 8 bytes of scales (chapter 14). The V1 row is a comparison of layouts, not a released configuration.*

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Active parameters per token | 13B | 8B prefill; 16B decode |
| Prefill path | every layer on every prompt token | 20-layer encoder on all new tokens; decoder on a short tail; windows rebuilt by replay |
| Global KV cache | 3,514 B per token | 890 B per token |
| SWA in the persistent cache | cached at two positions; nearly half the bytes | no persistent copy; host DRAM pool for minutes; bounded replay on a miss |
| Vision encoder | Not described in V4's report | separate EPD stage |
| Engram | Not in V4 | two tables at layers 1 and 14, host-prefetched by RDMA |
| Reuse-layer kernel count | Not reported | 15 prefill; 11 decode |
| Inference framework | largely inherits V3's, with an on-disk heterogeneous cache | EPD service; DeepInfer released as an offline engine |

*Status: reported in the sections named; where V4's report is silent the cell says "not described" or "not reported". V4-Flash's 13B active parameters are from V4 §4.2.1; the per-token cache figures are from chapter 11.*

## The reader's check

Work out the global KV cache for a million tokens on DeepSeek-V4.1-Flash and compare it with DeepSeek-V1 67B's layout. Give bytes, decimal MB and MiB. You need:

- 890 bytes per token for V4.1's global KV cache ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1)).
- 389,120 bytes per token for DeepSeek-V1 67B's cache: 95 layers × 2,048 numbers × 2 bytes ([V1 report, §2.2](https://arxiv.org/abs/2401.02954); [chapter 7](07-smaller-entries.md)).
- 1,048,576 tokens in a million (2²⁰).
- 1 GB = 1,000,000,000 bytes; 1 GiB = 1,073,741,824 bytes.

Try it before reading on.

| Part | Working | Bytes |
|---|---|---|
| V4.1 global KV, one million tokens | 890 × 1,048,576 | 933,232,640 |
| V4.1, decimal MB | 933,232,640 ÷ 1,000,000 | 933.23 MB |
| V1 67B cache, same length | 389,120 × 1,048,576 | 408,021,893,120 |
| V1 67B, decimal GB | 408,021,893,120 ÷ 1,000,000,000 | 408.02 GB |
| **V1 ÷ V4.1** | 408,021,893,120 ÷ 933,232,640 | **437.2** |

*Calculated from the two per-token figures and 1,048,576 tokens.*

The answer is 933,232,640 bytes: 933.23 MB, or exactly 890 MiB (890 × 2²⁰). The V1 layout would need 408.02 GB, 437 times as much, matching chapter 7's 408 GB; V1 stopped at 4,096 tokens, so this compares layouts. The figure covers global KV only, leaving out the 40 active windows (2,703,360 bytes) and the weights.

**A second check.** Suppose a prompt of 131,072 tokens arrives, 1,024 blocks of 128. The deployment notes cap a hit at *L* − 134 tokens and require a hit to end on a block boundary. What is the largest usable hit, the suffix length, and the global KV added by a 500-token answer? The cap is 131,072 − 134 = 130,938. The largest multiple of 128 below it is 130,816, which is 1,022 blocks, so the hit is 130,816 tokens and the suffix is 131,072 − 130,816 = 256 tokens. A 500-token answer needs 499 decode steps; their 499 entries add 499 × 890 = 444,110 bytes. If window state for the hit is missing, the hit backs off one more block to 130,688 and 128 cached tokens are replayed, which is [chapter 27](27-keeping-the-cache-for-days.md)'s subject ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L243-L245)).

## What isn't public

- **The code for the cache store.** The deployment Q&A describes a dedicated 3FS cluster, a hash-chain match over metadata, 3FS garbage collection and write-back validation, but the README lists a KV cache system as not included ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L38-L44)). The notes give neither the hash construction, the block layout on disk nor the validation code.
- **The service that separates prefill from decode.** The README lists VE/Prefill/Decode disaggregation as not included, adding that most required engine functionality is already implemented, and the engine docstring says the release has no online-serving wrapper ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L38-L44), [code](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/engine/llm_engine.py#L141-L142)). The code has `PROMPT` and `COMPLETION` engine types and save and send hooks, but no transport that carries a request and its KV between pools; how requests are handed over and retried isn't given.
- **The load balancers and their fitted constants.** The README lists load balancing across data-parallel replicas as not included, and the Q&A says that code is not fully open-sourced ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L38-L44), [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L21)). The Q&A gives the shape of all four balancers, four prefill tiers, a quadratic cost model and EPLB's published prefill/decode settings (four or one redundant experts per GPU, 100- and 1,000-step windows, reassignment every 1,000 or 10,000 steps). It does not give the data-parallel balancers' fitted coefficients or routing code, nor the remaining production settings. It reports about 80% of a perfectly balanced offline benchmark, without details ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L121-L155)).
- **The 15 and the 11 kernels.** The report gives the two counts and names the libraries, but lists neither set and does not explain the four-kernel difference. vLLM's and DeepInfer's kernel paths are their own, not DeepSeek's production trace; the count cannot be checked kernel by kernel ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)).
- **The fleet behind the 155 trillion tokens a day.** DeepSeek reports that volume for one cluster and gives a practical prefill-to-decode GPU ratio near 1:1 ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L17), [#L89-L91](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L89-L91)). It gives no GPU count behind that figure, no TTFT or tokens-per-second targets, no production hit rates and no energy use.

## Next

The service keeps a compressed prefix on a 3FS cluster for days, its window state in host DRAM for minutes and its active state in HBM for the life of a request, and rebuilds a missing window from the last 128 tokens. What happens when a later turn finds the prefix but not the windows, how long each store keeps entries, and what replay costs in quality: [chapter 27](27-keeping-the-cache-for-days.md) takes up the cache's lifetime.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.2, §2.3, §2.4.2, §3.1.3, §3.2, §3.2.1, §3.2.2, Figures 1 and 2 | Causal encoder-decoder, EPD, kernel counts, cache placement, Engram prefetch, active parameters | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.5.1, §4.2.1 | V4's hybrid KV layout, state cache, V4-Flash's 13B active parameters | `deepseek2026v4` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) | Released engine, scope, feature list, defaults, benchmark configurations | `deepseek2026deepinfer` |
| [DeepInfer deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md) | EPD and parallelism, Engram placement, cache store, load balancers, TTLs, async scheduling | `deepseek2026deployqa` |
| [PagedAttention](https://arxiv.org/abs/2309.06180), §1, §2.2, §2.3, §4.1, §4.2 | Prefill and decode, batching, paged KV cache and its waste measurements | `kwon2023paged` |
| [DistServe](https://arxiv.org/abs/2401.09670), §1, §2.1, §2.3, §3.1 | Phase bottlenecks, interference, the case for disaggregation | `zhong2024distserve` |
| [SGLang and Miles add day-0 support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | Outside implementation: host Engram, both replay paths, measured gains and limits | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Outside implementation: replay with CUDA graphs, kernels, Engram prefetch, measurements | `vllm2026v41` |
| [Serving DeepSeek-V4.1-Flash at scale](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) | Outside P/D and Wide-EP, comparison with DeepInfer, decode-step scaling | `vllm2026pd` |
| [DeepSeek-V3/R1 inference system overview](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | Earlier prefill-decode split and its load balancers, the system V4.1 inherits | `deepseek2025infra` |
| [DeepSeek-V1 report](https://arxiv.org/abs/2401.02954), §2.2 | V1 67B's grouped-query attention, basis of 389,120 bytes per token | `deepseek2024llm` |
