# 27. Keeping the cache for days

*Part VI, Serving. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

An agent fixing a bug reads a repository, runs a test, reads the failure and tries again. Each step adds a little text and sends nearly all the earlier tokens again. A cache turns that repeated reading into a short append. This chapter follows what a service keeps after a request ends: what V4 stored, why its short windows took nearly half the space, and how DeepSeek-V4.1-Flash keeps global entries for 72 hours or more while windows live in host memory for minutes. It ends with what happens when a window is gone: SWA Bounded Replay, its cost, and the evidence that it barely changes answers.

**New to this?** Read from the top. It uses the sliding window from [chapter 8](08-fewer-entries.md), the decoder replay from [chapter 9](09-reading-with-half-the-network.md), and the request path from [chapter 26](26-running-the-model.md); each term is recalled where it first appears.

**Already know prefix caching?** Start at [the blueprint page](#the-blueprint-page) for the tiers, counts and settings, or at [where the eight comes from](#where-the-eight-comes-from) for the arithmetic. The first gives the tiers and settings; the second the arithmetic.

## The problem

Suppose an agent's conversation has reached 180,000 tokens and its latest tool output adds 300 (illustrative numbers). **Prefill** reads the prompt and fills the attention cache; **decode** writes the answer. Without a stored cache, the next turn prefills 180,300 tokens. With a usable stored prefix, most of that reading is skipped, and the work falls to the new tokens plus a bounded replay. V4.1 serves that saving with a compressed global cache and a 128-token window in every layer.

Two kinds of state do the remembering. **Global KV** is the compressed long-range store: main keys and values plus the keys that an indexer scores. Most layers share entries through Compressed Sparse Attention 2 (chapters [8](08-fewer-entries.md) and [10](10-fewer-layers-that-store.md)); the store spans the whole context. **SWA KV** is the local window: each of the 40 layers keeps keys and values for its last 128 tokens, in full, so a query reads its close neighbours without scoring the whole context (chapter 8). A **prefix cache** keeps either kind so a later request with the same opening tokens reuses it.

The two kinds have different reuse patterns, and that is the whole problem. Global entries have a long tail: the same prefix can be wanted again after a tool call, after lunch or after a weekend. A window is tied to the moving end of the conversation. V4.1's report says SWA KV is reused only "within a narrow, minute-scale window inside an active session" and "becomes dead once the session ends or the next turn begins" ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). Yet in the V4 deployment SWA KV accounted for nearly half of the persistent cache. It was kept at just two positions, the end of the prompt and the end of the output. Windows saved for continuity were given the same days-long shelf as global state.

Keeping the windows is expensive; dropping them is too. An exact rebuild at layer *l* needs a full window from layer *l* − 1, which needs one from *l* − 2, and so on down the stack. The report puts the exact span at L × n_win tokens; with L = 40 and n_win = 128 that is 5,120 (calculated). V4's report set that out as the price of its Zero SWA Caching option ([V4 report, §3.5.2](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS2)); V4.1's report says the cost "proved prohibitive in production deployments" ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). V4.1 gives each kind of state the lifetime it earns: global KV stays on SSD for at least 72 hours; the encoder's SWA windows move to a host DRAM pool with a time to live (TTL) of minutes. When a window has expired, a bounded replay recomputes only the last 128 tokens and accepts an approximate result.

Three problems follow, and the chapter takes them in turn.

- **Two lifetimes in one cache.** Global entries earn days on SSD; windows are useful for minutes. V4 governed both with LRU eviction and sized its SSD so both stayed over 72 hours under typical workloads.
- **The capacity bill for windows.** SWA KV was nearly half of V4's persistent cache. Saving it at every possible hit boundary would cost more than ten times the global KV storage, by vLLM's estimate ([vLLM, §SWA bounded replay](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash#swa-bounded-replay)). V4 stored only two checkpoint positions per request, and even those added up.
- **The bill for recomputing them.** Exact recovery cascades through the layers: 40 × 128 = 5,120 token positions against bounded replay's 128. The shorter replay is cheap enough to run on a miss; it is not the exact window.

## How it works

Figure 27.1 maps the three storage tiers of V4.1's cache and the lifetime each gives its contents. The sections below follow the same order: the two kinds of state, what V4 kept on disk, what V4.1 keeps instead, and the replay that makes the shorter lifetimes safe.

![Figure 27.1. Three cards side by side show V4.1's cache tiers, with a log-scale lifetime chart beneath. Left, GPU HBM holds the live request: global KV at 890 bytes per token and SWA windows of 40 layers × 128 tokens × 528 bytes, 2.7 MB, until the request ends. Centre, host DRAM holds the first 20 layers' encoder SWA windows at 128-token boundaries: 20 × 134 × 528 bytes = 1,415,040 bytes per stored sequence, 10% of each machine's DRAM, one copy, remote hits pulled over a 400G VLAN, TTL minutes with no number given. Right, SSD on 3FS holds global block KV, main KV plus indexer K, readable by any prefill machine, for at least 72 hours; the Q&A gives TTLs of 3 days for agent and 7 days for chatbot traffic, with GC reclaiming by LRU under a disk watermark. A note says V4 kept both kinds on SSD and both stayed over 72 hours in typical workloads, while V4.1 keeps only global KV there. The chart runs from 1 minute to 7 days: a dashed orange schematic band covers the minutes region only, a blue agent-traffic bar runs to 72 hours labelled at least 72 h, and a green chatbot bar runs to 7 days. HBM is not plotted because it lives for the request.](figures/27-1-three-tiers.svg)

*Figure 27.1. What V4.1 keeps in GPU memory, host memory and SSD, and for how long.*

### Two kinds of cache, two lifetimes

A request's working cache lives in GPU HBM while it runs: the global KV for the prompt and a 128-token window in every layer. The 20 decoder windows exist only for that request's decode steps. The persistent cache is the copy written to slower storage so a later request can skip a shared prefix; the report says it is always on SSD or in host memory ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [§6](https://arxiv.org/html/2609.19969v1#S6)). V4.1 splits that side by what state is worth.

The case for keeping global KV rests on reuse after a gap. DualPath, a February 2026 serving paper, reports a coding-agent trace: mean 157 rounds, average context 32.7k tokens, mean append 429, a 98.7% KV cache hit rate ([DualPath, §3](https://arxiv.org/html/2602.21548v1#S3)). That is DualPath's own trace, not a DeepSeek measurement; the 98.7% is the share of each prompt that repeats earlier context. A global entry that survives a night therefore has a use; a window from the same prefix usually does not.

A window's value is local in time: it helps the next query in the same turn, then the conversation moves on. V4.1's report says encoder windows are kept for minutes in a host memory pool; the deployment Q&A gives global block KV a TTL of 3 days for agent traffic ([§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1); [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L187)). The next two sections take the two kinds apart.

### What V4 kept, and why windows took nearly half

V4's report separates on-disk storage into compressed entries and SWA windows. The compressed CSA and HCA entries are all stored; a prefix hit reads them to the last complete compression block and recomputes the uncompressed tail ([V4 report, §3.5.2](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS2)). For SWA, uncompressed and present in every layer, it lays out three strategies.

| Strategy in V4's report | What it stores | On a hit | Cost |
|---|---|---|---|
| Full SWA caching | SWA KV for every token, in every layer | Reads the stored entries for the last n_win tokens; no recomputation | Write-heavy and unbalanced; only a small part is read |
| Periodic checkpointing | The last n_win SWA entries every p tokens | Loads the latest checkpoint; recomputes the tail | Trades storage against recomputation |
| Zero SWA caching | No SWA KV | Recomputes the last n_win × L tokens exactly | Most computation; no SWA storage |

*Reported in V4 §3.5.2. The report says storing every token's SWA KV would be about 8 times the volume of the compressed CSA and HCA entries.*

The report does not pick one for all deployments: it says the choice depends on the deployment ([V4 report, §3.5.2](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS2)). V4.1's report then describes what the V4 deployment actually did. Global KV and SWA KV were managed independently under LRU eviction. Global KV was stored in its entirety, and a hit reused the whole prefix. SWA KV was cached at two positions, the end of the prompt and the end of the output, so that regeneration and multi-turn sessions could resume from that point. In that deployment, the report says, SWA KV "accounts for nearly half of the persistent KV cache capacity" ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)).

Nearly half is an observation about that deployed policy, not a derivation from the size of one window. The report gives no byte total, but it explains the pressure: the windows are uncompressed, in every layer, and the overhead is especially large in multi-turn conversations with short turns. Each short turn moves the window's end while adding few new global entries, which is this book's reading of why. vLLM's estimate of more than ten times global KV storage applies to saving windows at every possible hit boundary, a different policy ([vLLM, §SWA bounded replay](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash#swa-bounded-replay)); the two numbers should not be subtracted from one another.

Keeping the windows was expensive and poorly matched to their reuse. Dropping them was the other option. Zero SWA Caching would need a full forward pass over L × n_win tokens, and V4.1's report says that cost "proved prohibitive in production deployments" ([§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). V4.1's task was narrow: keep global KV long, shorten the life of windows, and make a window miss cheap.

### What V4.1 keeps, and for how long

V4.1's report makes two changes. SWA KV leaves the persistent cache and goes to a distributed memory pool provisioned from 10% of host DRAM on each machine. The pool is far smaller in aggregate capacity, the report says, but its short TTL, "only minutes", recycles expired entries at once; this turnover serves the vast majority of concurrent active sessions. Global KV stays in the persistent cache with "a guaranteed lifetime of at least 72 hours" ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). The guarantee covers global KV only; no window is promised for days.

The deployment Q&A places the tiers. The global store is the paged block KV cache, "main KV + indexer K", on a dedicated 3FS cluster rather than in local host memory, so every prefill machine can hit any prefix ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L169)). The 3FS file system provides roughly 100 PiB of SSD for the KV cache, with a TTL of 3 days for agent traffic and 7 days for chatbot traffic; a GC worker reclaims under LRU below a disk watermark ([deployment Q&A, TTL](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L187), [GC](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L115)).

The Q&A also details the host tier. The SWA cache lives in local host memory, in a state cache separate from paged blocks; each sequence has one fixed-size slot. Only the first 20 layers' windows are stored. The rest of the slot is a dropped region for the decoder's own windows, recovered by prefill recomputation, and for compression boundary state ([deployment Q&A, SWA KV cache](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L217)). The stored size is 20 layers × 134 tokens × 528 bytes = 1,415,040 bytes per sequence ([same section](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L223)).

The Q&A's store rule follows a 128-token grid. A window is stored only at multiples of 128. After prefill, the service reserves one token, rounds down to a multiple of 128, and stores nothing if a full 128-token unit is not left. During decode, the window is copied on device each time it crosses a 128-token boundary, and the final store takes the most recent completed copy, rounded down; it can overshoot by at most 5 tokens, absorbed by 6 extra ring-buffer positions ([store rule](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L219)).

The Q&A fits the report's "distributed memory pool" to local host memory with one copy and remote fetch. An in-memory directory, partitioned by key across the Entrypoint machines, records which machine holds a window; a hit on a machine without it pulls the window over a 400G VLAN ([cross-machine](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L231)). The report's 10% is the per-machine DRAM share; the Q&A does not restate it, and neither source gives the exact TTL in minutes.

The Q&A's hit policy has two parts. The global block KV is queried first, giving a hit length L1 that is a multiple of 128 and no more than L − 134: 128 tokens of window plus 6 positions of speculative backtracking. If a stored SWA window exists in the range L1 − 128 to L1, the hit length is L1; otherwise it is L1 − 128, and the last 128 tokens are recomputed ([hit policy](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L245)). So a cache hit is not one yes or no; the gap between a global hit and a window hit is what the next section handles.

Tiering KV caches is not a V4.1 invention. Mooncake, a 2024 serving system built for Kimi, pooled CPU DRAM and SSD into a disaggregated KVCache with paged blocks, prefix hashes and LRU eviction ([Mooncake, §3](https://arxiv.org/html/2407.00079v1#S3)). 3FS, DeepSeek's distributed file system, lists KVCache among its inference workloads ([3FS README](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md?plain=1#L17)). V4.1's distinctive move is the lifetime split and the bounded replay that makes dropping windows affordable.

### Exact rebuild and bounded replay

The exact rebuild is the baseline. SWA dependencies accumulate with depth; restoring each of an L-layer model's L windows, each covering the last n_win tokens, takes the last L × n_win tokens. For V4.1's 40 layers, 40 × 128 = 5,120 token positions (calculated). The decoder's separate bound is (L/2) × n_win = 20 × 128 = 2,560 ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)); chapter 9 counts that cascade layer by layer.

**SWA Bounded Replay** breaks the cascade at a chosen point. It replays only the most recent n_win tokens and clips every window to the replay segment: for a replay starting at *s*, a query at *i* attends to keys in [max(*s*, *i* − *W* + 1), *i*], with *W* the window ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). The first replayed token sees only itself, and only the last sees all 128. The state is approximate by construction.

The encoder-side version runs when a prefix hits global KV but its stored encoder windows are missing. It replays the last 128 tokens of the cached prefix with the uncached suffix. Those tokens regenerate SWA only; cached global KV is reused without recomputation or overwriting, while the suffix builds both global KV and SWA. Because the replayed prefix is approximate, suffix states depend on the hit position and are "not mathematically identical across positions" ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). The report says evidence shows this "barely compromises response quality".

The decoder-side version runs at every prefill. Decoder global KV is projected from the encoder's final hidden state, so global work can stop at the encoder; only the decoder's own SWA KV, needed by the first decode steps, forces more work. Rebuilding it exactly would run 20 decoder layers over the last 2,560 prompt tokens. Bounded replay instead runs those layers over the last 128 tokens under the same clipping, uses the encoder outputs as input, and gives the windows to decoding only. They never enter the prefix cache ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). The report describes the effect as "nearly halving total prefill computation" and says the result is "not mathematically equivalent" to a full decoder pass.

![Figure 27.2. Two stacked panels compare the replay span of an exact SWA rebuild and bounded replay. Each cell is one 128-token window, counted back from the right-hand boundary; bars are to scale in windows. Top, encoder: an exact rebuild is a grey bar of 40 windows, 40 × 128 = 5,120 tokens, with the most recent window orange; bounded replay is that orange window alone, 128 tokens. A dashed line marks the hit boundary, with the new suffix beyond. Bottom, decoder: the dashed line marks the end of the prompt and the new output beyond it; an exact rebuild is 20 windows, 20 × 128 = 2,560 tokens, while bounded replay is the last 128 tokens through the 20 decoder layers, for decoding only, never entering the prefix cache. Notes say encoder replay rebuilds SWA only, reusing cached global KV without recomputation or overwriting, and every window is clipped at the replay start. The legend identifies grey cells as earlier windows in the exact span, orange as tokens actually replayed, and the dashed line as the boundary. Formulas are reported in V4.1 §3.2.2; counts are calculated for L = 40 and n_win = 128. The diagram shows the span, not a layer-by-layer schedule.](figures/27-2-replay-spans.svg)

*Figure 27.2. The span an exact SWA rebuild replays, against the 128 tokens bounded replay uses.*

| Replay | When it runs | Tokens replayed | What is rebuilt | Cached afterwards |
|---|---|---|---|---|
| Encoder SWA bounded replay | A prefix hits global KV but misses its stored encoder windows | Last 128 tokens of the hit prefix, with the uncached suffix | SWA for the replayed prefix; suffix global KV and SWA | Not stated; cached global KV is left untouched |
| Decoder SWA bounded replay | Every prefill | Last 128 tokens of the prompt through the 20 decoder layers | Decoder SWA for decoding | Never enters the prefix cache |

*Reported in V4.1 §3.2.2; the first row's last cell records an absence, not a finding.*

Both are approximations. The encoder replay changes the global KV computed for the suffix; the decoder replay changes the last 128 hidden states and the windows built from them. Three things keep the error from being arbitrary: only local windows are clipped, with global KV and indexer keys reused; the effective reach of a stack of windows is smaller than the nominal 128 × 20 (PowerAttention, cited at [§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2), and set out in chapter 9); and the model is trained with the same cut. None of this bounds the error; the report gives none.

Deployed bounds differ slightly from the report's 128. SGLang and vLLM both describe a 128-token replay ([LMSYS, §4](https://www.lmsys.org/blog/2026-09-10-deepseek-v41#4-swa-bounded-replay); [vLLM, §SWA bounded replay](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash#swa-bounded-replay)). DeepInfer's README gives `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` for its default V4.1 settings, covering the window plus the maximum backtracking length ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L25)); its code asserts the same inequality ([`model_runner.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L114-L120)). The Q&A's hit bound uses 134 tokens, 128 plus 6 positions for speculative backtracking ([hit policy](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L245)). The extra positions are headroom for withdrawn draft tokens; the window itself is 128 in every account. This chapter uses the report's 128.

### Training with the replay in mind

The report's only statement about training for the approximation comes at the end of the decoder paragraph. It says that, for added safety, it additionally simulates "the same replay during post-training for train-aware adaptation" ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). The same replay, in that sentence, most naturally means the decoder bounded replay it has just described. Whether encoder replay is simulated too is not said.

Training with full windows would show the model only exact local states; a model tested with clipped windows would be reading states it never saw. Simulating the cut during post-training makes training and service match, so the model learns to use the approximate window. This is the book's reading of "train-aware adaptation", not a mechanism the report spells out. [Chapter 24](24-post-training-v41.md) covers fine-tuning, reinforcement learning and on-policy distillation; the report does not say which stage included the simulation.

No measurement is attached. The report gives no share of examples, hit positions, stage or cost, and does not compare checkpoints trained with and without replay. The outside posts evaluate released checkpoints and do not describe training with replay. The evidence for the adaptation is therefore DeepSeek's assertion and the outside tests.

### A session across days

Figure 27.3 puts the tiers through a session with five visits. The times are illustrative; the mechanics come from the report and the Q&A.

![Figure 27.3. An illustrative five-visit agent session runs left to right, with times t = 0, t = 2 min, t = 25 min, t = 18 h and t = 90 h. Turn 1, a new prompt, runs full prefill, writes global KV to SSD and the first 20 SWA layers to the host pool, and runs decoder replay. Turn 2, at 2 minutes, hits global KV and the host SWA pool and reads only the new suffix; decoder replay still runs. Turn 3, at 25 minutes, hits global KV on SSD but misses the host window, so encoder replay rebuilds the last 128 tokens of the hit prefix and decoder replay runs. Next morning, global KV is still on SSD within 72 hours, but host windows are gone, so both 128-token replays run. On day 4, at 90 hours, the example is past the Q&A's 3-day agent TTL; global KV may be reclaimed, and full prefill rebuilds both tiers. Below, a pale orange band shows host SWA alive at turn 2 and gone by turn 3; a blue band shows global KV on SSD through next morning, dashed past the agent TTL. Notes call the timings illustrative; the report gives no numeric host TTL and the example assumes expiry or another machine; decoder SWA is rebuilt every prefill and never cached.](figures/27-3-session-timeline.svg)

*Figure 27.3. An illustrative agent session: a global hit can outlive the window it needs.*

Visit 1 is a new prompt. Prefill reads it and fills HBM; the service writes the global block KV to SSD and the first 20 layers' windows to the host pool at 128-token boundaries. The decoder's windows are rebuilt by bounded replay, which runs at every prefill, and are not stored.

Visit 2, two minutes later, is the easy case. Global KV hits on SSD and the host pool still has the encoder windows, locally or on another machine over the VLAN. Only the new suffix is read; the decoder's last-128 replay still runs.

Visit 3, 25 minutes later, is the case the design is built for. Global KV still hits; the host window does not. This example assumes its minutes-scale TTL has expired, or that the request has moved to a machine without a copy. The hit is shortened by one 128-token block; encoder replay rebuilds the last 128 tokens of the hit prefix with the suffix, and decoder replay runs again. The answer proceeds with approximate windows instead of a full re-read.

Visit 4 comes the next morning, 18 hours later. The global entry is inside the report's 72-hour floor and the Q&A's 3-day agent TTL, so it still hits; the host window, with its minutes TTL, is gone, and both replays run. Visit 5 is on day 4, at 90 hours. That is past the agent TTL; the global entry may have been reclaimed, and the example assumes it has. The request pays a full prefill and writes new entries. Only the reported TTLs are real; the gaps are illustrative.

### Where the eight comes from

The report states the persistent saving as a product of two factors under identical workloads. Removing SWA KV from the persistent cache "almost halves its size"; the global KV that remains is "further compressed to 1/4 of V4's footprint through architectural and precision optimizations" ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). Let α be SWA's share of V4's persistent footprint. V4's global share is then 1 − α, and V4.1's total is (1 − α) × 1/4. The report says α is nearly half; with α = 0.5, the product is 1/2 × 1/4 = 1/8 (calculated).

| Part of the persistent cache | V4 share | V4.1 share | Working |
|---|---|---|---|
| Global KV | 0.50 | 0.125 | 0.50 × 1/4 |
| SWA KV | 0.50 | 0 | Removed from the persistent cache |
| **Total** | **1.00** | **0.125** | **≈ 1/8** |

*Calculated from the report's two factors with SWA's share set to 0.5, the midpoint of "nearly half". The shares are approximate; the report gives no measured value for α.*

Because "nearly half" is not a number, the 1/8 is a reconstruction rather than an identity. If SWA were 48% of V4's persistent cache, the remaining global share would be 0.52 and 0.52 × 0.25 = 0.13, about 1/7.7; at 52%, 0.48 × 0.25 = 0.12, about 1/8.3 (calculated). The report's "roughly 1/8" fits. It attaches the ratio to identical workloads, so this is a comparison, not a constant for all traffic.

The two quarter-sized figures in the report should not be run together. The 890 bytes per token is the global KV cache footprint of V4.1-Flash, "always in HBM", about 1/4 of V4-Flash's corresponding global footprint ([V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1), [§6](https://arxiv.org/html/2609.19969v1#S6)). It shares the global compression behind the 1/4 factor, but is an HBM rate, not a persistent-store rate. The report gives no bytes-per-token figure for the SSD cache. Multiplying 890 bytes by the 1,048,576-token maximum in the 1214 configuration gives 933,232,640 bytes, about 933 MB (calculated), for the global HBM cache of a full-length context ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L43)); it says nothing about SSD.

### What the outside tests found

DeepSeek's evidence for the approximation is qualitative. The encoder section says its experimental evidence confirms the replay "barely compromises response quality"; the decoder section says the impact is "negligible" ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). No metric, benchmark, sample size or worst case is published. The limitations section adds that approximate state reconstruction "may still cause capability degradation in untested boundary cases", with particular attention to "SWA state reconstruction at cache-resumption boundaries" ([§6](https://arxiv.org/html/2609.19969v1#S6)).

The SGLang team, on the LMSYS blog, implemented both sides. Its encoder path keeps the prefix cache to compressed KV and indexer keys and recomputes the cached prefix's final 128 tokens on a hit; its decoder path runs layers 0 to 20 over all tokens and layers 21 to 39 over at most the last 128. Both are opt-in. Encoder replay excludes speculative decoding; decoder tail-only computation does not support input log-probabilities or full prompt hidden-state capture ([LMSYS, §4](https://www.lmsys.org/blog/2026-09-10-deepseek-v41#4-swa-bounded-replay)).

For quality, SGLang reports a paired AIME 2026 evaluation on four GB300 GPUs: 453 correct samples out of 480 with replay off, and the same 453 of 480 with it on ([LMSYS, §4.3](https://www.lmsys.org/blog/2026-09-10-deepseek-v41#43-correctness-boundaries-and-results)). This is a decoder-side comparison. It counts correct samples, not identical answers, and no paired encoder-side accuracy result is given.

The vLLM team implemented both sides as well. On an encoder-side hit of length H it reruns tokens [H − 128, H), clipping at s = H − 128 and caching only global KV. The feature is on by default. For accuracy it reports benchmarks "including GSM8K and GPQA" with "no meaningful accuracy difference (gaps within about 1.5 standard errors)" ([vLLM, §Accuracy and performance results](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash#accuracy-and-performance-results)). It gives no scores, sample sizes or standard errors; with CUDA graphs it sees a 30% to 40% cut in prefill computation, while without them launch overhead can make replay slower on short prompts ([vLLM, §SWA bounded replay](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash#swa-bounded-replay)).

| Team | Engine and setup | Comparison | Reported |
|---|---|---|---|
| SGLang team | SGLang, 4× GB300; decoder-side replay | AIME 2026, replay off against on | 453 of 480 correct each; same pass@1 |
| vLLM team | vLLM, GB200, single request, prefix caching off | Prefill time with replay off, on eagerly, and on with CUDA graphs | With graphs 30% to 40% less prefill computation; without, up to 12% slower at 1K on DEP2 |
| vLLM team | vLLM; benchmarks including GSM8K and GPQA | Accuracy, replay off against on | No meaningful difference; gaps within about 1.5 standard errors |

*Reported in LMSYS §4.3 and vLLM's "SWA bounded replay" and "Accuracy and performance results". The 453/480 comparison is decoder-side; neither post reports a paired encoder-side accuracy test.*

Three limits apply. The teams test their own implementations on their own hardware, not DeepSeek's service, and the engines cut the layers differently. The AIME comparison is decoder-side, and vLLM does not say which switches were on for its accuracy tests. Both leave small differences open: vLLM reports gaps within about 1.5 standard errors and publishes no scores or sample sizes. The tests support the report's qualitative claim; they do not make it a measured error rate.

## The blueprint page

This page covers the three cache tiers V4.1 uses, the two bounded replays and their counts, the settings DeepInfer exposes, and what changed from V4. The model has a released `config.json`; service settings come from the V4.1 report and the deployment Q&A, and the DeepInfer switches from its README and code.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting | Value | What it controls | Status |
|---|---|---|---|
| `sliding_window` | 128 | Per-layer SWA window, n_win | Reported, and in the code |
| `num_hidden_layers` | 40: 20 encoder and 20 decoder | L, and how many windows a full rebuild crosses | Reported, and in the code |
| Host pool provision | 10% of each machine's host DRAM | Capacity of the window tier | Reported |
| Host SWA TTL | Minutes; no number given | Lifetime of a stored window | Reported |
| Global KV retention | At least 72 hours; TTL 3 days agent, 7 days chatbot | Lifetime of the global block KV | Reported |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | `compact` | Turns on decoder bounded replay | Reported, and in the code |
| `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS` | 140 | Retained suffix in DeepInfer's default V4.1 setting | Reported, and in the code |

*Code: [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L27), [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L59). Report: V4.1 §3.2.1, §3.2.2, §4.2.1; deployment Q&A, "KV cache storage". DeepInfer switches: [README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L25), [`model_runner.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L114-L120). The window is 128; 134 and 140 add backtracking room.*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Global KV in HBM, per token | 890 bytes; about 1/4 of V4-Flash's global footprint | V4.1 §1, §6 |
| Persistent KV cache footprint, same workload | About 1/8 of V4-Flash | V4.1 §3.2.1 |
| SWA share of V4's persistent cache | Nearly half | V4.1 §3.2.1 |
| V4.1 global KV retention | Guaranteed at least 72 hours | V4.1 §3.2.1 |
| 3FS SSD capacity for the KV cache | Roughly 100 PiB | Q&A, block KV cache |
| 3FS TTL, agent and chatbot | 3 days; 7 days | Q&A, block KV cache |
| Stored SWA record | 20 layers × 134 tokens × 528 B = 1,415,040 B per sequence | Q&A, SWA KV cache |
| Longest prefix hit under truncation | L − 134 | Q&A, KV cache hits |
| Recommended KV-store server | 20 × 30.73 TB SSDs; at least 40 GB/s read and 5 GB/s write; capacity for 24 hours | Q&A, cluster and storage |

*Reported in the locations named. Only the first four rows are from the V4.1 report; the rest are the Q&A's description or recommendation. The 24-hour recommended capacity and the 3-day and 7-day TTLs sit in the same Q&A and are not reconciled.*

### Order of steps

Status: reported, from V4.1 §3.2.1, §3.2.2 and the deployment Q&A. Steps 3 to 5 use the Q&A's store and hit rules; replay counts and layers are in the report. No store code is in the released DeepInfer tree.

1. **Prefill and replay.** Read the new tokens with the encoder. At every prefill, run the last 128 tokens through the 20 decoder layers under clipped windows for decoding.
2. **Write global KV.** Store the global block KV, main KV and indexer K, in the 3FS cluster; decode's new global KV is written too.
3. **Write encoder SWA at a 128 boundary.** Store the first 20 layers' windows at a multiple of 128 tokens: after prefill reserve one token and round down; during decode copy the window at each boundary and take the last completed copy.
4. **Match a later prefix.** Find the global block hit L1, a multiple of 128 and at most L − 134. If a stored SWA window exists for L1, keep hit length L1; otherwise use L1 − 128.
5. **Recover a window miss.** If global KV hits but encoder windows miss, replay the last 128 tokens of the cached prefix with the new suffix, reusing cached global KV without recomputation or overwriting. If global KV misses, prefill from the longest shared prefix.
6. **Keep the decoder out of the cache.** Decoder SWA is never cached; it is rebuilt at every prefill.
7. **Reclaim.** Let host windows expire after minutes and recycle them; let 3FS GC reclaim global entries under LRU at a disk watermark, with the agent and chatbot TTLs.

The same counts as formulas, where *P* is the persistent footprint under one workload, *α* is SWA's share of V4's persistent cache, *L* = 40, *n*_win = 128, *s* is the first replayed position and *i* is a query position:

```text
Global KV in HBM               890 B per token; about 1/4 of V4-Flash's global KV
Persistent footprint           P(V4.1) ≈ (1 − α) · P(V4) · 1/4,  α ≈ 0.5
Persistent ratio               ≈ (1/2) × (1/4) = 1/8
Encoder exact replay span      L × n_win = 40 × 128 = 5,120 tokens
Encoder bounded replay span    n_win = 128 tokens
Decoder exact replay span      (L/2) × n_win = 20 × 128 = 2,560 tokens
Decoder bounded replay span    n_win = 128 tokens
Clipped window                 query i reads max(s, i − n_win + 1) to i
Stored encoder SWA record      20 × 134 × 528 B = 1,415,040 B per sequence
Decoder SWA in prefix cache    none; rebuilt at every prefill
```

The first line is the HBM global figure, not an input to the 1/8. The replay lines count token positions, the report's unit: a straight replay of that span through the relevant layers. The Q&A writes the clipped range with 127.

### What the cache holds

| Tier | What it holds | Unit | Lifetime |
|---|---|---|---|
| GPU HBM | The live request: global KV, all 40 SWA windows, in-flight state | 890 B per token global; 40 × 128 × 528 B = 2.7 MB of windows | While the request runs |
| Host DRAM, per machine | Encoder SWA windows, first 20 layers, at 128-token boundaries | 20 × 134 × 528 B = 1,415,040 B per stored sequence; one copy | Minutes |
| SSD, 3FS cluster | Global block KV: main KV + indexer K | Bytes per token not published | At least 72 h; agent TTL 3 days, chatbot TTL 7 days |

*Status: the HBM and host rows are reported in V4.1 §3.2.1 and the Q&A; the 2.7 MB HBM total is calculated as 40 × 128 × 528 B = 2,703,360 B. No SSD bytes-per-token value is published; 890 bytes is the HBM rate.*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Contents of the persistent cache | Global KV and SWA KV, at the end of the prompt and the end of the output; SWA nearly half the capacity | Global KV only; SWA removed |
| Global KV | CSA and HCA compressed entries, all stored on SSD | CSA2 and FP4; 1/4 of V4's global footprint; guaranteed at least 72 h |
| Window tier | SSD, LRU; both kinds resident over 72 h under typical workloads | Host DRAM pool, 10% of each machine, minutes TTL; one copy, remote fetch over a 400G VLAN |
| Missing-window recovery | V4 report lays out full, periodic and zero SWA caching; exact recovery needs L × n_win tokens; deployment cached two positions | Bounded replay of the last n_win tokens with clipped windows; approximate; encoder on a miss, decoder at every prefill |
| Decoder SWA | Windows in every layer; on-disk options; no bounded decoder replay | Never cached; rebuilt by decoder bounded replay for decoding only |
| Persistent footprint, same workload | 1 | About 1/8 |
| Training for replay | Not described | "The same replay" simulated during post-training, in one sentence |

*Reported in V4 §3.5.2 and V4.1 §3.2.1, §3.2.2; "not described" means the report is silent.*

## The reader's check

Work out the replay span of an exact SWA rebuild on V4.1's 40 layers, and the span bounded replay uses. Give both in token positions, and do the same for the 20-layer decoder.

You need:

- 40 layers, L = 40, and n_win = 128; the decoder has L/2 = 20 layers (V4.1 §4.2.1).
- In an exact rebuild, the window of one layer is built from the layer below, so the span grows by one window per layer: L × n_win.
- Bounded replay replays only the most recent n_win tokens, clipping every window at the replay start.
- The report states the bound as L × n_win for the encoder comparison and (L/2) × n_win for the decoder (V4.1 §3.2.2).

Try it before reading on.

| Part | Working | Result |
|---|---|---|
| Encoder side, exact rebuild | 40 × 128 | 5,120 token positions |
| Encoder side, bounded replay | 1 × 128 | 128 token positions |
| Decoder side, exact rebuild | 20 × 128 | 2,560 token positions |
| Decoder side, bounded replay | 1 × 128 | 128 token positions |
| **Encoder side, exact against bounded** | **5,120 ÷ 128** | **40 times** |

*Calculated from L = 40 and n_win = 128, both reported in V4.1 §4.2.1; the bound forms are in §3.2.2.*

With the reported values, L × n_win = 5,120 token positions (calculated), 40 times the 128 positions bounded replay feeds through the stack; the decoder's (L/2) × n_win = 2,560 is 20 times its replay. The unit is token positions replayed; every position also passes through the layers, so the ratios hold for layer work too. The report's encoder comparison uses the general L = 40 bound while the host pool stores windows for only 20 encoder layers; it derives no separate exact baseline for that subset, and this check does not invent one.

**A second check.** Reconstruct the roughly 1/8 persistent ratio from the report's two factors. Let α be SWA's share of V4's persistent cache, which the report calls nearly half, and set V4's total to 1. Removing SWA leaves global KV with share 1 − α; compressing that global KV multiplies its size by 1/4. Work out the ratio for α = 0.5, 0.48 and 0.52.

At α = 0.5, 0.50 × 0.25 = 0.125 = 1/8. At α = 0.48, 0.52 × 0.25 = 0.13, about 1/7.7; at 0.52, 0.48 × 0.25 = 0.12, about 1/8.3. The factors share a workload and α is rounded, so 1/8 is a reconstruction, not an identity. The 890 bytes per token is the global HBM rate and is not an input here.

## What isn't public

- **The size of the replay error.** DeepSeek calls the effect "negligible" and says its evidence shows replay "barely compromises response quality", but publishes no error metric, benchmark, sample size or worst case. Its limitations section warns that approximate reconstruction "may still cause capability degradation in untested boundary cases", especially at cache-resumption boundaries ([V4.1 report, §6](https://arxiv.org/html/2609.19969v1#S6)). The outside tests are partial and likewise give no error rate.
- **How post-training simulated the replay.** One sentence after the decoder description says the report simulates "the same replay during post-training for train-aware adaptation" ([§3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). It does not say which stage, what fraction of examples, where the cut falls, whether encoder replay is included, or how the gain was measured; it gives no training cost. The adaptation cannot be reproduced, and its contribution cannot be separated from other post-training.
- **Production hit rates and the cost of a miss.** The report calls requests that hit global KV but miss SWA KV "inevitable but infrequent" and says host-pool turnover "suffices to serve the vast majority of concurrent active sessions" ([§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). It gives no window or global hit rate, no pool miss rate, and no share of compute spent on replay. The Q&A says a 72-hour TTL "captures almost all reusable cache entries" and that 3FS "comes very close to the maximum achievable hit rate", again without a number; its only quantity is that a 3-day TTL costs chatbot traffic 0.5% to 1% of cache hit rate ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L187)).
- **The absolute size of the persistent tier and the host pool.** The report gives the persistent saving as 1/8 and global state as 890 bytes per token in HBM ([§3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1), [§6](https://arxiv.org/html/2609.19969v1#S6)), never bytes per token for the SSD store. The host pool is 10% of host DRAM per machine with a TTL of "only minutes"; no total, per-machine byte size or numeric TTL is published. The Q&A gives one record's size (1,415,040 B) and a recommended server for 24 hours, while describing production as roughly 100 PiB with 3-day and 7-day TTLs, without reconciling them.
- **The cache store itself.** DeepInfer's README lists "A KV cache system" and "VE/Prefill/Decode disaggregation" as required but not included, and qualifies its missing load balancing as "across data-parallel replicas for both prefill and decode"; its feature list includes MoE EP + EPLB ([README, features](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L9-L18), [not included](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md?plain=1#L38-L44)). The Q&A says the KV cache management and load balancing code is not yet fully open-sourced ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md?plain=1#L21)). The released tree has layout helpers such as `get_inference_swa_block_size` ([`cache_engine.py`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/cache_engine.py#L90-L93)), but not the store, directory, TTL enforcement, GC, hashing or write-back handling. Whether a rebuilt encoder window is written back is also not stated.
- **Any change in the December 1214 release.** The report and Q&A describe DeepSeek-V4.1-Flash as launched in September and October 2026. The 1214 configuration keeps the same 40 layers and `sliding_window` of 128 ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L27), [window](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L59)), but neither its model card, announcement nor the Q&A says whether TTL, pool fraction or replay settings changed for the December weights. The chapter's lifetimes describe the published design, not a confirmed 1214 deployment.

## Next

The cache now keeps days of global state and only minutes of windows, and pays a 128-token replay for the difference. A replay shortens what must be re-read; it does not reduce the number of decode steps. [Chapter 28](28-dspark-drafting-ahead.md) turns to DSpark, a small drafter that proposes five tokens at a time so the main model can check them in one pass.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.2, §3.2.1, §3.2.2, §4.2.1, §6 | Tiers, lifetimes, factors, replay, limits | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.5.1, §3.5.2 | On-disk options, state cache, SWA volume | `deepseek2026v4` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), `config.json` | Layers, context ceiling, window | `deepseek2026v41flash1214` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer), README, `cache_engine.py`, `model_runner.py` | Replay settings, suffix 140, omissions | `deepseek2026deepinfer` |
| [Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md), KV cache storage and hit policy | Tiers, TTLs, 3FS, hit rule | `deepseek2026deployqa` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), §4 | SGLang replay, AIME comparison, limits | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), SWA bounded replay, accuracy | vLLM replay, accuracy, CUDA graphs | `vllm2026v41` |
| [PowerAttention](https://arxiv.org/abs/2503.03588), §4.3 | Effective receptive field | `chen2025powerattention` |
| [Fire-Flyer File System (3FS)](https://github.com/deepseek-ai/3FS), README | SSD tier, KVCache use | `deepseek2025threefs` |
| [Mooncake](https://arxiv.org/abs/2407.00079), §3 | Earlier pooled cache | `qin2024mooncake` |
| [DualPath](https://arxiv.org/abs/2602.21548), §3 | Agentic reuse, context | `wu2026dualpath` |
