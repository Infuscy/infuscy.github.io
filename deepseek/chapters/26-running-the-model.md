# 26. Running the model

*Part VI, Serving. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

The finished model is 48 files, 510 GB in all. A service has to turn them into answers for many people at once, quickly and at a low price. This chapter follows one request through DeepSeek's service, from the prompt to the last word of the answer. [Chapter 27](27-keeping-the-cache-for-days.md) then covers what's kept between two requests, and [chapter 28](28-dspark-drafting-ahead.md) how several tokens are written in one step.

**New to this?** Read [chapter 5](05-the-machine.md) first, for memory, bandwidth and batches.

**Already know how models are served?** Skip to [Few GPUs read, many write](#few-gpus-read-many-write), then go to [the blueprint page](#the-blueprint-page).

## The problem

Someone sends a program of 100,000 tokens and asks why it crashes. For a moment nothing happens. Then the answer appears, word by word. Behind this are two different jobs:

- **Reading the prompt**, which engineers call **prefill**. All its tokens are known, so they're worked on together. The user waits until it's done.
- **Writing the answer**, called **decode**. Each token depends on the one before, so there's one step after another. The user sees how fast they come.

A service wants a short wait and fast writing. It also wants a low price, and the price falls with every further answer that a GPU works on. But every further answer also slows the others down a little.

One more thing makes it hard. The files don't fit on a single GPU. A B200, a common one, has 180 GB of memory. So even a single answer needs several GPUs that work together.

## How it works

The first three subsections cover what every service needs, whatever its model. The others show what DeepSeek does with V4.1-Flash. Most of that comes from the deployment Q&A that DeepSeek published with **DeepInfer**, the software that runs its service.

### One step, many answers

To write a token, a GPU has to bring the parameters it needs from its memory to its processor. For a single answer, that takes far longer than the calculation. But the same parameters serve every answer. So a GPU that works on 60 answers together loads them once and uses them 60 times. Such a group of answers is a **batch**.

A batch isn't fixed. After each step, finished answers leave it and new ones join ([PagedAttention, §2.3](https://arxiv.org/html/2309.06180v1#S2.SS3)). DeepSeek's own numbers show what a bigger batch brings ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L309-L316)):

| Answers per GPU | Tokens a second, per GPU | Tokens a second, per answer |
|---|---|---|
| 16 | 4,816 | 301 |
| 32 | 9,111 | 285 |
| 60 | 14,466 | 241 |
| 96 | 18,660 | 194 |

*DeepSeek's estimates, from a test with 64 GPUs. The last column is calculated.*

With six times as many answers, the GPU writes nearly four times as many tokens, and each answer is about a third slower. DeepSeek's service runs at about 60.

### The cache in pages

Every answer in progress needs its KV cache in GPU memory, and the cache grows with each token. Nobody knows beforehand how long an answer will get. Early systems reserved room for the longest one possible. In a test of such systems, only 20 to 38% of the reserved memory held anything ([PagedAttention, §1](https://arxiv.org/html/2309.06180v1#S1)).

The cure was borrowed from operating systems. The cache is cut into **pages** of equal size. An answer gets one page after another, wherever there's room, and a table keeps track of them.

V4.1 needs two arrangements, because it has two kinds of cache:

- **The long-range entries** grow with the text. They go into pages of 128 tokens ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L245)).
- **The windows** don't grow, since each holds only the latest tokens. So every answer gets one place of a fixed size for them ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L217)). It takes 2.8 MB for all 40 layers (calculated).

For 60 answers of 131,072 tokens, that makes 7.2 GB. So when V4.1 writes, the memory for the cache is no longer what limits the batch ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L183)).

V4's service already kept two such caches ([V4 report, §3.5.1](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS1)). Its fixed place also held the latest tokens, as long as they weren't merged into an entry. V4 waits for up to 128 tokens before it merges them. V4.1 merges 2 at most, so there's never more than one waiting.

### Reading gets in the way of writing

One group of GPUs can do both jobs. But then a long prompt holds everybody up. Figure 26.1 shows it with speeds that vLLM's team measured. Two GPUs read 65,536 new tokens in 0.32 seconds, and one writing step takes about 0.02 seconds ([vLLM's comparison](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)). While the prompt is read, all the answers on these GPUs stand still for 16 steps.

![Figure 26.1. Two timelines of half a second. In the upper one, a single group of GPUs does both jobs. Small blue blocks are steps of writing, each for all answers together. After three of them comes one long orange block of 0.32 seconds, in which a prompt of 65,536 tokens is read. No answer goes on during that time. Then the blue steps continue. In the lower one, there are two groups. The reading group works on the same prompt for the same time, and the writing group's blue steps run on without a gap. When the prompt is read, an arrow shows its cache being handed over, and the new answer joins the others.](figures/26-1-in-the-way.svg)

*Figure 26.1. A long prompt stops the writing, unless it's read elsewhere. Calculated from vLLM's measurements.*

Cutting the prompt into pieces softens this, but doesn't remove it ([DistServe, §2.3](https://arxiv.org/html/2401.09670v3#S2.SS3)). The better way is to give the two jobs to different GPUs. Then each group can also be set up for its own job.

This has a price. The cache has to move from one group to the other. In DeepSeek-V1 67B's layout, a prompt of 100,000 tokens would take 38.9 GB. In V4.1's it takes 89 MB, and a link of 400 gigabits a second moves that in less than 2 milliseconds. DeepSeek even keeps the two groups in different data centres, close to each other ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L97)).

### The path of a request

Figure 26.2 shows the whole service.

![Figure 26.2. A diagram of six numbered parts. On the left is 1, the entry, where messages become tokens and where the service looks up how much is stored already. One arrow leads up to 2, pictures, with one GPU for each encoder, and from there down to 3. Another arrow leads straight to 3, reading, an orange box with 2 to 8 GPUs that read only what's new. A thick blue arrow marked 4 hands the cache over to 5, writing, a blue box with 64 to 128 GPUs and about 60 answers on each. From there the answer leaves on the right, token by token. Below lies 6, the stored caches, with the long-range entries on SSDs and the windows in ordinary memory. Reading fetches what was read before from there, and both reading and writing save their new entries in it.](figures/26-2-request-path.svg)

*Figure 26.2. One request's path through the service.*

1. **Entry.** A program turns the messages into tokens ([chapter 22](22-what-the-model-reads-and-writes.md)). It also looks up how much of the prompt has been read before.
2. **Pictures** go to GPUs of their own. Each holds one copy of the vision encoder ([chapter 15](15-images.md)).
3. **Reading.** A group of 2 to 8 GPUs fetches the stored entries, and reads only what's new. Half of the network does most of this work ([chapter 9](09-reading-with-half-the-network.md)).
4. **Handing over.** The cache moves to a group of 64 to 128 GPUs.
5. **Writing.** That group writes the answer, up to six tokens in each step ([chapter 28](28-dspark-drafting-ahead.md)). Each one goes to the user at once.
6. **Saving.** Both groups save their new entries, so that the next message in the conversation needn't start over ([chapter 27](27-keeping-the-cache-for-days.md)).

V4.1's report calls this EPD, short for encoder, prefill and decode ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)).

### Few GPUs read, many write

Why are the groups so different? The reason lies in the experts. They take up 289 GB, more than half of the files, but a token uses only 6 of the 384 in each layer.

A GPU that works with an expert has to load its 18.8 MB from memory, whether for one token or for a thousand. On a B200, the calculation takes as long as the loading at about 150 tokens (calculated). With fewer tokens, the GPU mostly waits for its memory.

- **Reading brings plenty of tokens.** One GPU reads up to 32,768 in a step ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L143)). That's 512 for each expert, even with no other GPU to help.
- **Writing brings few.** A GPU with 60 answers handles about 275 tokens in a step, drafts included. That's 4 for each expert.

A larger group solves this. Each GPU holds only a few of the experts, and gets the tokens for them from all the others. With 64 GPUs, every expert has 275 tokens to work on. Figure 26.3 draws both lines.

![Figure 26.3. A chart with two rising lines on scales that multiply. The horizontal axis is the number of GPUs in a group, from 1 to 128, and the vertical axis the number of tokens that each expert gets in one step, from 1 to 100,000. A dashed line at 150 tokens marks where the calculation takes as long as loading the expert from memory. The orange line for reading starts at 512 tokens with a single GPU, far above the dashed line. The part from 2 to 8 GPUs, which DeepSeek uses, is drawn thick. The blue line for writing starts at 4 tokens, far below. It crosses the dashed line at about 35 GPUs, and the part that DeepSeek uses, from 64 to 128 GPUs, lies above it, at 275 to 550 tokens.](figures/26-3-tokens-per-expert.svg)

*Figure 26.3. Tokens that share one loading of an expert's parameters. Calculated.*

When writing, the line passes the limit at about 35 GPUs. This fits what DeepSeek found: beyond 32 GPUs, its expert kernel gains little more ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L293-L295)). DeepSeek still advises taking as many as possible, and vLLM's team saw the gains shrink but not vanish up to 32 ([vLLM's comparison](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)).

When reading, it's the other way round. DeepSeek takes the smallest group whose memory holds the model. A small group is easier to keep busy, and its GPUs send each other less ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L57)).

### Keeping every GPU busy

The GPUs of a group go through the layers in step, so the slowest one sets the pace. Two things have to be spread evenly.

**Experts.** Some are chosen much more often than others. So each GPU also holds copies of popular experts from elsewhere: at least 4 per layer when reading and 1 when writing. The service counts which experts are used, and rearranges the copies every 1,000 or 10,000 steps ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L125-L131)). After that, the busiest GPU has only 5 to 9% more to do than the average one. Without such copies, the gap is huge. In vLLM's test with 32 GPUs, the average GPU then did 35% of what the busiest did ([vLLM's comparison](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)).

**Requests.** For reading, each GPU takes new work by itself when its step has time left. For writing, a dispatcher that sees all GPUs assigns each answer to one of them, and there it stays. The dispatcher balances the number of answers and the total length of their caches ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L159-L161)).

With all this, the service reaches about 80% of the speed of a perfectly balanced test ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L155)).

### Nothing waits for the CPU

Between two steps, ordinary program code has work to do. It checks which answers have ended, chooses the next ones and prepares their data. If the GPU waited for that, it would stand still after every step. So DeepInfer prepares each step while the GPU is still busy with the one before ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L330-L334)). This is **asynchronous scheduling**.

The same idea appears in two more places:

- **Engram's rows** come from the machine's ordinary memory. They're on their way while the first layer runs ([chapter 14](14-engram.md#fetching-rows-ahead-of-time)).
- **Few kernels.** Every start of a kernel costs CPU time. Most layers need only 15 kernels for reading and 11 for writing ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)). [Chapter 19](19-kernels.md) shows how they were merged.

How much this matters showed up in vLLM's work. At first, a group of 32 GPUs took 17.6 milliseconds for a step, and a group of 16 only 13.8. The GPUs of the larger group were faster, but their CPUs couldn't keep up ([vLLM's comparison](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)).

### When demand changes or a machine fails

Demand rises and falls over the day. The number of reading groups follows the tokens that have to be read, and the number of writing groups follows the answers in progress. Some machines are always kept ready. When a writing group is no longer needed, it gets a minute to finish. Then its remaining answers move to other groups, together with their caches ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L251-L257)).

Large groups have a weakness. All GPUs of a group work on every step, so one that fails stops the whole group. Its requests go elsewhere, and the group starts again within minutes, with as many GPUs as are still healthy ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L261-L265)).

How small can a service be? Two of NVIDIA's GB300 GPUs can hold the model, with room for the caches of many sessions ([vLLM's comparison](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)). To run it efficiently takes more. DeepSeek names 64 GPUs for reading and 64 for writing as the smallest sensible size ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L91)).

### What a long session costs

Hardly more than a short one, at least for writing. vLLM's team timed the main model on 32 GPUs with 16 answers each. With 128K tokens of context, one step took 8.93 milliseconds. With 855K, it took 9.53. That's 7% more time for 6.7 times the context ([vLLM's comparison](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)).

The report calls inference efficiency "a first-class concern" of the design ([V4.1 report, §3.2](https://arxiv.org/html/2609.19969v1#S3.SS2)), and this is the result. A new token reads a fixed number of entries ([chapter 8](08-fewer-entries.md)), few layers search the long store ([chapter 10](10-fewer-layers-that-store.md)), and the entries are small ([chapter 11](11-fewer-bits.md)). What's left is mostly the work of the experts, and that doesn't depend on the length at all.

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

The first four come from the model's [own settings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json), the others from DeepInfer:

| Setting | Value | What it does | Status |
|---|---|---|---|
| `n_routed_experts` | 384 | Experts per layer, spread over a group | In the code |
| `num_experts_per_tok` | 6 | Experts that each token is sent to | In the code |
| `sliding_window` | 128 | Tokens in each window | In the code |
| `max_position_embeddings` | 1,048,576 | Longest session | In the code |
| `DEEPINFER_USE_NEXTN_DECODE` | 5 | Tokens drafted ahead in each step | In the code |
| `DEEPINFER_EXPERT_COUNT_WINDOW_SIZE` | 100 | Steps over which the use of experts is counted | In the code |
| `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` | off | Set to `compact` to run the last 20 layers only on the end of a prompt | In the code |
| `DEEPINFER_ENABLE_MTP_VARLEN` | False | Set to 1 to check fewer drafts when the service is busy | In the code |

*DeepInfer's defaults are in [environ.py](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/environ.py). Its [README](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/README.md) tells how to set them for V4.1.*

### Values DeepSeek reports

*Q&A* stands for the deployment Q&A, followed by the heading to look under.

| What | Value | Where |
|---|---|---|
| Group for reading | 2 to 8 GPUs, the fewest that hold the model | Q&A, Inference system overview |
| Group for writing | 64 to 128 GPUs, as many as there are | Q&A, Inference system overview |
| Pictures | One GPU for each copy of the encoder | Q&A, Inference system overview |
| Engram's tables | In ordinary memory, in 8 parts for reading and one part per GPU for writing | Q&A, Inference system overview |
| Smallest efficient service | 64 GPUs that read and 64 that write | Q&A, Inference system overview |
| Link between the groups | About 400 gigabits a second for every 8 GPUs | Q&A, Cluster & storage |
| Extra experts per GPU and layer | 4 or more for reading, 1 or more for writing | Q&A, Expert-parallel load balancing |
| Copies rearranged | Every 1,000 steps for reading, 10,000 for writing | Q&A, Expert-parallel load balancing |
| Busiest GPU, against the average | 1.045 to 1.074 for reading, 1.090 for writing | Q&A, Expert-parallel load balancing |
| Tokens in one reading step | At most 32,768 for each GPU | Q&A, Data-parallel load balancing |
| Queues for reading | Up to 16K tokens, 64K, 256K, and longer | Q&A, Data-parallel load balancing |
| Answers per GPU | About 60 | Q&A, Speculative decoding |
| Kernels in most layers | 15 for reading, 11 for writing | V4.1 §3.2 |

### Order of steps

1. **Convert** the messages into tokens.
2. **Look up** how much of the prompt is stored, in steps of 128 tokens. Leave out the last 134, which are always read again.
3. **Encode** each picture on the GPU with the fewest patches in its queue.
4. **Queue** the request by its length. Give each queue a share of the reading groups.
5. **Read** what's new, in pieces that fit the time limit of a step. Run the first 20 layers on every token, and the rest only on the last 140.
6. **Hand over** the entries and the windows to the writing GPU that the dispatcher chose.
7. **Write**, step after step: draft, check, send, and add a page whenever one is full.
8. **Finish.** Save the new entries, and free the pages and the place for the windows.

### Formulas

```text
experts per GPU    = 384 / GPUs + extra copies               in each layer
tokens per expert  = GPUs × tokens per GPU × 6 / 384         in one step
loading time       = 18.8 MB / memory bandwidth              for one expert
calculation time   = tokens × 70.8 million / FLOP/s          for one expert
cache of an answer = 890 × tokens + 40 × 134 × 528           in bytes
time to hand over  = cache of an answer / speed of the link
```

### Changed since V3

DeepSeek described the service for V3 and R1 in [February 2025](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md):

| | V3 and R1 | V4.1-Flash |
|---|---|---|
| Group for reading | 32 GPUs on 4 machines | 2 to 8 GPUs on one machine |
| Group for writing | 144 GPUs on 18 machines | 64 to 128 GPUs in one supernode |
| Pictures | None | On GPUs of their own |
| Hiding the time that the network takes | Two half batches that take turns | Kernels that calculate while they send ([chapter 19](19-kernels.md)) |

A supernode is a set of machines whose GPUs are joined by fast links, as if they were in one.

## The reader's check

This check shows what a small cache does for a service whose readers and writers are apart.

You need:

- V4.1-Flash's 890 bytes of long-range cache per token, and DeepSeek-V1 67B's 389,120
- a session of 1,048,576 tokens
- a link of 400 gigabits a second

1. How large is the session's cache in each layout?
2. How long does it take to hand over?

Try it before reading on.

1. 890 × 1,048,576 is 933 MB. 389,120 × 1,048,576 is 408 GB, more than twice the memory of a B200.
2. 400 gigabits are 50 GB. So V4.1's cache moves in 19 milliseconds, about as long as one writing step. V1's would need 8.2 seconds.

**A second check.** How much memory do the experts need on each GPU of a group? With 64 GPUs, each holds 384 ÷ 64 = 6 experts per layer, and one copy. That's 7 × 40 × 18.8 MB = 5.3 GB. With 2 GPUs and 4 copies, it's 196 × 40 × 18.8 MB = 147 GB. A single GPU would need all 289 GB. That's why groups for reading start at 2.

## What isn't public

- **The missing parts.** DeepInfer comes without the cache store, the dispatchers and the split into separate groups. The Q&A describes them, but the code isn't there.
- **The size of the service.** One cluster handles 155 trillion tokens a day. How many GPUs it has isn't given, nor how many of these tokens were read from the cache.
- **The limits on waiting.** DeepSeek chooses its settings to meet targets for the wait and the speed. It doesn't name the targets.
- **The cost model.** A formula predicts how long a reading step will take, so that it fits its time limit. Its form is described, but not its numbers.
- **The internal kernels.** Some differ from the published ones. DeepSeek puts the difference in the whole service at 5% at most.

## Next

A conversation has many turns, and an agent's session may last for days. [Chapter 27](27-keeping-the-cache-for-days.md) shows where the cache waits in the meantime, and what happens when a part of it is gone.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §3.2 | The three groups, and the number of kernels | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.5.1 | How V4's service kept two kinds of cache | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The settings | `deepseek2026v41flash1214` |
| [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | Groups, balancing, scheduling and all other values of the service | `deepseek2026deployqa` |
| [DeepInfer: High-performance, large-scale inference framework for DeepSeek models](https://github.com/deepseek-ai/DeepInfer) | Its settings | `deepseek2026deepinfer` |
| [Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | The service for V3 and R1 | `deepseek2025infra` |
| [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) | Measured speeds, and what limits a large group | `vllm2026pd` |
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), §1, §2.3 | Batches and pages | `kwon2023paged` |
| [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670), §2.3 | Why reading and writing are separated | `zhong2024distserve` |
