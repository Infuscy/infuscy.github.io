# 27. Keeping the cache for days

*Part VI, Serving. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

An agent sends the same long prompt again and again, each time with a little more at the end. If the service has kept the KV cache of what it read before, it only has to read what's new. This chapter shows where DeepSeek keeps those caches, for how long, and what V4.1 does when one part of them is gone.

**New to this?** Read [chapter 8](08-fewer-entries.md) for the two kinds of cache, the long-range entries and the windows, and [chapter 26](26-running-the-model.md) for the path of a request.

**Already know prefix caching?** Skip to [What V4 stored](#what-v4-stored), then go to [the blueprint page](#the-blueprint-page).

## The problem

An agent works in turns. It asks for a command, the command runs, and the result is added to the conversation. Then the model reads the conversation and goes on. After a hundred turns, the prompt may hold 100,000 tokens, and nearly all of them were there in the turn before. In DeepSeek's records of agents, more than 95% of the tokens in a typical turn had been read already ([Wu and others, §2.2](https://arxiv.org/html/2602.21548v2#S2.SS2)).

Reading them again would cost half a second of two GPUs, at the speeds of [chapter 26](26-running-the-model.md), in every turn. Loading them costs almost nothing: 89 MB, if they were kept. But that raises new questions:

- **Where?** GPU memory is far too small and too precious for conversations that are waiting.
- **For how long?** A tool may take a second, and a user may come back after a weekend.
- **What exactly?** V4.1 has two kinds of cache, and they behave in very different ways.

## How it works

The first subsection explains how any service finds a stored beginning. The rest follows DeepSeek from V4 to V4.1: what it stored, what that cost, and how the two kinds of cache came to be kept in different places.

### Finding a stored beginning

A key and a value depend on everything that came before them. So a stored cache is useful only if the new prompt begins with exactly the same tokens. That's why it's called a **prefix cache**.

To find such a beginning quickly, the service cuts each prompt into pages of 128 tokens and gives each page a name. The name is calculated from the page's tokens and from the name of the page before it ([Mooncake, §3](https://arxiv.org/html/2407.00079v5#S3)). Two prompts share a page's name only if they agree up to its end. So the service compares names, page by page, until one is missing. DeepSeek's service does this as soon as a request comes in ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L191)).

This has practical consequences:

- **One changed token near the start makes everything after it useless.** An app that puts the current time at the top of its instructions never finds a stored cache.
- **Dropped thinking has to be paid for.** Without tools, an app leaves out the model's earlier thinking ([chapter 22](22-what-the-model-reads-and-writes.md)). The new prompt then differs from the stored one at that point, and the last answer is read again.
- **A cache belongs to one version of the model.** New parameters give other keys and values. DeepSeek also keeps the caches of different groups of users apart ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L199)).

### What V4 stored

DeepSeek kept caches on SSDs, the storage of ordinary computers, long before V4. SSDs are slower than memory, but they hold far more and cost much less. On one day in February 2025, 56% of the tokens sent to V3 and R1 were found there ([DeepSeek's overview](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)). For V4, two things were stored ([V4 report, §3.5.2](https://arxiv.org/html/2606.19348v1#S3.SS5.SSS2)):

- **The long-range entries**, all of them. V4-Flash needs 3,514 bytes for each token.
- **The windows**, but only at some places. A window holds the last 128 tokens before one place in the text, and it's needed only there. In service, V4's windows were saved at two places in each turn: the end of the prompt and the end of the answer ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)).

One saved place looks small, 3.2 MB for V4-Flash's 43 layers. But every turn adds two of them, however short it is. Figure 27.1 shows what that means. In a turn of 2,000 tokens, the windows take nearly half of the space.

![Figure 27.1. A bar chart with three pairs of bars, for turns that add 500, 2,000 and 10,000 tokens. The upper bar of each pair is V4-Flash and the lower one V4.1-Flash. V4-Flash's bars have a blue part for the long-range entries, which grows with the turn, and an orange part for the windows at two places, which is always 6.4 MB. The totals are 8.2, 13.5 and 41.6 MB. In the turn of 500 tokens nearly everything is windows, and in the turn of 2,000 tokens nearly half. V4.1-Flash stores no windows on SSDs, so its bars are only blue and much shorter: 0.4, 1.8 and 8.9 MB.](figures/27-1-stored-per-turn.svg)

*Figure 27.1. What one turn adds to the SSDs. Calculated from the size of the entries.*

The windows are also hardly ever used. The long-range entries of a popular beginning are read again for days. The windows of one place help only the turn that follows. After that, or when the user leaves, they're dead weight. V4's service kept them for 72 hours all the same.

### Two caches, two lifetimes

V4.1 gives each kind the place that suits it ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). Figure 27.2 shows the three places where caches are kept.

![Figure 27.2. A diagram with three grey rows, for GPU memory, ordinary memory and SSDs, and two columns, for the long-range entries in blue and the windows in orange. The example is a session of 100,000 tokens. In GPU memory are 89 MB of long-range entries and the windows of all 40 layers, 2.8 MB, but only while the answer is written. In ordinary memory, where every machine gives 10%, are the windows of the first 20 layers, 1.4 MB for each place, for minutes. On SSDs, about 100 PiB in 3FS, are the 89 MB of long-range entries in pages of 128 tokens, 3 days for agents and 7 days for chats. Arrows marked save and load join the GPU memory with the SSDs for the entries, and with ordinary memory for the windows.](figures/27-2-three-places.svg)

*Figure 27.2. What is kept where, and for how long. The windows are counted at 134 tokens each, which leaves room for drafts. At 128 tokens, all 40 take 2.7 MB.*

**The long-range entries stay on SSDs**, for at least 72 hours. They're now a quarter of V4's size, 890 bytes per token.

**The windows move to ordinary memory**, and stay for minutes. Every machine gives 10% of its memory for this. That's little space, but when a place is freed after minutes, the next session can use it. DeepSeek finds this enough for nearly all sessions in progress. Only the first 20 layers' windows are kept, 1.4 MB for each place, because the others are made anew for every prompt ([chapter 9](09-reading-with-half-the-network.md#where-the-replay-fits)).

Together, the two changes cut the space on SSDs to an eighth: half as much without the windows, and a quarter of that with the smaller entries.

### When the windows are gone

Someone answers after two hours. The long-range entries are still there, but the windows are not. Without them, the new tokens can't be read, because each layer looks at its last 128 tokens in full detail.

They can be rebuilt exactly, but that's costly. A layer's window depends on the window of the layer below, and that one on the next. So each layer needs 128 tokens more than the one above it. The report counts all layers: 40 × 128 = 5,120 tokens to read again. For the first 20 layers alone, it's still 2,560.

V4.1 reads only the last 128 tokens again, in all 20 layers. Each window is cut off where this stretch begins. The report calls it **Encoder SWA Bounded Replay** ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). It's the same shortcut that [chapter 9](09-reading-with-half-the-network.md#bounded-replay) uses for the upper half of the network. During the replay, only the windows are made. The long-range entries of those 128 tokens are taken from the store as they are.

Figure 27.3 shows one message, sent after three different pauses. When the windows are gone, the replay adds 128 tokens to the 512 new ones. When everything is gone, all 102,912 have to be read.

![Figure 27.3. Three strips stand for the same prompt: 102,400 tokens that were stored, and a new message of 512 tokens. After 2 minutes, entries and windows are still there. The 102,400 are loaded, drawn in light blue, and only the 512 new ones are read, in orange. After 2 hours, the windows are gone. The 102,400 are still loaded, but the last 128 of them are read again for their windows, so 640 tokens are read. After 10 days, everything is gone, and the whole strip is orange: all 102,912 tokens have to be read.](figures/27-3-after-a-pause.svg)

*Figure 27.3. The same message after a short, a longer and a very long pause. Calculated.*

So a missing window is no longer a disaster, only a small delay. That's what allows DeepSeek to throw the windows away so soon.

### What the shortcut changes

The rebuilt windows are not quite the original ones. The first tokens of the stretch miss neighbours that they had before. The new tokens are then read with these windows, and their own entries come out slightly different too. Those entries are stored, and used for days.

So the same conversation can lead to slightly different numbers, depending on where a pause fell. The report says so openly ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)). It adds that the replay "barely compromises response quality". It gives no measurements, but others have made some. vLLM uses this replay and the one for the upper half, and found no meaningful difference on tests such as GSM8K and GPQA ([vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)). In LMSYS's test on a maths contest, V4.1-Flash got 453 of 480 answers right with a replay and without it ([LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)). LMSYS doesn't say which of the two it was.

### The store on SSDs

Behind the long-range store is **3FS**, a file system that DeepSeek wrote and published ([3FS](https://github.com/deepseek-ai/3FS)). It joins the SSDs of many machines into one large store, which every GPU machine can reach over the network. For the caches, it provides about 100 PiB ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L187)). In V4.1's layout, that's room for 127 trillion tokens (calculated).

**Any machine can serve any conversation.** Many services keep a session's cache on one machine, and must send its next request there. In DeepSeek's service, the cache is in the common store, so each request goes wherever there's room ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L175)).

**A broken machine loses nothing.** Each piece of data is cut into 10 parts, and 2 more are calculated from them. The 12 parts go to 12 machines. Any 10 are enough to restore the piece, so 2 machines may fail. A reader asks 11 machines, and uses the first 10 parts that arrive ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L111-L113)).

**Old caches make room for new ones.** What hasn't been read for the longest time is deleted first. Agents' caches last about 3 days, long enough to survive a weekend. Caches of chats last 7 days, because some are read again and again over a long time. With only 3 days for chats, the share of tokens found would fall by 0.5 to 1% ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L187)).

### Back in time for the answer

A stored cache helps only if it arrives quickly. DeepSeek's service loads it while the request is still waiting for its turn. It goes from the store into ordinary memory, and then into GPU memory. That last step can overlap with the calculation, layer by layer ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L191)).

With agents, loading can become the narrowest point of the whole service. The machines that read prompts need all the stored caches, while the machines that write hardly use their own link to the store. In **DualPath**, DeepSeek and two universities used both links. Writing machines load caches too, and pass them on over the fast network between the GPUs. With older models, whose caches are larger, that nearly doubled the number of agents a service could run ([DualPath, §1](https://arxiv.org/html/2602.21548v2#S1)). Whether V4.1's service does this isn't said.

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

These are in the model's [own settings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json):

| Setting | Value | What it does | Status |
|---|---|---|---|
| `sliding_window` | 128 | Length of a window, and of the replay | In the code |
| `num_hidden_layers` | 40 | Layers, of which the first 20 have windows worth keeping | In the code |
| `kv_source_layer_ids` | [2, 8, 14, 20] | Layers that make the long-range entries | In the code |

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Long-range entries | On SSDs, for at least 72 hours | V4.1 §3.2.1 |
| Windows | In 10% of each machine's memory, for minutes | V4.1 §3.2.1 |
| Space on SSDs | An eighth of V4's | V4.1 §3.2.1 |
| Replay when the windows are gone | 128 tokens | V4.1 §3.2.2 |
| Lifetime on SSDs | 3 days for agents, 7 for chats | Q&A, KV cache storage |
| Size of the store | About 100 PiB | Q&A, KV cache storage |
| Windows of one place | 20 layers × 134 tokens × 528 bytes = 1,415,040 bytes | Q&A, KV cache storage |
| Places where windows are saved | The end of the prompt and of the answer, rounded down to 128 tokens | Q&A, KV cache storage |
| Protection against failures | 10 parts and 2 extra ones | Q&A, Cluster & storage |
| A storage machine | 20 SSDs of 30.73 TB, reading at 40 GB/s or more and writing at 5 GB/s or more | Q&A, Cluster & storage |
| Space for each GPU | About 14.4 TB | Q&A, Cluster & storage |
| Recommended space in all | Enough for 24 hours of data, less than DeepSeek itself keeps | Q&A, Cluster & storage |

*Q&A* stands for the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1), followed by the heading to look under.

### Order of steps

For a prompt of L tokens:

1. **Name** its pages, one after the other, each from its tokens and the name before it.
2. **Compare** the names with the stored ones. Call the end of the last match P. It's a multiple of 128, and at most L − 134.
3. **Look for windows** saved at P or up to 128 tokens before it. A directory tells which machine has them.
4. **Load** the long-range entries of all matching pages, and the windows if there are any.
5. **Without windows**, start at P − 128. Read those 128 tokens for their windows only, and don't overwrite their entries.
6. **Read** the tokens from P to L as usual.
7. **Save** the new long-range entries on SSDs. Save the first 20 layers' windows in memory at the end of the prompt.
8. **Write** the answer. Save its entries, and its windows at the last multiple of 128.

### Formulas

```text
name of page k         = hash(name of page k − 1, tokens of page k)
P                      = 128 × min(matching pages, floor((L − 134) / 128))
tokens read, a hit     = L − P
tokens read, no window = L − P + 128
SSD space of a session = 890 × tokens                          bytes
one place of windows   = 20 × 134 × 528                        bytes
```

### What the engines keep

| Engine | Windows between turns | Bounded replay in the lower half |
|---|---|---|
| DeepSeek's service | In ordinary memory, for minutes | When the windows are gone |
| vLLM | Not kept | At every hit |
| SGLang | Kept, unless the replay is switched on | Off by default |

*Reported in the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L223), by [vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) and by [LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41). The open version of DeepInfer has no store.*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Long-range entries, per token | 3,514 bytes in V4-Flash | 890 bytes |
| Windows between turns | On SSDs, for 72 hours or more | In memory, for minutes |
| When the windows are gone | Rebuilt exactly, 43 × 128 = 5,504 tokens in V4-Flash | Replayed, 128 tokens |

## The reader's check

This check shows why the windows are worth so little space, and what their loss costs.

You need:

- a session of 64,000 tokens that took 100 turns
- 890 bytes for each token, and 1.4 MB for the windows at one place
- a new message of 256 tokens, sent after the windows were deleted

1. How much space do the session's long-range entries take? How much would its windows take, if two places were kept for every turn?
2. How many tokens does the first half of the network read for the new message, with bounded replay and with an exact rebuild?

Try it before reading on.

1. The entries take 64,000 × 890 = 57 MB. The windows would take 200 × 1.4 = 280 MB, five times as much, and all but the last places would never be used again.
2. With bounded replay it's 128 + 256 = 384 tokens. The exact rebuild takes 20 × 128 + 256 = 2,816, more than seven times as many.

**A second check.** The store cuts data into 10 parts and adds 2. How much space do the 57 MB really take? 57 × 12 ÷ 10 = 68 MB. Three full copies would also survive two failures, but take 171 MB.

## What isn't public

- **The error of the replay.** DeepSeek calls its effect small, but gives no numbers.
- **How long the windows stay.** The report says only that it's minutes. How often they're gone when a request needs them isn't given either.
- **How training prepares the model.** The report says that post-training imitates the replay. It doesn't say how often, or at which places.
- **How much is saved.** The share of tokens that come from the store would show what all this is worth. DeepSeek gave it for V3 and R1, but not for V4.1.
- **The store's software.** 3FS is public. The program that finds, loads and saves the caches isn't.

## Next

So far, each step of writing gave one token for each answer. [Chapter 28](28-dspark-drafting-ahead.md) shows how V4.1 gets several at once, by letting a small network guess ahead.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §3.2.1, §3.2.2 | What is kept where, and bounded replay | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §3.5.2 | What V4 stored | `deepseek2026v4` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The settings | `deepseek2026v41flash1214` |
| [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | The store, its sizes and lifetimes, and the rules for a hit | `deepseek2026deployqa` |
| [Fire-Flyer File System (3FS)](https://github.com/deepseek-ai/3FS) | The file system behind the store | `deepseek2025threefs` |
| [Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | The share of tokens found for V3 and R1 | `deepseek2025infra` |
| [DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](https://arxiv.org/abs/2602.21548), §1, §2.2 | How much agents read again, and loading over two paths | `wu2026dualpath` |
| [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079), §3 | Naming pages by what came before them | `qin2024mooncake` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | A test of the replay, and SGLang's settings | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | A second test, and vLLM's settings | `vllm2026v41` |
