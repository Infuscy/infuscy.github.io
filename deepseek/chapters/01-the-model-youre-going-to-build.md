# 1. The model you're going to build

*Start, First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

DeepSeek-V4.1-Flash-1214 is a language model that reads text and pictures, writes text, and can hold 1,048,576 tokens in mind at once. It has 40 layers, 384 experts in each, and 763.2 billion parameters; for every token it reads or writes, it uses only a small part of them. This chapter is the front door to the book. It says what the model is, why 890 bytes per token lies at the centre of its design, which release the evidence describes, and how to tell a reported fact from a calculation. It ends with a map of the model and the route ahead.

**New to this?** Read from the top. No previous machine learning is assumed: tokens, parameters, layers and the cache are explained where they first matter, and the foundation chapters [2](02-networks-that-learn.md) to [6](06-training-on-many-machines.md) build the rest from simple arithmetic and recall each term where it's first needed.

**Already know how large language models work?** Start at [the blueprint page](#the-blueprint-page), or at [the route through the book](#the-route-through-the-book). The first gathers the headline settings and counts; the second shows where each mechanism is explained.

## The problem

An agent is fixing a bug in a codebase it has never seen. It reads the issue, opens a dozen files, runs the tests and studies the output. By the time it writes the one-line fix, the conversation may hold 100,000 **tokens**, the words and pieces of words a model reads and writes.

To choose its next token, the model has to take all of that in. It doesn't read the session again for every token. When a token first arrives, each of its 40 **layers**, the blocks of arithmetic that act on a token one after another, works out two lists of numbers for it, a **key** and a **value**, and keeps them in a store called the **KV cache**. A later token compares its own list, a **query**, with the stored keys, and collects the values that matter. In this book, what one layer stores for one token is one **entry**.

Entries add up. In DeepSeek-V1 67B, an early DeepSeek model from 2023, the cache takes 389,120 bytes for each token it has read. That makes the agent's 100,000-token session 38.9 GB (calculated). In DeepSeek-V4.1-Flash-1214 it takes 890 bytes, so the same session is 89 MB (calculated). The report puts the reduction at 437-fold ([V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)). Much of the design of V4.1 follows from one aim: make that store smaller, cheaper to read and cheaper to move, without losing the model's grip on the session.

The cache is a cost in three places at once. It sits in **high-bandwidth memory**, or HBM, the fast memory attached to the graphics processing unit (GPU) that runs the model. Serving systems also save parts of it to ordinary memory and solid-state disks, and copy them between machines. The V4.1 report counts computation, storage and data movement as the three demands that limit long-context deployment, and calls input-heavy agent workloads the reason for its design ([abstract](https://arxiv.org/html/2609.19969v1), [§1](https://arxiv.org/html/2609.19969v1#S1)).

The cache is only one of the numbers that describe the model. V4.1 is a **mixture of experts**, or MoE, a network whose layers contain many small feed-forward networks, called experts, of which a token uses only a few. It is a **Causal Encoder-Decoder**, or CED, a network whose 40 layers are split into a lower half that reads the prompt and an upper half that writes the answer. It carries four copies of each token's vector through its layers, looks up rows in two huge tables, reads images through a separate encoder and drafts text ahead with a small helper network.

Three things make the description harder than a list of parts:

- **Which numbers count what.** A **parameter** is a number the model learns from data. The V4.1 report gives 552 billion **backbone** parameters and 196 billion in Engram; the released weight files hold 763.2 billion. The report also says that about 8 billion parameters are used for each token read and 16 billion for each token written. Each figure is right for its own set of parts; none replaces the others.
- **Which release is being described.** V4.1-Flash, V4.1-Flash-1017 and V4.1-Flash-1214 share one design, and the book's count of layers, shapes and settings comes from files that are the same in all three. December's release has new weights and a changed prompt encoder. A sentence true of the report's September model is not automatically a measurement of 1214.
- **What the evidence settles.** DeepSeek's benchmark tables are its own runs. By 20 December 2026 at least six independent publishers had posted 1214 results. In the sets that place both weights together, Artificial Analysis gives 1214 38 against 1017's 31, LiveBench 2.0 gives 70.2 against 67.6, and Bug Hunt Bench gives 49.0 of 105 against 42.7. ARC Prize scores 1214 at 95.5% on ARC-AGI-1 and 80.8% on ARC-AGI-2; Vals AI at 61.46% ± 1.30; MathArena at 50.70% ± 7.89 on ArXivMath. They use their own tasks and harnesses, some run through DeepSeek Harness and API, and none reproduces the vendor's tables ([appendix F](../appendices/F-outside-evaluations.md)). None of this evidence says how the December weights were trained, and DeepSeek hasn't published that.

## How it works

Figure 1.1 begins with the measurement this book returns to. Each square is 890 bytes. The four grids show the cache that four DeepSeek models keep for one token.

### The cache is the centre of the story

Figure 1.1 draws the four cache sizes to one scale. Each square stands for 890 bytes, so V4.1-Flash's 890 bytes is a single orange square. V4-Flash's 3,514 bytes is four squares. V3.2's 48,068 bytes is 54 squares, and V1 67B's 389,120 bytes is 437 squares, arranged in a 23 by 19 block. The report gives the four counts in [Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1); the squares are the nearest whole number to a division by 890.

![Figure 1.1. Four grids of equal squares compare four DeepSeek models' global KV cache for one token. Each square is 890 bytes, and each grid uses the nearest whole number of squares. At left, DeepSeek-V1 67B of 2023 holds 389,120 bytes per token, drawn as 437 light blue squares in a grid of 23 columns and 19 rows. At upper right, DeepSeek-V3.2 of 2025 holds 48,068 bytes, drawn as 54 light blue squares in 9 columns and 6 rows. Below it, DeepSeek-V4-Flash of April 2026 holds 3,514 bytes, drawn as 4 light blue squares in a 2 by 2 grid. Below that, DeepSeek-V4.1-Flash of September 2026 holds 890 bytes, drawn as one orange square, the unit of all four grids. Two lines below the small grids give the divisions: V1 67B against V4.1-Flash is 389,120 ÷ 890 = 437.2; V4-Flash against V4.1-Flash is 3,514 ÷ 890 = 3.95. A footer says these are global KV cache bytes per token in HBM; the 40 sliding windows add 2.7 MB per session and are not drawn; and the grids use the nearest whole square: 437 × 890 = 388,930, 54 × 890 = 48,060 and 4 × 890 = 3,560.](figures/01-1-cache-to-scale.svg)

*Figure 1.1. Four caches per token, drawn to one scale: one square stands for 890 bytes.*

| Model | Cache per token | At 1,048,576 tokens | What got smaller |
|---|---|---|---|
| DeepSeek-V1 67B, 2023 | 389,120 bytes | 408 GB | The starting point |
| DeepSeek-V3.2, 2025 | 48,068 bytes | 50.4 GB | Each stored entry |
| DeepSeek-V4-Flash, April 2026 | 3,514 bytes | 3.7 GB | The number of entries |
| DeepSeek-V4.1-Flash, September 2026 | 890 bytes | 933 MB | The layers that store, then the bits per number |

*Bytes per token reported in [Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1). The million-token totals are calculated (bytes × 1,048,576, shown in GB of 10⁹ bytes or MB of 10⁶); the stages follow [chapters 7](07-smaller-entries.md) to [11](11-fewer-bits.md).*

Each count is the product of four things: the layers that store entries, the entries each token adds, the numbers in each entry and the bytes each number takes. V1 67B stores 2,048 numbers in every one of its 95 layers. V4.1 has four storing layers rather than 40: layers 2, 8 and 14 each keep one entry for every two tokens, and layer 20 keeps one for every token, which comes to 2.5 entries per token. An entry is 512 numbers plus a 128-number search key. Those 640 numbers are held as 4-bit FP4 codes, with an 8-bit scale beside each small group; over 2.5 entries, the codes and scales come to 890 bytes. The windows are separate and sit in 8-bit FP8, outside the 890. [Chapters 7](07-smaller-entries.md) to [11](11-fewer-bits.md) take the factors one at a time: the entry, the entries a token reads, the layers that share a store, and the bits.

The report calls the machinery that shares stores and selections **Compressed Sparse Attention 2**, or CSA2 ([§2.3](https://arxiv.org/html/2609.19969v1#S2.SS3)). Four of the 40 layers build a store. Layers 2, 8, 14 and 20 also have an **indexer**, a small scorer that chooses 512 entries for a layer to read beyond its window; so do layers 24, 28, 32 and 36. The other 30 long-range layers reuse a store and a choice already made.

The 890 bytes is the **global** KV cache, the part DeepSeek says is always in HBM. Every layer also keeps a window of the last 128 tokens in full; the 40 windows add 2.7 MB per session, fixed and not in the 890 ([chapter 8](08-fewer-entries.md)). A serving system further keeps a **persistent** cache on SSD or in host memory, so a later request with the same prefix can skip the work. The report puts that persistent footprint at roughly one eighth of V4-Flash's, through a method called SWA Bounded Replay ([abstract](https://arxiv.org/html/2609.19969v1), [§1](https://arxiv.org/html/2609.19969v1#S1)). [Chapter 27](27-keeping-the-cache-for-days.md) treats it separately.

### A reader and a writer

A model does two kinds of work. **Prefill** is reading a prompt: the tokens are already known, so they can be handled together. **Decode** is writing the answer: one token at a time, each fed back as the next input. This book also calls them reading and writing. The report says the model uses about 8 billion parameters for each token read and 16 billion for each token written ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). The parameters a token actually uses are called **active** for that token.

A parameter is one number the model learned. In an ordinary dense network every token passes through every layer, so it uses every parameter. V4.1 instead gives each of its 40 layers 384 routed experts and one shared expert; a token uses 6 of the 384 and the shared one ([chapter 12](12-experts.md)). That is why a model with 763.2 billion released parameters can be used with about 8 or 16 billion for a single token.

The second saving is reading less of the network. The report splits the 40 layers into 20 encoder and 20 decoder layers ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). The decoder's global keys and values are projected from the encoder's output at layer 19, not built by each decoder layer from its own input ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). So most prompt tokens pass through layers 0 to 19 and layer 20's store, and stop before layer 21. The decoder still keeps a window of its own; making those windows is why the last 128 prompt tokens run through all 40 layers, as every answer token does. The report calls this nearly half of prefill computation ([§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2)). [Chapter 9](09-reading-with-half-the-network.md) follows the saving and the small approximation it accepts.

| | Reading a prompt (prefill) | Writing an answer (decode) |
|---|---|---|
| A typical token | A prompt token before the last 128 | A token of the answer |
| Layers run | 0 to 19, and layer 20's store | All 40 |
| Parameters used for a text token | 7,895,577,912 | 16,130,590,832 |
| Report's rounded figure | 8B | 16B |

*Active counts for a text token, calculated in [chapter 16](16-the-whole-model.md); the rounded figures reported in [§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1). The last 128 prompt tokens run through all 40 layers. Engram's projections and rows are counted in both columns.*

The report gives 8B and 16B as round figures and doesn't list the parts it included. The counts above are the book's reconstruction from the shard headers (calculated); they reach 16 billion for writing only by counting the head, the 129,280 by 5,120 matrix that turns a token's vector into one score for each vocabulary entry. Without the head, writing would use 15.5 billion. [What isn't public](#what-isnt-public) sets out the choices.

Reading cheaply per token is not cheap overall: a long prompt has many tokens, and an agent adds more every turn. The report calls the workload input-heavy ([§1](https://arxiv.org/html/2609.19969v1#S1)). The 20-layer encoder and the shrunken store are the two answers.

### Three sizes of one model

Three counts are in play. The first is the **backbone**: the embedding, the 40 layers and the head, leaving aside the path for pictures. The report puts it at 552 billion parameters ([§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)). The second is the **released model**, everything in the repository: the backbone, **Engram**'s two lookup tables before layers 1 and 14 with their projections (196 billion by the report, [§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)), the DSpark drafter trained after pre-training, and the path for pictures. Its count is 763,205,315,794 parameters, the number Hugging Face shows and the sum of the 48 shard headers (calculated, [chapter 16](16-the-whole-model.md)).

The gap is where most mistakes happen. 552 plus 196 is 748; the difference from 763.2 is mostly the 14.2-billion drafter and the 0.5-billion path for pictures, with about 0.5 billion from rounding. The exact parts are 551,566,180,464; Engram with its projections at 196,928,504,320; the drafter at 14,225,362,530; and the path for pictures at 485,268,480: 763,205,315,794 in all (calculated, [chapter 16](16-the-whole-model.md)). The report's 552B rounds the backbone; its 196B Engram figure is a little low against 196.9B. Its word "backbone" is not defined, though: without the picture path the backbone is 551.6 billion, with it 552.1 billion, and both round to 552 billion.

Parameters are not bytes. A parameter is a number learned; a byte is what storage charges for it. The released tensors use several formats: the routed experts are 4-bit FP4, attention matrices mostly 8-bit FP8, and a few smaller matrices sit in BF16 or FP32. In all, the weights and their scales occupy 510,286,023,000 bytes of tensor data (calculated, [chapter 16](16-the-whole-model.md)); the 48 files come to 510,296,712,944 bytes with their headers. On average a parameter takes 5.35 bits: the 4-bit numbers are packed, and the scales take space of their own. [Chapter 11](11-fewer-bits.md) explains the formats.

The **active** count is about 8 billion parameters for a token read and 16 billion for one written. It is not a fraction of the file size or of the whole backbone; it is the part of the network that does the arithmetic for one token, and it changes with the direction of the pass.

### The 1214 release

Names in this release carry dates. V4.1 is the architecture and training method described by the technical report released on 10 September 2026. V4.1-Flash-1017, released on 17 October, and V4.1-Flash-1214, released on 14 December, are updates under one API name, `deepseek-flash` ([changelog](https://api-docs.deepseek.com/updates/)). Each came with its own Hugging Face repository and model card. The book's architecture chapters use the 1214 files; where a number comes from the report, it describes September.

| Release | Date | What the files show | What DeepSeek says |
|---|---|---|---|
| V4.1-Flash | 10 September 2026 | First files of the design: 40 layers, four copies, 384 routed experts in each layer, two Engram tables and three DSpark blocks | A multimodal model with 8B active parameters for input and 16B for output; one quarter of V4-Flash's HBM cache and one eighth of its SSD cache ([announcement](https://api-docs.deepseek.com/news/news260910/)) |
| V4.1-Flash-1017 | 17 October 2026 | Chosen settings and model code the same as September's; template changed; weight shards differ from December's | A minor update with benchmark gains and shorter outputs; project development improved with "reinforcement learning with self-feedback" ([announcement](https://api-docs.deepseek.com/news/news261017/)) |
| V4.1-Flash-1214 | 14 December 2026 | New weights in all 48 shards; settings and model, kernel, vision and Engram code unchanged; new prompt encoder; tokenizer unchanged | Higher scores than 1017 on five benchmarks; shorter task time through parallel tool calls; no new technical report ([changelog](https://api-docs.deepseek.com/updates/), [announcement](https://api-docs.deepseek.com/news/news261214/)) |

*Status: in the code and repository metadata for "what the files show"; reported for "what DeepSeek says". The file comparison is [chapter 30](30-what-changed-in-1214.md)'s. "Chosen" files are its eleven code and settings files. Chapter 30 also defines a 30-file working subset of the 84 files common to the three trees: seven files in that subset change, including the encoder, two inference callers and the template as well as documentation and tests.*

Three kinds of change are easy to blur. **New weights**: all 48 shard identifiers differ between September and December, and between October and December, while the September and December index files agree on tensor names, shapes, count and total. **New prompt handling**: December's encoder returns a `_Prompt` recording which ranges are template controls, and `tokenize_prompt` encodes the rest without looking up special tokens; a `<｜Assistant｜>` typed in a user message then stays ordinary text ([chapter 30](30-what-changed-in-1214.md), [chapter 22](22-what-the-model-reads-and-writes.md)). **Same design**: configuration, model, kernel, vision and Engram files are byte-identical in all three releases. "Upgraded" on the card describes the weights and behaviour, not a new architecture.

DeepSeek's December card reports higher scores than 1017 on five benchmarks. The first is Terminal-Bench 4.1, at 61.1 against 39.2. Those are DeepSeek's own runs, with named harnesses and, for OSWorld, an offline subset of 82 tasks ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md#L45-L57)). The card also claims shorter task time through parallel tool calls at comparable output length; it comes with no new technical report.

Outside evidence is broader than the two studies detailed here. Artificial Analysis, using nine tests of its own, gives 1214 an Intelligence Index v5.1 score of 38 at max effort against 31 for 1017, and 16.4 minutes per index task against 11.7 ([Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash)). Bug Hunt Bench, which plants 105 bugs in two withheld production TypeScript repositories and runs the models in DeepSeek Harness through the DeepSeek API, reports 49.0 bugs fixed on average over three runs at max effort for 1214, against 42.7 over seven runs for 1017; it is a private, single-maintainer benchmark ([Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench/tree/24a4f04a6e08d4220d90500e23fb2738ad7870dd)). Both compare 1214 with 1017, not with September, on their own tasks and grading; neither reproduces DeepSeek's benchmark suites. LiveBench 2.0's 16 December release separately puts 1214 at overall 70.2 against 67.6 for 1017, and four more independent publishers are listed in [appendix F](../appendices/F-outside-evaluations.md). They support a direction of improvement, not a cause.

### How the book marks what it knows

Evidence about this model comes in five kinds: DeepSeek's words, DeepSeek's files, arithmetic from those, other people's stand-ins, and silence. A sentence can sound equally confident in all five. The book therefore attaches a label to every claim, and uses the labels the same way throughout.

| Label | What it means | Example here |
|---|---|---|
| **reported** | DeepSeek states it in a report, model card or announcement | 552B backbone parameters; 890 bytes per token |
| **in the code** | Read from a released file, such as `config.json` | 40 layers, width 5,120, 384 experts |
| **calculated** | Derived here from stated inputs, with the working shown | 763,205,315,794 released parameters; 16,130,590,832 used for a token written |
| **comparable** | Another model, method or open recipe standing in for a step DeepSeek hasn't described | An open training recipe used in a later chapter for an undisclosed stage |
| **not public** | DeepSeek withholds it | The data, optimiser and post-training recipe behind 1214 |

*The first three are the legend printed on every blueprint page. `comparable` is introduced in [chapter 17](17-data.md); gaps appear under the heading What isn't public in every chapter.*

The labels often describe the same object in different ways. A count can be reported and in the code at once; a sum can be calculated from reported inputs. The label says what kind of support a sentence has, not how important it is. A calculated number is only as good as its inputs and conventions, which is why its route is shown.

Labels also keep disagreements visible. The report calls Engram 196 billion parameters; the released tensors give 196.9 billion, so the round figure is a little low. The report says 552 billion backbone parameters but does not define "backbone"; [chapter 16](16-the-whole-model.md) finds 551.6 billion without the picture path and 552.1 billion with it. This book prints both and says what remains unsettled. Whenever the evidence runs out, the chapter says so under [What isn't public](#what-isnt-public) rather than filling the gap with a plausible guess.

### The route through the book

Figure 1.2 maps the way. The book has a Start chapter, seven numbered parts and 31 chapters.

![Figure 1.2. An eight-box map of the book in reading order, not to scale. The top row holds Start, chapter 1, The model you're going to build; Part I, Foundations, chapters 2 to 6; Part II, A smaller memory, chapters 7 to 11; and Part III, The rest of the network, chapters 12 to 16. An arrow loops from the top row down and back to the left into the bottom row. It holds Part IV, Pre-training, chapters 17 to 21; Part V, Post-training, chapters 22 to 25; Part VI, Serving, chapters 26 to 28; and Part VII, The 1214 release, chapters 29 to 31. Each box has a gloss. Start: the cache, the map, and how to read the book. Foundations: networks, tokens, attention, machines and parallelism. A smaller memory: smaller entries, fewer entries, half the network, shared stores, fewer bits. The rest of the network: experts, the four-copy stream, Engram, images and the count. Pre-training: data, optimisers, kernels, many GPUs, the 45T-token run. Post-training: prompt format, rewards, the post-training recipe, agents at scale. Serving: request path, persistent cache, DSpark drafting ahead. The 1214 release: measuring, what changed, the build plan. Foundations boxes are grey, the model design boxes blue, the training boxes green, and the service and release boxes pale orange; Start is white with an orange outline. A footer says a reader who knows Transformers can skip chapters 2 to 6 and 23, and that the design-only route takes chapters 7 to 16.](figures/01-2-route-through-the-book.svg)

*Figure 1.2. Seven parts, from a token to the training run, the service and the evidence, not to scale.*

Part I, Foundations (chapters 2 to 6), teaches what a network is, how text becomes tokens, what a Transformer layer does, how a GPU's memory works and how training is split across machines. Part II, A smaller memory (7 to 11), takes the four factors behind 890 bytes one at a time. Part III, The rest of the network (12 to 16), adds the experts, the four copies of the residual stream, Engram, the vision encoder and the count of the whole model.

Part IV, Pre-training (17 to 21), covers data, optimiser, kernels, the parallel split and the 45-trillion-token run. Part V, Post-training (22 to 25), covers conversation encoding, learning from rewards, the V4.1 recipe and agent training. Part VI, Serving (26 to 28), follows a request, the cache over days and DSpark. Part VII, The 1214 release (29 to 31), measures the model, compares the releases and turns the blueprint pages into a build plan.

Three routes are possible. A reader new to machine learning can read straight through; one who already knows Transformers can skip chapters 2 to 6 and 23; one who wants only the design can read chapters 7 to 16 after this one.

The chapters share a shape: a problem, an explanation through three figures, a blueprint page of settings, steps and formulas, a reader's check, what isn't public and sources. The foundation chapters swap the blueprint for what they leave out and open with three questions. This Start chapter has a blueprint of headline facts, not the settings of one mechanism.

The nearest existing book is [Build a DeepSeek Model (From Scratch)](https://www.manning.com/books/build-a-deepseek-model-from-scratch) (2026), by Raj Abhijit Dandekar, Rajat Dandekar, Sreedath Panat and Naman Dwivedi. It builds DeepSeek's earlier ideas in code: multi-head latent attention, mixture of experts, multi-token prediction, FP8, GRPO and distillation. This book is complementary. It takes the V4.1-Flash-1214 design, including the V4 and V4.1 changes that book does not cover, marks what is reported and what is counted, and ends with a build plan. It contains no runnable training code.

### The model at a glance

Figure 1.3 is the hand-off map. It shows where the parts sit, what is new beside the stack, and which chapter takes up each piece.

![Figure 1.3. A not-to-scale schematic of DeepSeek-V4.1-Flash-1214 with the chapter for each part attached. Forty layer columns run left to right. Layers 0 to 19 are the encoder: 0 and 1 are white and read only a 128-token window each, while 2 to 19 are light blue and also read a store; 2, 8 and 14 are dark blue because each builds one. Layers 20 to 39 are the decoder in pale orange; layer 20 is dark orange and builds the fourth store. Small orange ticks above layers 24, 28, 32 and 36 mark the later indexers. Two boxes above layers 1 and 14 say Engram, chapter 14, before layer 1 and before layer 14. A box above layers 37 to 39 says DSpark, chapter 28, a three-layer drafter with five drafts that reads the inputs of those layers. Under the strip, the layers are numbered 0 to 39, and four store boxes name layers 2, 8, 14 and 20: the first three one entry per two tokens, the last one entry per token. Three summary lines say that layers 0 and 1 read only their 128-token window while 2 to 39 also read a store; that four stores, eight indexers at layers 2, 8, 14, 20, 24, 28, 32 and 36, 2.5 entries per token of 640 numbers each, the layout and 4- and 8-bit formats make 890 bytes per token (chapters 7 to 11); and that the 40 windows add a fixed 2.7 MB not in the 890. A bottom panel, Inside every layer, has three boxes in a row: mHC, four copies of the stream, chapter 13; attention, a 128-token window plus 512 chosen entries, chapters 7 to 11; and a gate and experts, 6 of 384 routed plus 1 shared, chapter 12. A footer puts text tokens and DeepSeek-ViT image tokens at the input and the head's 129,280 scores at the output, and assigns training and post-training to 17 to 25, serving to 26 to 28, and measurement, the December change and the build plan to 29 to 31.](figures/01-3-model-at-a-glance.svg)

*Figure 1.3. The model at a glance: 40 layers in two halves, four stores, three extensions and the chapters that explain them.*

The strip is 40 equal columns: layers 0 to 19 are the encoder and 20 to 39 the decoder. Layers 0 and 1 read only their 128-token window; layers 2 to 39 also read a store. Layers 2, 8 and 14 build three stores, one entry per two tokens, and layer 20 builds the fourth, one per token. Eight layers run indexers; 30 reuse another layer's store and selection. Every layer keeps its own window ([chapters 7](07-smaller-entries.md) to [11](11-fewer-bits.md), [13](13-the-residual-stream.md), [16](16-the-whole-model.md)).

Three extensions stand beside that stack:

- **Engram** is the pair of large lookup tables, one before layer 1 and one before layer 14, that turns runs of 2, 3 and 4 tokens into rows of 256 numbers and adds what it finds to the four copies of the stream, through a gate for each; its tables and projections hold 196.9 billion parameters, though each text token reads only 48 rows ([chapter 14](14-engram.md)).
- **DeepSeek-ViT** is the 32-block vision encoder that cuts a picture into 14 × 14 pixel patches, merges each 3 × 3 block of patches into an image token and inserts those tokens in the prompt for the 40 layers to read ([chapter 15](15-images.md)).
- **DSpark** is the three-layer drafter, with 128 experts in each layer and 14.2 billion parameters, that takes the inputs of layers 37, 38 and 39 and proposes five tokens at a time for the main network to check in one pass; DeepSeek trained it in a separate stage after the backbone's pre-training, with the backbone frozen ([§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3), [chapter 28](28-dspark-drafting-ahead.md)).

Read the figure as a table of contents, not a count: the column widths carry no numbers and every count has its own chapter.

## The blueprint page

This page covers DeepSeek-V4.1-Flash-1214 at a glance: the settings a newcomer should know, the headline counts and what each includes, the order in which the parts meet a token, and what changed since September. Each value is derived and checked in the chapter named beside it.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `architectures` | `DeepseekV41ForCausalLM` | The class a library loads | In the code |
| `num_hidden_layers` | 40 | Layers, in two halves of 20 | Reported, and in the code |
| `hidden_size` | 5,120 | Numbers in a token's vector | Reported, and in the code |
| `vocab_size` | 129,280 | Token numbers 0 to 129,279; embedding rows and head scores | In the code |
| `max_position_embeddings` | 1,048,576 | Longest context, in tokens | Reported, and in the code |
| `n_routed_experts` | 384 | Routed experts in each layer | Reported, and in the code |
| `num_experts_per_tok` | 6 | Routed experts chosen for a token | Reported, and in the code |
| `n_shared_experts` | 1 | Expert every token uses | Reported, and in the code |
| `sliding_window` | 128 | Most recent tokens each layer reads in full | Reported, and in the code |
| `engram_layer_ids` | [1, 14] | Layers before which Engram adds its lookup | Reported, and in the code |
| `num_nextn_predict_layers` | 3 | Transformer blocks in DSpark's drafter | Reported, and in the code |

*In the code, from the [1214 `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json). The layer count, width, context, expert counts, window, Engram layer positions and the three DSpark blocks are also reported in [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1), [§2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2) and [§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3).*

### The headline counts

| Quantity | Value | What it counts | Derivation |
|---|---|---|---|
| Backbone parameters | 551,566,180,464 | Embedding, 40 layers, compressors and indexers, head | [Chapter 16](16-the-whole-model.md); report's 552B |
| Engram, with projections | 196,928,504,320 | Two tables before layers 1 and 14, plus their projections | [Chapter 14](14-engram.md); report's 196B |
| DSpark drafter | 14,225,362,530 | Three layers and small heads; shares the embedding and head | [Chapter 16](16-the-whole-model.md) |
| Path for pictures | 485,268,480 | DeepSeek-ViT, its projector and three markers | [Chapter 15](15-images.md) |
| **Released parameters** | **763,205,315,794** | **The four rows above, from 48 shard headers** | [Chapter 16](16-the-whole-model.md) |
| Weight data | 510,286,023,000 bytes | Tensors and scales; headers add 10,689,944 bytes | [Chapter 16](16-the-whole-model.md) |
| Used for a token read | 7,895,577,912 | Encoder layers 0 to 19, layer 20's store, Engram, embedding | [Chapter 16](16-the-whole-model.md); report's 8B |
| Used for a token written | 16,130,590,832 | All 40 layers, Engram, embedding and head | [Chapter 16](16-the-whole-model.md); report's 16B |
| Global cache | 890 bytes per token | 2.5 entries at 640 numbers each, in 4-bit codes with 8-bit scales | [Chapters 7 to 11](11-fewer-bits.md); reported |
| Pre-training tokens | 45 trillion | Multimodal text and images | [Chapter 21](21-the-pre-training-run.md); reported, §1 |

*Calculated from the 48 shard headers, as chapter 16 shows, for the first eight rows. The 890 bytes is reported in [Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1) and rebuilt in chapters 7 to 11; the 45 trillion is reported in [§1](https://arxiv.org/html/2609.19969v1#S1). The report's round figures 552B, 196B, 8B and 16B are quoted beside the exact counts; the 551,566,180,464 excludes the 485,268,480 picture path, and with the path the backbone is 552,051,448,944, still 552B.*

### Order of steps

Status: in the code, from [`Transformer.forward`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1246-L1275) in `inference/model.py`, for the order of embedding, copies, Engram, drafter taps and head; the split into two halves and the early stop of prompt tokens follow the report's [§2.2](https://arxiv.org/html/2609.19969v1#S2.SS2) and [§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1).

1. **Tokenise and embed.** Text becomes token numbers from 0 to 129,279, and each picks a row of 5,120 numbers. A picture becomes image tokens through DeepSeek-ViT and its projector (chapters 3, 15 and 22).
2. **Copy four times.** Single-Pass mHC carries four copies of the vector (chapter 13).
3. **Encode the prompt.** Layers 0 to 19 run on every prompt token. Layers 2, 8 and 14 build three stores, each with one entry per two tokens. Every layer reads its own 128-token window and, from layer 2 on, 512 entries chosen by an indexer. Before layers 1 and 14, Engram adds its lookup (chapters 7 to 14).
4. **Make the decoder's store and stop early.** Layer 20 builds the fourth store, one entry per token, from layer 19's output. Most prompt tokens stop there; the last 128 go on (chapters 9 and 10).
5. **Decode.** Layers 20 to 39 run on those last 128 prompt tokens and on every token written. DSpark reads the inputs of layers 37 to 39 and proposes five draft tokens (chapters 9 and 28).
6. **Score and choose.** The four copies mix into one, and the head returns 129,280 scores. One token is chosen and fed back (chapter 16).

The same counts as formulas:

```text
backbone = embedding + 40 × layer + compressors and indexers + head
         = 661,913,600 + 40 × 13,754,511,990 + 61,868,544 + 661,918,720
         = 551,566,180,464
released = backbone + Engram + drafter + pictures
         = 551,566,180,464 + 196,928,504,320 + 14,225,362,530 + 485,268,480
         = 763,205,315,794
weights  = 510,286,023,000 bytes

read     = 7,895,577,912        reported as about 8B
write    = 16,130,590,832       reported as about 16B
cache    = 890 bytes per token, global KV in HBM

V1 ÷ V4.1       = 389,120 ÷ 890 = 437.2
V4-Flash ÷ V4.1 = 3,514 ÷ 890   = 3.95
```

The block is a summary, not a proof. The first sum is [chapter 16](16-the-whole-model.md)'s: 13,754,511,990 is one layer's parameter count, and 61,868,544 covers four compressors and eight indexers. Engram's row includes its projections; the drafter's includes its three layers and small heads; the picture path includes the vision encoder, its projector and three markers. The read and write counts are chapter 16's, rounded to 8B and 16B. The block leaves out everything that changes with context length: the entries read and candidates scored ([chapter 16](16-the-whole-model.md)).

The counts are a reading guide. [Chapters 7](07-smaller-entries.md) to [11](11-fewer-bits.md) take the 890 bytes apart: the entry, the entries a token reads, the layers that share a store and the bits. [Chapters 12](12-experts.md) to [16](16-the-whole-model.md) take the 552-billion backbone and the 763-billion total. Chapters 17 to 21 turn to the 45-trillion-token run, 22 to 25 to the prompt format and post-training, 26 to 28 to serving and DSpark, and 29 to 31 to measurement, the December changes and the build plan.

### Changed since September

| | September V4.1-Flash | December V4.1-Flash-1214 |
|---|---|---|
| Configuration and model code | 40 layers, width 5,120, four copies, 384 experts; model, kernel, vision and Engram code | Byte-identical files and values |
| Weights | 96,085 tensors in 48 shards; index total 510,286,023,000 bytes | Same names, shapes, count and total; all 48 shard object identifiers differ (new contents) |
| Prompt path | `encode_messages` returns a plain string; tokenizer sees flat text | `_Prompt` records control spans; `tokenize_prompt` keeps typed control-like text literal in user and tool text; two callers changed |
| Template | Reference Jinja template; encoder authoritative | Template changed in October and December; encoder still authoritative |
| Report | V4.1 technical report, describing the September model | No new report; [changelog](https://api-docs.deepseek.com/updates/) says V4.1 Flash was jointly trained on NVIDIA and Ascend 950DT GPUs |
| Evidence | Report's own benchmark tables | Model card's own scores; outside evaluations test 1214 against 1017 ([chapter 29](29-measuring-the-model.md)) |

*Status: in the code and repository metadata for the first four rows, from the pinned files in [chapter 30](30-what-changed-in-1214.md); reported for the last two. October's release sits between the columns: its code matches September's except the template, and its weight shards differ from December's. The comparison excludes READMEs, tests and examples. Within the 30-file working subset defined in chapter 30, 23 files are unchanged and seven changed; across all 84 files common to the three trees, 58 changed.*

## The reader's check

Work out how many times smaller V4.1-Flash's cache per token is than V1 67B's and V4-Flash's, and how much memory V1's rate and V4.1's need at a million tokens. You need:

- The bytes per token: V1 67B, 389,120; V4-Flash, 3,514; V4.1-Flash, 890 ([Figure 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S0.F1)).
- One million tokens is 1,048,576 tokens.
- The book counts a GB as 10⁹ bytes and an MB as 10⁶ bytes.

Try it before reading on.

| Quantity | Working | Result |
|---|---|---|
| V1 67B against V4.1-Flash | 389,120 ÷ 890 | 437.2, about 437× |
| V4-Flash against V4.1-Flash | 3,514 ÷ 890 | 3.95, about 4× |
| V1 67B at 1,048,576 tokens | 389,120 × 1,048,576 | 408,021,893,120 bytes = 408 GB |
| **V4.1-Flash at 1,048,576 tokens** | **890 × 1,048,576** | **933,232,640 bytes = 933 MB** |

The divisions match the report's "approximately 4-fold and 437-fold reductions" ([Figure 1 caption](https://arxiv.org/html/2609.19969v1#S0.F1)): 437.2 rounds to 437, and 3.95 rounds to 4. At a million tokens, V4.1's global cache is 933 MB and V1's rate would be 408 GB (calculated). These totals cover the 890 bytes per token only: they leave out each layer's fixed 128-token window, which adds 2.7 MB per session.

**A second check.** Split the 763,205,315,794 released parameters into four parts. Add the backbone's 551,566,180,464; Engram's 196,928,504,320 with its projections; the drafter's 14,225,362,530; and the 485,268,480 for the path of pictures. The sum is 551,566,180,464 + 196,928,504,320 + 14,225,362,530 + 485,268,480 = 763,205,315,794 (calculated). That is exactly the count from the 48 shard headers. The report rounds the first part to 552B and the second to 196B; the exact parts add to the exact total. If the picture path is added to the backbone, it comes to 552,051,448,944, still 552B to the nearest billion.

## What isn't public

- **How the 1214 weights were trained.** 1214 came without a technical report. Its card and [December announcement](https://api-docs.deepseek.com/news/news261214/) report scores, examples and capabilities; the [changelog](https://api-docs.deepseek.com/updates/) says only that V4.1 Flash was "jointly trained on NVIDIA and Ascend 950DT GPUs". It gives no data, optimiser, post-training stages, accelerator counts or training dates. The October announcement's "reinforcement learning with self-feedback" refers to 1017, not 1214 ([chapter 30](30-what-changed-in-1214.md)), so the architecture can be rebuilt from files but the recipe cannot.
- **What the 552-billion backbone includes.** The report doesn't define backbone. The embedding, 40 layers, compressors and indexers and head come to 551,566,180,464; adding the path for pictures gives 552,051,448,944. Both round to 552B. Only the files' total, 763,205,315,794, fixes what the release contains ([chapter 16](16-the-whole-model.md)).
- **How the 8 and 16 billion were counted.** The report gives the approximate figures and no list of the parts. [Chapter 16](16-the-whole-model.md)'s reconstruction reaches 7,895,577,912 for a token read and 16,130,590,832 for one written. The writing total includes the head, 661.9 million parameters, which reading doesn't use; without it, writing would be 15.5 billion. The two counts are a scale, not line-item budgets DeepSeek published.
- **What the base model was, and what it scored before post-training.** The report's [Table 1](https://arxiv.org/html/2609.19969v1#S4.T1) gives base-model results for DeepSeek-V4.1-Flash-Base. No base weights for V4.1 are released, and no base state for 1214 is named. The report's base scores therefore measure the September starting point, not the state from which 1214's post-training began.
- **A like-for-like comparison of 1214 with September.** The December card compares 1214 with 1017, and the report's tables measure the September model; no public table puts 1214 and September through the same harness. Some outside evaluations put both weights on the same test: [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) reports 38 against 31 on its Intelligence Index v5.1 using its own harness; [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench/tree/24a4f04a6e08d4220d90500e23fb2738ad7870dd) reports 49.0 of 105 against 42.7 at max effort using its own bug tasks and grading while running the models in DeepSeek Harness through the API; and LiveBench 2.0 reports 70.2 against 67.6. They support a direction of improvement over 1017 without replicating DeepSeek's table or measuring September. Four further independent publishers had posted 1214 results by the same date; [appendix F](../appendices/F-outside-evaluations.md) records all six sets. The size of any change against September, and its cause, are not established.
- **Why the widths were chosen.** The report gives 40 layers, a width of 5,120 and 384 routed experts with 6 chosen. It doesn't explain these values or give ablations. A builder can copy the settings but cannot tell from the report which of them matter, or by how much.

## Next

DeepSeek-V4.1-Flash-1214 is now on the table: 763.2 billion released parameters, 40 layers in two halves and a global cache of 890 bytes per token, 437 times smaller than V1's. None of those numbers means much without the machinery beneath them. [Chapter 2](02-networks-that-learn.md) starts at the bottom, with a network of a few numbers that learns from its mistakes.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), abstract, §1, §2.1, §2.2, §2.3, §2.4.2, §2.4.3, §4.2.1, Figure 1 | 552B and 196B counts, 8B and 16B active, 890 bytes, 1M context, CED, CSA2, Engram, DSpark, 45T tokens | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json`, model card, prompt encoder, README, weights index | `deepseek2026v41flash1214` |
| [DeepSeek-V4.1-Flash repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | September design, repository and report | `deepseek2026v41flashrepo` |
| [DeepSeek-V4.1-Flash-1017 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | October weights, template and model card | `deepseek2026v41flash1017` |
| [Change Log](https://api-docs.deepseek.com/updates/) | Release dates, API name, hardware, scores and parallel tool calls | `deepseek2026changelog` |
| [V4.1-Flash-1214: More Autonomy, Less Effort](https://api-docs.deepseek.com/news/news261214/) | December release and its claims | `deepseek2026news1214` |
| [V4.1-Flash-1017: Wish-Driven Programming Made Real](https://api-docs.deepseek.com/news/news261017/) | October release and the self-feedback hint | `deepseek2026news1017` |
| [DeepSeek-V4.1-Flash: Smarter, Faster, More Efficient](https://api-docs.deepseek.com/news/news260910/) | September release, 8B and 16B active, cache ratios | `deepseek2026news0910` |
| [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash) | Independent Intelligence Index result for 1214 against 1017 | `artificialanalysis2026v41flash1214` |
| [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench) | Third-party 105-bug result for 1214 against 1017, run in DeepSeek Harness and API; snapshot at commit 24a4f04a | `huryn2026bughunt` |
| [Build a DeepSeek Model (From Scratch)](https://www.manning.com/books/build-a-deepseek-model-from-scratch) | The nearest existing book and its scope | `dandekar2026deepseek` |
