# 31. The build plan

*Part VII, The 1214 release. First draft, 22 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Thirty chapters took DeepSeek-V4.1-Flash-1214 apart. This one puts the work of building it in order. It gathers what the blueprint pages fixed, marks where the public record stops, and ends with a smaller version of the model, about a thousandth of the size, to try the plan on first. The order is this book's. DeepSeek hasn't published how it organised its own work.

**New to this?** Read [chapter 1](01-the-model-youre-going-to-build.md) for what the model does, and [chapter 16](16-the-whole-model.md) for all of its parts in one place.

**Already know how large models are built?** Skip to [Choices the record leaves open](#choices-the-record-leaves-open) and [A thousandth of the size](#a-thousandth-of-the-size), then go to [the blueprint page](#the-blueprint-page).

## The problem

A builder with every blueprint page of this book still faces four problems:

- **The public parts aren't the hard parts.** The settings, the weights and the code that runs the model are public down to the last number. The data, the training code and the tasks for post-training have to be made from scratch.
- **The choices are tied together.** The shapes decide the memory, the memory decides how the model is split across GPUs, the split decides the speed, and the speed decides what the schedule costs.
- **The full run happens once.** It takes about 447,000 steps and 4.3 × 10²⁴ operations ([chapter 21](21-the-pre-training-run.md)). A mistake found at the end costs the whole run.
- **The evidence comes in grades.** Some values are reported, some are only in the code, some are worked out, some are borrowed from others, and some are missing. A plan has to keep them apart.

## How it works

The first part puts the work in order, and the second sorts the evidence. The next five follow the order, from the prompt format to serving. The last two list the choices the record leaves open, and show how to try the plan at a thousandth of the size.

### Six stages and what each waits for

Figure 31.1 divides the work into six stages. Each one ends at a **hold point**, a test that must pass before the next stage begins. The stages follow what each needs from the one before:

1. **The prompt format and the data.** Every training example is written in the prompt format, so both come first.
2. **The shapes.** The settings decide the size of every matrix.
3. **The memory and the split.** The sizes decide how much memory training needs, and so how the model is spread over GPUs.
4. **Short runs, then the long run.** The speed of the split decides what the schedule costs.
5. **After pre-training.** The drafter and post-training start from the finished base model.
6. **Serving.** The final weights go into the serving engine, and its memory is measured.

Five kinds of work run beside the stages, as the lanes in the lower half of the figure. Tests are written before the stages they judge. The data pipeline grows while the shapes are fixed. Trials with a smaller version start once the model code exists. Tasks for post-training can be built long before there's a base model to train on them. And the released weights let a serving engine be built and tested from the start.

![Figure 31.1. Six boxes in a row show the stages of the build, in order: the prompt format and the data, the shapes, the memory and the split, short runs and then the long run, after pre-training, and serving. Under each box, an orange mark names the hold point that ends the stage, with what must pass there. H1: the encoder's tests pass, typed marks stay text, and batches are as planned. H2: the counts come out exactly, and one layer matches the released code. H3: two layouts give the same loss and gradients, with memory and speed measured. H4: scores rise as planned, and a restart continues the same. H5: held-out scores, effort, and the builder's own tests for harmful requests. H6: the cache as calculated, a drafter that changes nothing, and the replay measured. Below, five lanes show work beside the stages. Tests and evaluation span all six stages. The data pipeline runs from stage 1 to 4, trials with the smaller version from stage 2 to 4, and tasks and checks for post-training from stage 2 to 5. A serving engine, built with the released weights, spans all six.](figures/31-1-build-dependencies.svg)

*Figure 31.1. Six stages, six hold points, and the work that runs beside them.*

The released weights help in one more way. Loaded into the builder's own code, they allow a test at full size before any training. The same weights and the same text must give the same output as DeepSeek's own [inference code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py), up to rounding.

### What the record settles

Not every value in this book is equally firm. The status marks of the blueprint pages sort them, and they decide what a plan can take as given:

| Grade | Example | What it can settle |
|---|---|---|
| Reported, and in the code | 40 layers of 5,120 numbers, and 890 cache bytes per token | The shapes to build |
| Reported for September only | 45 trillion tokens, in batches of 100.6 million | A first schedule, not 1214's |
| In the code only | The layer map, the number formats, and how typed marks are read | How each part works, and tests of the prompt format |
| Calculated | 763,205,315,794 parameters, and 4.32 × 10²⁴ operations | Budgets of memory and compute |
| Comparable, from others | NVIDIA's port and its recipes, and Hugging Face's playbook | Starting points to test, not DeepSeek's choices |
| Not public | The data pipeline, DeepSeek's training code and split, the post-training data, and 1214's recipe | Only the builder's own tests |

*The grades refine the five marks used across the book: reported, in the code, calculated, comparable and not public.*

The comparable row carries more weight than it seems. NVIDIA's port of V4.1 to Megatron-LM is the nearest thing to open training code ([pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)). Its README calls it a draft for training the text model, without vision, DSpark or FP4 training ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L1-L5)). Its integration note adds that it isn't a claim to train the released model to the same result ([note](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/DSV41_INTEGRATION.md?plain=1#L26-L27)). So the port shows one way the parts fit together, not DeepSeek's way.

### First the prompt format and the data

The prompt format comes with the released files. They hold the tokeniser, with its 129,280 entries ([chapter 17](17-data.md)), and the encoder that turns conversations, thinking and tool calls into tokens ([chapter 22](22-what-the-model-reads-and-writes.md)). Effort is a whole number from 1 to 100 ([chapter 22](22-what-the-model-reads-and-writes.md#how-hard-to-think)). Since 1214, marks typed by a user stay ordinary text ([chapter 30](30-what-changed-in-1214.md#prompts-built-more-safely)). Training data has to be written in exactly this form, or the trained model won't fit the released programs.

The data is the least public part. The V4.1 report gives its size, 45 trillion tokens ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)), and four of its rules ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)):

- **Collect.** Common Crawl is the only source named, as the new start of DeepSeek's crawl for pages with pictures.
- **Filter.** Text written by less capable models, and poor machine translation, is taken out.
- **Mix.** Text alone and text with pictures stand at 7 to 1. That makes 39.375 trillion tokens of text and 5.625 trillion of mixed data, or 88.0 million and 12.6 million in each batch of 100.6 million (calculated).
- **Pack.** Documents fill the sequences so closely that at most 1 token in 10,000 is padding.

Everything else, from the other sources to the thresholds of the filters, is the builder's to choose and test ([chapter 17](17-data.md)). So the data pipeline starts at once, as a lane of its own in Figure 31.1, and has to be ready when the long run begins.

The first hold point, H1, checks this stage. The encoder's own test program must pass, and typed marks must stay text. A packed batch, read back, must have its document masks and its padding as planned.

### Then the shapes, counted

Copying the released settings gives every shape. Counting them gives the first targets: 763,205,315,794 parameters, 510,286,023,000 bytes, and 890 cache bytes per token ([chapter 16](16-the-whole-model.md)). Almost all of the size, 97%, sits in the routed experts and Engram's tables (calculated).

So the second hold point, H2, is a count that has to come out exactly. A layer of the builder's code must also match the released code. With the same weights and the same input, the two must give the same output, up to rounding.

Changing a shape is harder than copying it. DeepSeek's report says only that "a scaling ladder over model parameters and training data" guided its large runs ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). It gives neither the sizes nor the results. Without them, the usual tool is a trial: a short run that changes one thing and keeps the rest.

Hugging Face's Smol Training Playbook gives two rules for trials: change one thing at a time, and never change anything that hasn't been tested ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)). It also marks their limit. A change that hurts a small model can be ruled out for a large one. A change that helps a small model still has to prove itself over more tokens.

That is the job of the smaller version in this plan ([A thousandth of the size](#a-thousandth-of-the-size)). It can't choose the large model's shapes, but it can rule out changes cheaply.

### Memory decides the split

Training holds far more than the weights. Each parameter also needs its gradient and the optimiser's running averages. Muon updates 72.1% of the parameters and Sinkhorn balancing 25.9%, which leaves AdamW only 602,224 of them. The other 1.9% are the drafter and the vision encoder, whose optimisers DeepSeek doesn't name ([chapter 18](18-optimisers.md#who-updates-what)). NVIDIA's fine-tuning recipe keeps 10 bytes for each trained parameter. At that rate, the training state comes to 7.48 TB. That fills at least 94 GPUs of 80 GB before a single activation is stored ([chapter 20](20-splitting-the-model-across-gpus.md#the-readers-check)).

How the state is spread follows from the parts. Muon needs each matrix whole on one GPU, the experts are dealt out among GPUs, and Engram's tables are divided by rows ([chapter 20](20-splitting-the-model-across-gpus.md)). NVIDIA's benchmark recipe is one tested answer. It runs on 128 GB300 GPUs with no pipeline, at 871.3 TFLOP/s per GPU and 16.186 seconds a step. But it uses made-up data, with the experts forced into balance ([chapter 20](20-splitting-the-model-across-gpus.md#the-nearest-open-version)).

More GPUs aren't always faster. Each one has less arithmetic to do, but they have more to send each other. How to Scale Your Model, an open guide to such estimates, puts the limit plainly. Once the traffic takes longer than the arithmetic, adding chips no longer speeds things up as it should ([guide](https://jax-ml.github.io/scaling-book)).

The third hold point, H3, tests the split itself. The same weights and the same batch, run in two layouts, must give the same loss and gradients, up to rounding. The port's own integration test ran a cut-down model, 24 blocks and 48 experts with Engram switched off, for 12 steps on 16 GB200 GPUs ([note](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/DSV41_INTEGRATION.md?plain=1#L34-L40)). Its notes add that the small checks don't show equal gradients for the full model ([note](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/DSV41_INTEGRATION.md?plain=1#L53-L55)).

So this test has to run at full size, for a few steps. It also measures the two numbers the schedule needs: the memory on each GPU, and the time of a step.

### Short runs before the long one

The schedule is September's, as chapter 21 sets it out. The batch is 100.6 million tokens from the first step to the last. The learning rate rises over 2,000 steps to 2.6 × 10⁻⁴, holds to 28 trillion tokens, falls to a tenth by 40 trillion and holds again. Sequences are 64K tokens long, and 1M from 34 trillion ([chapter 21](21-the-pre-training-run.md)).

A few stretches at full size come first. They check what a smaller version can't: the memory at the real batch, the speed of the real split, and the loss over the first thousands of steps.

Stability is the next risk. V4's run met loss spikes, and DeepSeek answered them with clamps inside the experts and with Anticipatory Routing, a mode that runs only after a spike ([chapter 21](21-the-pre-training-run.md#when-the-loss-jumps)). V4.1's report says its run had no instability ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). The clamps stay, but whether the routing mode was on, ready or left out isn't known. A plan keeps it ready.

The run's length follows from its speed. NVIDIA's benchmark reaches 8,098 tokens a second on each GPU. At that speed, 45 trillion tokens take 1.5 million GPU hours ([chapter 21](21-the-pre-training-run.md#what-it-cost)). On 1,024 GPUs that's about 63 days, if the speed held at that size (calculated). DeepSeek's own count of GPUs and days isn't public.

Trials cost GPU hours too. For the Smol playbook's model, trials and debugging took 161,280 GPU hours, more than half the 276,480 of its main run ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)). A budget that leaves them out is too small.

The fourth hold point, H4, comes during the long run. The base model is tested at fixed points, as in [chapter 21](21-the-pre-training-run.md#judging-a-base-model), and the scores must rise as planned. A run restarted from a checkpoint must also continue with the same loss.

### After pre-training

The drafter comes first. Its three layers, with 14.2 billion parameters, train after pre-training while the main network stays frozen. During post-training, it goes on training beside the main network, without changing it ([§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3), [chapter 28](28-dspark-drafting-ahead.md#training-the-drafter)). NVIDIA has a recipe for the first of these two steps, though its stability at full size is still untested ([chapter 28](28-dspark-drafting-ahead.md#what-isnt-public)).

Post-training has three stages: SFT, then RL, then on-policy distillation. DeepSeek says it introduced no new algorithm for them, and spent its effort on the data and the tasks instead ([§5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). Each task is a problem, an environment and a check of the answer ([chapter 25](25-training-agents-at-scale.md)). More than 40 teachers pass what they learned to one student ([chapter 24](24-post-training-v41.md#many-teachers-one-student)).

So the tasks are the second long lane in Figure 31.1. They can be built and checked long before the base model exists, with the released model to try them on.

The fifth hold point, H5, runs the same tests before and after each stage. They cover scores on held-out tasks, whether effort changes the length of thinking, and the builder's own tests for harmful requests. Neither the V4.1 report nor the V4 report describes tests of the last kind, so they can't be copied.

The last stage is serving, and much of it can be checked by arithmetic. At a million tokens, one sequence's stores take 890 × 1,048,576 = 933,232,640 bytes (calculated). The windows of the 40 layers add 40 × 128 × 528 = 2,703,360, whatever the length ([chapter 7](07-smaller-entries.md#what-is-stored)).

When the windows are dropped between turns, the last 128 tokens are read again, and the report gives no measure of the error this adds ([chapter 27](27-keeping-the-cache-for-days.md#when-the-windows-are-gone)). So the sixth hold point, H6, measures it. It runs the builder's own long prompts with and without the replay. It also checks the cache against the arithmetic, and that the drafter doesn't change the answers ([chapter 28](28-dspark-drafting-ahead.md#why-the-answers-dont-change)).

### Choices the record leaves open

Eight choices can't be copied, because the record doesn't settle them. Figure 31.2 lists what the record gives for each, and the cheapest test that could decide it.

![Figure 31.2. A table of eight choices that the public record doesn't settle. For each, it gives what the record offers, the cheapest test that could decide it, and where that test runs. Four tests run on one GPU with the smaller version. They cover the data's shares and filters, where the record gives a 7 to 1 mix and one named source, width and depth, where it gives the final shapes and a ladder named without results, the formats of the optimiser's state, and FP4 training, where V4 describes quantisation-aware training. The split needs a few steps at full size, to compare the same weights in two layouts. Stability measures, and the data and teachers of post-training, need long runs at full size. 1214's recipe can't be tested, since only the path of its weights from October is known.](figures/31-2-decision-matrix.svg)

*Figure 31.2. Eight open choices, what the record gives, and where the cheapest test runs.*

Four of them can be tried on one GPU with the smaller version: the data mix, a change of shape, the formats of the optimiser's state, and quantisation-aware training in FP4 ([chapter 11](11-fewer-bits.md#getting-used-to-fp4)). The split needs a few steps at full size. Stability and post-training show themselves only over long stretches at full size. And 1214's recipe can't be tested at all, since only the path of its weights is known ([chapter 30](30-what-changed-in-1214.md#how-far-the-weights-moved)).

A plan doesn't have to settle all eight at once. It copies the release where the record is clear, and tests one choice at a time where it isn't. Each result can then be traced to one change.

### A thousandth of the size

Two small versions exist already, and each tests something different:

- **The code's own model.** The defaults in 1214's model code describe a small model that `python model.py` can run, not the released shapes ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L45-L48)). It has 5 layers of 1,024 numbers, with 8 experts of which 2 are chosen ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L56-L65)). The file's main block builds it on one GPU, without trained weights, and runs it on random tokens with a drafter ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1298-L1312)). It shows that the code runs.
- **NVIDIA's smoke test.** The port's README gives a configuration for one GPU. It has three blocks of 256 numbers, 8 experts of which 2 are chosen, and sequences of 1,024 tokens. It trains for 10 steps on made-up data, with a vocabulary of 256 ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L13-L34)). It shows that training runs.

Neither learns from real text in the real format. The smaller version in Figure 31.3 is this book's design for that. It keeps every kind of part: windows, stores that merge pairs of tokens or keep every one, indexers, Engram, the experts, and mHC's four copies. It keeps the vocabulary of 129,280 entries too, so the tokeniser, the prompt format and the data pipeline are the real ones.

Everything else shrinks. There are 16 layers of 512 numbers instead of 40 of 5,120, and 64 experts in each layer, of which 4 are chosen. Engram's rows hold 32 numbers instead of 256, and the drafter and the vision encoder are left out. The blueprint page lists every setting.

![Figure 31.3. Three parts. The first shows where the parameters sit, as two bars of 100%. Of the release's 763,205,315,794 parameters, routed experts take 71.2%, Engram's tables 25.8%, the embedding and head 0.17%, and other parts 2.8%. Of the smaller version's 775,426,464, routed experts take 51.9%, Engram's tables 25.4%, the embedding and head 17.1%, and other parts 5.6%. The second part shows cache bytes per token. The release's 890 come from layers 2, 8 and 14, with 178 bytes each, and layer 20, with 356. The smaller version's 712, 80% as much, come from layers 2 and 5, with 178 each, and layer 8, with 356. The third part compares four sizes. The code's own model, 5 layers of 1,024 with 8 experts, runs untrained on one GPU and shows that the code runs. NVIDIA's smoke test, 3 blocks of 256, trains for 10 steps on made-up data. The smaller version learns from real data on one GPU and shows what a change does. The release needs at least 94 GPUs for its state alone, and only it shows the split, the speed, stability and quality.](figures/31-3-testbed-map.svg)

*Figure 31.3. Where the parameters sit at two sizes, the cache of each, and what each small version can test.*

The smaller version has 775,426,464 parameters, and the release has 984 times as many ([the reader's check](#the-readers-check)). Its cache shrinks far less, to 712 bytes per token, 80% of the release's 890. An entry keeps its full size of 356 bytes, since the heads keep their 512 numbers and the indexer's keys their 128.

Some things survive the shrinking. Every part's code runs as in the release, and the data pipeline, the prompt format, the schedule's shape and the optimisers' rules are the real ones. Hold points H1 and H2 can be rehearsed on it, with one layer compared against the released code on the same random weights.

Other things don't. The shares change: the embedding and the head take 17% of the smaller version, against 0.17% of the release (calculated). Routing among 64 experts isn't routing among 384, and one GPU sends no traffic to others. On an older GPU, the port's MXFP8 path for the indexer can't be tried, since it needs NVIDIA's SM100 generation or later ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md?plain=1#L5-L8)). And a small model's quality says little about a large one's. So the smaller version rules changes out, as the playbook advises, and the full size has the last word.

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

This page gathers the plan: the settings it starts from, the stages and their hold points, the smaller version, the order of steps and the formulas. The settings come from `config.json` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)).

### Settings the plan starts from

| Setting | Value | What it fixes | Status |
|---|---|---|---|
| `vocab_size` | 129,280 | The tokeniser, the embedding and the head | In the code |
| `hidden_size` | 5,120 | The width of every layer | In the code |
| `num_hidden_layers` | 40 | The depth | In the code |
| `n_routed_experts` | 384 | The routed experts in each layer | In the code |
| `num_experts_per_tok` | 6 | The experts each token uses | In the code |
| `moe_intermediate_size` | 2,304 | The width inside an expert | In the code |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | The four layers that store, and so the cache | In the code |
| `engram_num_embeddings` | `[384006168, 384016682]` | The rows of Engram's two tables | In the code |
| `max_position_embeddings` | 1,048,576 | The longest sequence | In the code |
| `num_nextn_predict_layers` | 3 | The drafter's layers | In the code |

### Stages and hold points

| Stage | Hold point | What must pass | Cheapest test |
|---|---|---|---|
| 1. The prompt format and the data | H1 | The encoder's tests, typed marks read as text, and packed batches as planned | The encoder's test program, and one batch read back |
| 2. The shapes | H2 | 763,205,315,794 parameters, 890 cache bytes per token, and one layer that matches the released code | One layer of the released weights, run in both programs |
| 3. The memory and the split | H3 | The same loss and gradients in two layouts, with the memory and the speed measured | A few steps at full size in each layout |
| 4. Short runs, then the long run | H4 | Scores that rise as planned, and a restart that continues with the same loss | Tests at fixed points, and one planned restart |
| 5. After pre-training | H5 | Held-out scores, effort that changes the length of thinking, and the builder's own tests for harmful requests | The same tests before and after each stage |
| 6. Serving | H6 | The cache as calculated, answers the drafter doesn't change, and the replay's error measured | Long prompts, run with and without the replay |

*This book's plan. Each stage starts when the hold point before it passes.*

### The smaller version

| Setting | Smaller version | Release |
|---|---|---|
| `n_layers` | 16 | 40 |
| `dim` | 512 | 5,120 |
| `n_heads` | 8 | 64 |
| `q_lora_rank` | 128 | 1,280 |
| `o_groups` and `o_lora_rank` | 4 and 128 | 8 and 1,024 |
| `n_routed_experts` and `n_activated_experts` | 64 and 4 | 384 and 6 |
| `moe_inter_dim` | 256 | 2,304 |
| `compress_ratios` | 0 in layers 0 and 1, 2 in layers 2 to 7, 1 in layers 8 to 15 | 0 in layers 0 and 1, 2 in layers 2 to 19, 1 in layers 20 to 39 |
| `kv_source_layers` | `[2, 5, 8]` | `[2, 8, 14, 20]` |
| `index_source_layers` | `[2, 5, 8, 10, 12, 14]` | `[2, 8, 14, 20, 24, 28, 32, 36]` |
| `candidate_source_layer` | 8 | 20 |
| `engram_layer_ids` | `[1, 5]` | `[1, 14]` |
| `engram_vocab_size` | 128,000 | 16,000,000 |
| `engram_num_embeddings` | `[3076150, 3082124]` | `[384006168, 384016682]` |
| `engram_head_dim` | 32 | 256 |
| `n_mtp_layers` and `vision_n_layers` | 0 and 0 | 3 and 32 |
| **Parameters** | **775,426,464** | **763,205,315,794** |
| **Cache bytes per token** | **712** | **890** |

*The smaller version is this book's design, not a release, and its counts are calculated. Its other settings are the release's, among them `vocab_size`, `head_dim`, `hc_mult` and the indexer's. The release's values are in the code, in `inference/config.json`. In both, the rows of Engram's tables follow from `engram_vocab_size` by the rule in the model code.*

### Order of steps

1. **Pin the release.** Fetch 1214's files at a fixed commit, and run the encoder's test program.
2. **Build the data pipeline** in the prompt format, and set held-out text aside before anything is trained.
3. **Write the model and count it.** Match the parameters, the bytes and the cache, then one layer against the released code.
4. **Try each open choice on the smaller version,** one at a time, and drop what hurts.
5. **Fix the formats and the split.** Compare two layouts with the same weights, and measure the memory and the time of a step.
6. **Run short stretches at full size, then the long run,** with tests at fixed points and regular checkpoints.
7. **Train the drafter, then post-train,** with the same tests before and after each stage.
8. **Serve and measure** the cache, the drafter and the replay against exact runs.

### Formulas

```text
P              = 763,205,315,794                           parameters of the release
P, smaller     = 775,426,464                               parameters of the smaller version
cache          = 3 × 356 ÷ 2 + 356 = 890                   bytes per token, release
cache, smaller = 2 × 356 ÷ 2 + 356 = 712                   bytes per token, smaller version
at 1M tokens   = 890 × 1,048,576 = 933,232,640             bytes, plus 2,703,360 for the windows
state          = 10 × 748,494,684,784 = 7.48 TB            at 10 bytes per trained parameter
C              = 6 × 16 × 10⁹ × 45 × 10¹² = 4.32 × 10²⁴    operations in the run
GPU hours      = 45 × 10¹² ÷ 8,098 ÷ 3,600 ≈ 1.5 × 10⁶     at the speed of NVIDIA's benchmark
days           = GPU hours ÷ (24 × N)                      on N GPUs, if the speed holds
```

## The reader's check

You need:

- **The smaller version's experts:** 16 layers, each with 64 routed experts and 1 shared, every expert three matrices of 512 × 256.
- **Its embedding and head,** each 129,280 × 512, kept apart.
- **Engram's rows,** 3,076,150 and 3,082,124, each of 32 numbers.
- **Everything else,** 37,034,336 parameters, given here: attention, the compressors and indexers, the gates, mHC, the norms and Engram's projections.
- **The stores:** layers 2 and 5 merge pairs of tokens, layer 8 keeps every token, and an entry takes 356 bytes ([chapter 10](10-fewer-layers-that-store.md#what-sharing-saves-in-the-cache)).

How many parameters does the smaller version have, and what share of the release is that? How many cache bytes does it keep per token?

Try it before reading on.

| Part | Working | Parameters |
|---|---|---|
| Routed experts | 16 × 64 × 3 × 512 × 256 | 402,653,184 |
| Shared experts | 16 × 3 × 512 × 256 | 6,291,456 |
| Embedding and head | 2 × 129,280 × 512 | 132,382,720 |
| Engram's tables | (3,076,150 + 3,082,124) × 32 | 197,064,768 |
| Everything else | Given | 37,034,336 |
| **In all** | | **775,426,464** |

The release's 763,205,315,794 parameters are 984 times as many, so the smaller version has about a thousandth of the size. Its cache keeps 178 + 178 + 356 = 712 bytes per token, 80% of the release's 890. At a million tokens, that's 746,586,112 bytes against 933,232,640. The parameters shrink about a thousandfold and the cache only by a fifth, because an entry keeps its full size.

**A second check.** At NVIDIA's 10 bytes for each trained parameter, how many GPUs of 80 GB does the training state of each size fill? Leave the activations out.

NVIDIA's recipe trains 748,494,684,784 of the release's parameters, all but the drafter and the vision encoder. Their state takes 7.48 TB and fills 93.6 GPUs, so at least 94 are needed ([chapter 20](20-splitting-the-model-across-gpus.md#the-readers-check)). The smaller version trains all 775,426,464 of its parameters. Their state takes 7,754,264,640 bytes, about 7.8 GB, under a tenth of one GPU. So the smaller version's trials run on a single GPU, while the release's training state alone needs nearly a hundred.

## What isn't public

- **How 1214 was trained.** The weights show that December's training went on from October's version ([chapter 30](30-what-changed-in-1214.md#how-far-the-weights-moved)). The method, the data and the length of that training are missing.
- **The data before it became tokens.** Apart from the mix of 7 to 1 and Common Crawl, the sources, shares, filters and number of passes are missing ([chapter 17](17-data.md)).
- **The machines, the split and the time.** DeepSeek names the kinds of GPU it used, but not how many, how the model was split across them, how long the run took or what it cost ([chapter 21](21-the-pre-training-run.md#what-it-cost)).
- **The post-training data and tasks.** The examples, the tasks, the teachers and the settings of each stage are missing ([chapter 24](24-post-training-v41.md), [chapter 25](25-training-agents-at-scale.md)). Neither the V4.1 report nor the V4 report describes tests for harmful requests.
- **Why the shapes are what they are.** The report names a ladder of sizes, but gives neither its steps nor its results ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)).

## Next

This is the last chapter. The appendices gather what a builder looks up most: every setting in [Appendix A](../appendices/A-config-field-guide.md), the worked numbers in [Appendix B](../appendices/B-worked-numbers.md) and the number formats in [Appendix C](../appendices/C-number-formats.md). [Appendix D](../appendices/D-symbols-glossary.md) explains the symbols, [Appendix E](../appendices/E-what-is-not-public.md) puts every gap in one list, and [Appendix F](../appendices/F-outside-evaluations.md) gathers outside tests. A build starts at H1, with the released files pinned and their tests passing.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.4.3, §4.1, §4.2.2, §5.1 | The scaling ladder, the data's rules, the run's size and stability, the drafter's training and the post-training stages | `deepseek2026v41` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The settings, the inference code, and the model code's own small model | `deepseek2026v41flash1214` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | The port's scope, its smoke test, its integration test and the limits of its checks | `megatron2026v41` |
| [The Smol Training Playbook: The Secrets to Building World-Class LLMs](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Rules for trials, what small trials can rule out, and what trials cost | `benallal2025smol` |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book) | When adding GPUs stops speeding training up | `austin2025scaling` |
