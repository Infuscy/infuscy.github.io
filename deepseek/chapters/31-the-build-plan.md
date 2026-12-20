# 31. The build plan

*Part VII, The 1214 release. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

The first thirty chapters took DeepSeek-V4.1-Flash-1214 apart: its 763,205,315,794 parameters, its 890-byte cache, the 45 trillion pre-training tokens and the stages that turned a base model into an assistant. This chapter puts the parts back into an order of work: what a builder settles first, which decisions wait on which, which numbers are reported and which come only from an open stand-in, and what a short run can show or cost. It ends with a smaller testbed, counted from its shapes, to show what a thousandth of the size can and cannot teach. None of this is a verified reproduction of DeepSeek's run.

**New to this?** Read from the top. The chapter uses the model's counts from [chapter 16](16-the-whole-model.md), the pre-training schedule from [chapter 21](21-the-pre-training-run.md), the post-training order from [chapter 24](24-post-training-v41.md) and the serving design from [chapter 26](26-running-the-model.md), and recalls each term where it's first needed.

**Already know how large models are built?** Start at [the build in dependency order](#the-build-in-dependency-order), or at [the blueprint page](#the-blueprint-page). The first shows what waits for what; the second gathers the decisions, gates and counts in one place.

## The problem

A team with a cluster, a budget and the released files can read every shape of DeepSeek-V4.1-Flash-1214. What it cannot read is a recipe. `config.json` says how wide each layer is, not why 384 experts and not 256. The report gives a pre-training schedule, not the data pipeline that fed it. The repository gives an encoder, not the tasks post-training used. Copying the final numbers alone mistakes the model's description for its construction.

A smaller builder faces the same problem. A group with sixteen GPUs cannot train a 763-billion-parameter model, but it can test a component, a data contract or an evaluation method. Some mechanisms are fixed by arithmetic and survive any size; others depend on data, hardware or a fleet.

Three things make the order of work non-obvious:

- **The public parts are the cheap parts.** Shapes, inference code and the cache layout are public in detail; data preparation, training code, the cluster layout and the post-training data are not. Copying what is public leaves the longest-lead decisions untouched.
- **The choices are coupled.** Entry width sets the cache per token, the layer map the number of entries, the expert count memory and arithmetic, the optimiser state the memory a shard needs. A dimension that leaves the cache alone can double the experts.
- **Evidence has grades.** A number in the report, in a released tensor, derived from the two and taken from an outside recipe are not interchangeable. A plan without each grade cannot tell what is fixed from what needs a test.

## How it works

### The build in dependency order

Figure 31.1 shows the plan as a dependency chart: six stages on a spine, a gate after each, and five lanes that can run alongside. A stage is finished when its gate passes; the six gates and their cheapest tests are in [the blueprint page](#gates-and-parallel-work).

![Figure 31.1. A dependency chart: six numbered stages on a central spine, each followed by a gate diamond, and five orange dashed lanes of parallel work on the left. Stage 1, Interface and data contract, has tokeniser, prompt encoder, corpus and packing; gate G0: fixtures pass, batch counts close. Stage 2, Architecture and a one-GPU step: shapes and counts, one-GPU reference step, optimiser; G1: one step matches the reference. Stage 3, Split, kernels and proxy runs: parity, memory, throughput, short runs; G2: same weights and loss across layouts. Stage 4, Full pre-training: 45T tokens, fixed 100.6M batch, 64K then 1M from 34T; G3: base checks pass, resume rehearsed. Stage 5, Drafter and post-training: DSpark, SFT → RL → OPD; G4: task, effort and safety checks pass. Stage 6, Serve and measure: 890 bytes per token, bounded replay, draft verification; G5: cache and replay tests pass. The dashed lanes are Evaluation harness, Corpus pipeline, Kernel and hardware tests, Task synthesis and environments, and Serving prototype. Solid arrows are required steps, dashed boxes parallel lanes, and diamonds gates; the gates are this chapter's proposal, not DeepSeek's.](figures/31-1-build-dependencies.svg)

*Figure 31.1. The build in dependency order, with its gates and the work that can run alongside.*

The spine follows the cost of being wrong. The interface comes first because a late change invalidates every token and every training example. The data contract comes next because it takes longest and fixes every later score; architecture starts once the interface is known and runs beside the corpus work. A one-GPU reference step must exist before a sharded step can be checked, and the optimiser and memory budget are settled with it. Only then can a short run measure anything, and only a stable one earns the long run. Post-training data work starts before training; serving can be prototyped from shapes alone.

The dashed lanes start when their input is frozen: evaluation harness and corpus pipeline with the interface, kernel qualification with the shapes, task synthesis with the prompt format, serving prototype with the cache arithmetic. They shorten waits, not dependencies. Real projects loop; the chart shows which loop is cheap.

### What the public record settles

The evidence is strongest at the two ends. At the model end, 1214's `config.json`, inference code, tokeniser and shard headers fix the shapes, formats and parameter count; the totals are [763,205,315,794 parameters](16-the-whole-model.md) (calculated there). At the reporting end, the V4.1 report gives a detailed schedule: 45 trillion tokens, 100.6 million a batch, a 2,000-step warm-up, a cosine decay and a switch to million-token sequences at 34 trillion ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). The report describes September; December gets a repository and a card, not a report ([chapter 30](30-what-changed-in-1214.md)).

The nearest open training code is NVIDIA's Megatron-LM port, [pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224): a tracking branch that "will not be merged", covering the text backbone with Engram and excluding vision, DSpark and FP4 quantisation-aware training ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md#L1-L8); [pull-request body](https://github.com/NVIDIA/Megatron-LM/pull/7224)). Its integration note calls it "not a new pull request or a released-model convergence claim"; validation is on 16-GPU proxies, and 128-shard training and end-to-end performance "still need qualification" ([integration note](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/DSV41_INTEGRATION.md#L26-L31); [README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md#L366)). It is a valuable test bed, not DeepSeek's run.

| Rank | What the evidence is | Example | What it can settle |
|---|---|---|---|
| 1 | Reported, and in the code | 40 layers of width 5,120; 890 bytes a token | The target shapes and capacity |
| 2 | Reported for September | 45 trillion tokens; 100.6 million a batch; 7 tokens of text to 1 of mixed data | A starting schedule, not the 1214 recipe |
| 3 | In the code only | The layer map; the number formats; the prompt encoder's treatment of literal text | Mechanisms and interface tests |
| 4 | Calculated from the releases | 763,205,315,794 parameters; 510,286,023,000 bytes; 4.32 × 10²⁴ training FLOPs | Budgets and arithmetic gates |
| 5 | Comparable, outside DeepSeek | NVIDIA's 128-GPU recipe; Epoch AI's estimate; this book's proxies | Starting points to test, never DeepSeek's choices |
| 6 | Not public | The data pipeline; the training framework and split; the post-training data; the 1214 recipe | Only a test can decide, and some cannot be recovered |

*Ranks are this chapter's ordering: 5 is a stand-in, 6 an absence.*

### Fix the interface and the data contract first

`tokenizer.json` has 129,280 entries, the same in V4-Flash, the September release and 1214: 128,000 base entries and 1,280 added, of which 59 are named and 1,221 placeholders ([chapter 17](17-data.md)). The V4.1 encoder decides which occurrences of a control spelling become token IDs: in 1214, only spans tagged by the template, a genuine image placeholder or an assistant marker become controls; the same characters typed by a user stay text ([chapter 22](22-what-the-model-reads-and-writes.md); [`encode_messages`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L946-L980)). The 1214 release changed the encoder, template and callers while leaving the model and kernel code files byte-identical: the interface moves independently of the architecture ([chapter 30](30-what-changed-in-1214.md)). The numeric effort line, `Reasoning Effort: b (range 1-100, ...)`, is part of it; low, high and max map to 50, 75 and 100 ([chapter 22](22-what-the-model-reads-and-writes.md); [V4.1 report, §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)).

The data contract has four parts: collection and filtering, mixture, packing and the split between training and evaluation. The report gives ratios and rules: 45 trillion tokens; 7 tokens of text to 1 of mixed data; a fixed batch of 100.6 million; at most one padding position in 10,000; attention masked between documents; long documents split before mixing ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [chapter 17](17-data.md)). At 7 to 1 that is 39.375 trillion text and 5.625 trillion mixed tokens, or 88.0 million and 12.6 million a batch (calculated). Source shares, filters, thresholds, epoch counts, unique-token totals and sample order are not given; Common Crawl is the only named source.

A builder must choose a data recipe, not copy one: start from open corpora, mark the pipeline **comparable**, and test it against a held-out set covering the target capabilities. The 7:1 ratio is an anchor, not a law; it counts tokens, so says nothing about documents or images.

The long-context schedule is part of the contract: 65,536-token (64K) sequences from the start, then one million tokens (1M) at 34 trillion, with the batch fixed at 100.6 million; that cuts sequences a step from 1,535 to 96 (calculated; [chapter 21](21-the-pre-training-run.md)). The architecture must admit the range at step 1: RoPE is stretched by YaRN with factor 16 from a 65,536-token base, and sparse attention is used from the first step with no dense warm-up ([chapter 8](08-fewer-entries.md); [V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

### Fix the architecture before buying the cluster

The settings are not independent knobs. Three numbers decide most of the budget: width 5,120, 40 layers, and 384 experts of width 2,304 with six chosen. Around them: 64 query heads of 512 with a 1,280-number query middle and an eight-group output of 1,024; four residual copies; four long-range stores costing 178, 178, 178 and 356 bytes per token plus a 128-entry window per layer; and two Engram tables at layers 1 and 14, holding 196.6 billion parameters ([chapters 7](07-smaller-entries.md), [10](10-fewer-layers-that-store.md), [12](12-experts.md), [13](13-the-residual-stream.md), [14](14-engram.md) and [16](16-the-whole-model.md)).

Two facts show the coupling. Routed experts and Engram's tables hold 543,581,798,400 and 196,613,849,600 parameters, 97.0% of the total (calculated; [chapter 16](16-the-whole-model.md)). Yet the cache is neither: 3 × 178 + 356 = 890 bytes per token, set by the 512-number entry and the layer map of [chapter 10](10-fewer-layers-that-store.md). Change the map and the cache changes while parameters barely move; change the expert width and parameters jump while the cache stays.

For reproduction, start with the public config: every dimension is reported or in the code, and the whole is counted to the tensor. For a different model, [the Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) prescribes changing one thing at a time against a baseline, keeping changes that help the target workload. Its warning cuts both ways: harm at small scale can be ruled out with some confidence; a gain needs a long enough run and a close enough proxy to be believed. The report gives no account of how these shapes were chosen; it names a "scaling ladder over model parameters and training data" without sizes, token budgets or results ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1); [chapter 21](21-the-pre-training-run.md)).

Gates: close the parameter and cache totals before booking a GPU; match one layer's forward against the released reference on dummy weights; reproduce a hand-checkable gradient. The vision path (485,268,480 parameters) and drafter (14,225,362,530) are separate add-ons: the first is trained in two stages and unfrozen at 28 trillion tokens, the second after pre-training ([chapter 15](15-images.md), [chapter 21](21-the-pre-training-run.md)).

### Schedule the run from the public numbers

The schedule is the most complete part of the recipe. For September the report gives 45 trillion tokens at a fixed batch of 100.6 million, or 447,316 steps; a 2,000-step linear warm-up to 2.6 × 10⁻⁴; that rate held to 28 trillion tokens, a cosine fall to 2.6 × 10⁻⁵ by 40 trillion, then held to 45 trillion; 64K sequences from step 1 and 1M from 34 trillion; sparse attention from the first step; the vision encoder frozen to 28 trillion and unfrozen at a smaller rate ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [chapter 21](21-the-pre-training-run.md)). These are September values: nothing in the December files gives a schedule for 1214 ([chapter 30](30-what-changed-in-1214.md)). No ablations are reported. Fix the schedule in advance, run it on the largest affordable proxy, and change only what the proxy rejects.

V4's record warns of instability. V4 raised its batch, switched from dense to sparse attention partway, and describes loss spikes with Anticipatory Routing and SwiGLU clamping as remedies ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2), [§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3); [chapter 21](21-the-pre-training-run.md)). V4.1 reports "no instability" over 45 trillion tokens, uses a SwiGLU clamp of 10 and does not mention Anticipatory Routing ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [chapter 21](21-the-pre-training-run.md)). That is one report's statement, not a guarantee for new data or hardware. Plan loss, gradient-norm and update-size monitors, checkpoints and a rehearsed rollback; whether they will be needed is what a short proxy cannot tell.

The compute estimate is 6 × 16 billion × 45 trillion = 4.32 × 10²⁴ FLOPs, or 4.36 × 10²⁴ with the exact 16,130,590,832 active parameters (calculated; [chapter 16](16-the-whole-model.md), [chapter 21](21-the-pre-training-run.md)). Epoch AI records 4.3 × 10²⁴ FLOP, the same rule rounded, and lists hardware and time as unknown ([Epoch AI](https://epoch.ai/models/deepseek-v4-1-flash)). It omits attention, the indexers, communication and reruns. The rule is the 6*ND* approximation of [Chinchilla, §3.3](https://arxiv.org/html/2203.15556v1#S3.SS3).

A cost plan must carry its assumptions: the time is 4.32 × 10²⁴ ÷ (*N* × *F* × *u*) for *N* GPUs, delivered compute *F* per GPU and fraction *u* of peak. The changelog names "NVIDIA and Ascend 950DT GPUs" without a count, split, model or location, and the report gives no days, throughput, efficiency or price ([Change Log](https://api-docs.deepseek.com/updates/); [chapter 21](21-the-pre-training-run.md)). The last published bill was V3's: 2.788 million H800 GPU-hours in all, for a model trained on 14.8 trillion tokens, and $5.576 million at an assumed $2 an hour ([V3 report, §1, Table 1](https://arxiv.org/html/2412.19437v2#S1.T1); [chapter 21](21-the-pre-training-run.md)). It is history, not a V4.1 cost.

### Fit the optimiser and the split to one memory budget

The optimiser belongs to the memory budget. V4.1 trains 550,629,801,984 parameters with Muon, 197,937,676,800 with Sinkhorn balancing (the embedding, the head and Engram's two tables) and 602,224 with AdamW, with head-wise Muon for the query weights and a five-fold Engram rate ([chapter 18](18-optimisers.md); [V4.1 report, §2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). With one state per Muon or Sinkhorn weight and two per AdamW weight, the optimiser state is 748,568,683,232 numbers; Adam on the tables, embedding and head would need 946,506,360,032 (calculated; [chapter 18](18-optimisers.md)). That is about 1.5 TB in BF16 or 3.0 TB in FP32 before gradients and activations; the formats are not public. NVIDIA's fine-tuning recipe budgets ten bytes a trainable parameter, about 117 GB a GPU over 64 GB200s, for BF16 weights, gradients, two moments and a 16-bit remainder ([NeMo AutoModel](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash); [chapter 20](20-splitting-the-model-across-gpus.md)). That is one worked choice, not DeepSeek's.

Optimiser and cluster are linked: Muon updates whole matrices and each head's block of the query weights; Sinkhorn needs the rows and columns of a table, tying Engram's 196.6 billion parameters to their row shards.

The open recipe is NVIDIA's. Its 128-GPU GB300 run has no pipeline: eight replicas of 16 GPUs, context parallel 16, experts parallel 64, Engram rows split 128 ways, tensor parallel 1, micro-batch 1 and global batch 256 sequences of 65,536 tokens, 16.8 million tokens a step. It reports 871.3 TFLOP/s per GPU and 16.186 seconds a step on mock data with experts forced into balance; 40 of 50 iterations completed, with a transient cross-rack NCCL timeout at iteration 41 ([recipe](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/mxfp8_THD64K_128GPU_TP1PP1EP64CP16.yaml#L9-L24); [chapter 20](20-splitting-the-model-across-gpus.md)). A 16-GPU 64K proxy with 48 experts and Engram took 18.02 seconds a step with its optimisations against 24.36 without; the 16K proxy omits Engram and CUDA graphs and does not measure the full 64K pruning ratio ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md#L601-L618)). DeepSeek's layout is not public; V3 used 2,048 H800s with 16 pipeline stages and no tensor parallelism ([V3 report, §3.1](https://arxiv.org/html/2412.19437v2#S3.SS1), [§3.2](https://arxiv.org/html/2412.19437v2#S3.SS2); [chapter 20](20-splitting-the-model-across-gpus.md)).

Memory and split are one decision, made once shapes and optimiser state are known. [How to Scale Your Model](https://jax-ml.github.io/scaling-book) puts the reason plainly: adding chips shortens computation until communication or bandwidth becomes the limit. Test correctness before speed: the same weights and batch must give the same loss and gradient norm under two layouts. The port separates that test from its smoke runs: "full cross-branch, same-weight gradient parity and released-model convergence are separate" ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md#L455-L468)).

### Treat post-training and serving as part of the build

Post-training changes behaviour more than any single architectural choice. V4.1 says the recipe adds no new algorithm: SFT, then RL, then on-policy distillation ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1), [§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4); [chapter 24](24-post-training-v41.md)). The change is in data and environments: synthesized tasks of problem, environment and verifier; difficulty calibration and re-audit; asynchronous rollout; an effort-conditioned length penalty; group-relative advantages; and final distillation from more than 40 teachers on student trajectories ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1), [§5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4); [chapter 25](25-training-agents-at-scale.md)). One set of weights carries a dial: effort 1 to 100, with API tiers 50, 75 and 100 ([V4.1 report, §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4), [Table 2](https://arxiv.org/html/2609.19969v1#S5.T2); [chapter 24](24-post-training-v41.md)).

The objectives, order and length-penalty equation are public; the SFT data, task counts, RL hyperparameters, reward constants, rollout settings, teacher identities and mixture are not ([chapter 24](24-post-training-v41.md), [chapter 25](25-training-agents-at-scale.md)). A builder can implement the objective, not inherit the behaviour. The verifier is the builder's code, so the evaluation harness is a gate in a stronger sense than in pre-training.

Cache is a design output: 890 bytes per token at 1,048,576 tokens is 933,232,640 bytes, plus 2,703,360 bytes for the 40 active windows; bounded replay runs the last 128 tokens through the relevant layers on a window miss ([chapter 26](26-running-the-model.md), [chapter 27](27-keeping-the-cache-for-days.md); [V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1)). The approximations are not free: the report says post-training simulates the replay, [chapter 27](27-keeping-the-cache-for-days.md) records the outside tests and their limits, and no numeric error is published. A serving prototype can check cache arithmetic, replay bounds and kernel interfaces during training; final quality needs an exact comparison on the builder's prompts. [Chapter 28](28-dspark-drafting-ahead.md) adds a drafter trained after pre-training, with its own gate.

### Decisions the record cannot settle

Where a choice is not public, a plan says so and proposes a test. Figure 31.2 and the table below cover seven ranked choices and the 1214 recipe. Options are ordered by the evidence behind them, strongest first; they are a builder's menu, not a claim about what DeepSeek tried.

![Figure 31.2. An eight-row decision matrix for choices DeepSeek has not disclosed, rows alternating white and pale blue. Columns: choice and evidence grade, options ranked by evidence, the public record, and the cheapest test. Its rows cover data mixes, width and depth, optimiser state format, parallel layout, stabilisers, FP4 training, post-training data and the undisclosed 1214 recipe. Each row ranks the candidate options, records what the public evidence establishes, and proposes a discriminating test. A footer says the ranking and tests are the chapter's.](figures/31-2-decision-matrix.svg)

*Figure 31.2. Choices the record cannot settle, with the evidence for each and the cheapest test that would separate the options.*

| Choice | Options, strongest evidence first | What the record gives | Cheapest discriminating test |
|---|---|---|---|
| Data shares and filters | 7:1 anchor with open corpora; an ablated mix; an unmeasured web mix | Ratio only; no shares or epochs ([chapter 17](17-data.md)) | Held-out bits per byte by domain |
| Width and depth | Copy 40 layers of 5,120; fit a scaling law; shrink by guess | Final shapes; ladder named, results absent ([chapter 21](21-the-pre-training-run.md)) | Three sizes on a token grid |
| Optimiser state and clipping | BF16 states, FP32 masters, clip 1.0; all FP32; no clipping | Rates known; formats absent; NeMo's 10 bytes comparable ([chapter 18](18-optimisers.md)) | Bytes per rank, then short-run stability |
| Parallel layout | NVIDIA EP64/CP16/Engram128; DualPipe stages; one node | NVIDIA's recipe only; DeepSeek's split not public ([chapter 20](20-splitting-the-model-across-gpus.md)) | Same-weight gradients, then step time and memory |
| Stabilisers | Clamp 10 and monitor; add Anticipatory Routing; rollback plan | Clamp 10 known; V4's routing and rollback; V4.1 silent on routing ([chapter 21](21-the-pre-training-run.md)) | Longest affordable monitored run |
| FP4 training | QAT as V4 plus stored entries; FP8 then quantise; BF16 | FP4 weights; QAT scope reported; outside the open port ([chapter 11](11-fewer-bits.md), [chapter 20](20-splitting-the-model-across-gpus.md)) | Post-quantisation loss and evaluation against BF16 |
| Post-training data and teachers | Reported SFT → RL → OPD; V4 specialist route; off-the-shelf RL | Objectives and 40+ teachers; data and settings absent ([chapter 24](24-post-training-v41.md)) | Held-out agent tasks and effort curve |
| The 1214 recipe | Retrain the September blueprint; wait for a report | Weight hashes and encoder change only ([chapter 30](30-what-changed-in-1214.md)) | None: not in the artefact |

*Options are this chapter's ranking from the public evidence, not DeepSeek's list of alternatives; tests are proposed here.*

The first three rows matter most with limited compute: harm at small scale can rule an option out, but a win needs a long run.

### What a thousandth of the size still teaches

Figure 31.3 maps a smoke test of a few million parameters, the 16-layer testbed at 623,335,264, and the release at 763,205,315,794. The testbed is this book's design, not a release; its shapes are on [the blueprint page](#the-smaller-testbed) and its count in [the reader's check](#the-readers-check).

![Figure 31.3. A scaling map. Two stacked bars drawn to scale show where parameters sit. In the 763,205,315,794-parameter release: routed experts 71.2%, Engram tables 25.8%, all other parts 3.0%. In the illustrative 623,335,264-parameter testbed: routed experts 32.3%, Engram tables 41.1%, all other 26.6%, of which the 129,280-entry embedding and untied head alone are 21.2%. Below, an eight-row matrix compares a smoke test of a few million parameters, the testbed and the release. Tokeniser and prompt format: round-trip, round-trip, released and fixed. Layer map and cache: indices only, 712 bytes/token, 890 bytes/token. mHC, routing and Engram: unit tests, testable, used with recipe missing. Muon, Sinkhorn and AdamW: one step, testable, reported with formats unknown. Long-context sparse quality: no, limited, reported only. FP4 QAT and production kernels: no, matching GPU only, not public. Agent-scale RL: no, no, reported only. The 1214 recipe: no, no, not public. Pale blue cells: usable evidence; pale orange: partial; grey: none. A footer says 712 bytes per token is 80% of 890 despite 1,224 times fewer parameters, because cache size depends on entry width and store count.](figures/31-3-testbed-map.svg)

*Figure 31.3. What a thousandth of the size still tests, and where the parameter shares move.*

At testbed scale the mechanisms survive: the layer map still charges 178, 178 and 356 bytes a token; mHC keeps four copies and 20-round Sinkhorn mixing; the router still learns bias-adjusted top-k choices; Engram still hashes n-grams and gates its lookup; Muon, Sinkhorn and AdamW run as written. Most code and arithmetic can be exercised on a few GPUs.

The cache is the exception to "smaller means less": the testbed has 1,224 times fewer parameters but still costs 712 bytes per token, 80% of 890, because an entry is 356 bytes and three layers still store. Cache size comes from entry width and store count, not parameter count; that is how the release cut its cache from 3,514 to 890 bytes while adding Engram and a drafter. Fewer storing layers, narrower entries or a coarser format would cut it; a smaller embedding table would not.

What does not survive matters as much. Long-context sparse quality is a property of training at long sequences with many candidates; a 16-layer, 512-wide model can run the code, but its held-out loss at 1M tokens cannot say how the release behaves. Three small runs can price a curve, not recover DeepSeek's ladder. FP4 training and kernels need matching hardware; MXFP8 index selection in the port already requires SM100 or later and cuDNN ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md#L5-L8)). The 1214 recipe is not in the artefact.

The smoke test does less: NVIDIA's README gives a single-GPU command with six V/E layers (three logical blocks), width 256, eight experts, a 1,024-token sequence and ten mock-data iterations; it exercises shapes, the packed path and forward and backward, and proves nothing about learning ([README](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/deepseek_v41/README.md#L13-L34)).

## The blueprint page

This page covers the build as decisions, gates and counts: the settings a close build inherits, the dependency-ordered sheet, the tests that let one stage start, the order of steps, the illustrative smaller testbed of [the reader's check](#the-readers-check) and what changed since V4-Flash. It is not a recipe DeepSeek has published; it gathers the blueprint pages of chapters 7 to 22 and 24 to 30.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings that a close build inherits

| Setting | Value | What it fixes | Status |
|---|---|---|---|
| Layers and width | 40; 5,120 | Depth and dense-matrix scale | Reported, and in the code |
| Attention and copies | 64 query heads of 512; query middle 1,280; output 8 × 1,024; 4 copies | Query, entry, output and mHC widths | Reported, and in the code |
| Indexer and window | Window 128; 32 index heads of 128; top-k 512; 2,048 blocks of 8 | Entries a query reads | Reported, and in the code |
| Layer map | 2 window-only; 4 Full stores at 2, 8, 14, 20; 8 indexers; 30 Reuse | Store count and cache per token | In the code |
| Experts | 384 routed, 6 chosen, width 2,304; 1 shared | 543.6 billion routed parameters | Reported, and in the code |
| Engram | Layers 1 and 14; 384,006,168 and 384,016,682 rows of 256 | 196.6 billion parameters | Reported, and in the code |
| Interface and context | 129,280 vocabulary, untied; 1,048,576 positions; 64K then 1M from 34 trillion | Embedding, head and positions | Reported, and in the code |
| Totals | 763,205,315,794 parameters; 510,286,023,000 bytes; 890 bytes a token | The target counts | Reported, and in the code |

*In the code, from [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) and `inference/model.py`, with reported values from [V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1) or chapter 16; schedule and optimiser settings are in chapters 21 and 18. Totals are calculated from the shard headers; 890 bytes is reported in [V4.1 report, §1](https://arxiv.org/html/2609.19969v1#S1) and [Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1).*

### The build sheet

The sheet is in dependency order. "Strongest evidence" names the best public support for the row; the row is not settled for the 1214 weights. Gates are defined below.

| Order | Stage | Strongest evidence | Gate |
|---|---|---|---|
| 1 | Fix the interface | Reported, and in the code | G0 |
| 2 | Write the data contract | Ratios reported; pipeline comparable | G0 |
| 3 | Freeze the shapes and count | Reported, and in the code; totals calculated | G1 |
| 4 | Choose the optimiser and memory budget | Reported; formats not public | G1 |
| 5 | Split and qualify | Comparable: NVIDIA's recipe and proxies | G2 |
| 6 | Run proxies, then the long run | Reported schedule; run recipe not public | G2, G3 |
| 7 | Train the drafter and post-train | Reported in part; data and settings not public | G4 |
| 8 | Serve and measure | Reported, and in the code; production stack not public | G5 |

*This order is this chapter's synthesis; the evidence ladder is above and the gates below.*

### Gates and parallel work

Each gate needs a pass condition and a test far cheaper than the stage it protects. The tests are proposed here; DeepSeek has published none.

| Gate | Pass condition | Cheapest test |
|---|---|---|
| G0 | Fixtures reproduce; literal text stays literal; one packed batch matches the contract | Run released fixtures; check a 64K batch's tokens, masks and padding |
| G1 | Shape totals close; one step's loss and gradients match a reference on one GPU | The count table plus a backward check on fixed random data |
| G2 | Same weights under two layouts give the same loss and gradient norm; proxy bits per byte fall; throughput stable | A 16-GPU smoke job against a one-GPU reference; a short proxy, one change at a time |
| G3 | Base held-out bits per byte and task scores accepted; resume works | The evaluation harness on the base |
| G4 | Post-trained task scores, effort response and safety checks pass | The same harness before and after each stage |
| G5 | Cache arithmetic closes; exact and bounded replay agree to a stated tolerance | A small-model exact-against-replay comparison; the 1M count by hand |

*Proposed here; none is a reported DeepSeek procedure. The 64K and 1M forms follow the schedule in V4.1 §4.2.2.*

Five lanes run beside the spine: an evaluation harness, a corpus pipeline, kernel and hardware qualification, task synthesis and environments, and a serving prototype. Each starts when its input is frozen; the lanes shorten a gate's wait but do not let a later stage start before the gate holds.

### Order of steps

Status: this chapter's ordering, built from the reported schedule, the released settings and the open recipes in [chapter 20](20-splitting-the-model-across-gpus.md) and the sources below. The order is the book's, not a sequence DeepSeek has published.

1. **Fix the interface.** Freeze the 129,280-token vocabulary, the prompt encoder and the literal-text rules; run the released fixtures; keep typed control spellings literal and the effort line at 1 to 100.
2. **Write the data contract.** Choose sources, filters, mixture, packing, document masks and the held-out set. Treat 7:1 as a hypothesis: 39.375 trillion text and 5.625 trillion mixed tokens.
3. **Freeze the shapes and counts.** Copy the released settings or change one at a time; close the parameter, byte and cache totals; check one layer against the released code.
4. **Choose the optimiser and its state.** Fix Muon's blocks, the Sinkhorn tables, the AdamW scalars and the formats of weights, gradients and state; compute memory per rank.
5. **Split, qualify and time it.** Choose a layout for experts, context, pipeline and Engram rows; test same-weight parity; measure step time and peak memory on the target.
6. **Run proxies, then pre-train.** Use short proxies to reject changes, one at a time; pre-register the base evaluation; run 45 trillion tokens with monitors, checkpoints and a rollback plan.
7. **Train the drafter and post-train.** Train DSpark; run SFT, RL and OPD with the effort-conditioned objective; build tasks and verifiers from the frozen prompt format.
8. **Serve and measure.** Check the cache arithmetic, bounded replay, the drafter and latency against exact answers; do not promise what the production stack does.

The same counts as formulas, where *P* is a parameter count, *B* is bytes, *N* is the number of GPUs, *F* the delivered FLOP/s per GPU and *u* the fraction of peak it sustains. The cost lines are illustrative, not a report of DeepSeek's run.

```text
full model:  P = 763,205,315,794 parameters       B = 510,286,023,000 bytes

cache:       per token = 3 × 178 + 356 = 890 bytes
             at 1M = 890 × 1,048,576 = 933,232,640 bytes
             all windows = 40 × 128 × 528 = 2,703,360 bytes per session

compute:     6 × 16B × 45T = 4.32 × 10²⁴ FLOPs       steps = 45T ÷ 100.6M = 447,316

cost:        time = FLOPs ÷ (N × F × u)       GPU-hours = N × time ÷ 3,600
             cost = GPU-hours × price an hour

testbed:     P = 623,335,264 parameters           1/1,224 of the release
             cache = 2 × 178 + 356 = 712 bytes/token     80% of 890
             at 1M = 712 × 1,048,576 = 746,586,112 bytes
```

The compute line uses the 6ND rule and omits attention, the indexers, communication and reruns; the testbed lines omit vision, the drafter and the fixed windows. Full-model P and B include everything counted in chapter 16. The cost formulas take assumed inputs; [the reader's check](#the-readers-check) prices one example.

### The smaller testbed

The reader's check uses a smaller V4.1-shaped design, labelled so its totals are never mistaken for a release. It keeps the block types, entry format and layer-map logic; dimensions, counts and two omissions change. These choices are this book's; none is from a DeepSeek file.

| Setting | Testbed | Full release |
|---|---|---|
| Layers and width | 16; 512 | 40; 5,120 |
| Attention and copies | 8 heads of 512; q-lora 128; output 4 × 32; 4 copies | 64 heads of 512; q-lora 1,280; output 8 × 1,024; 4 copies |
| Store map | Full at 2, 6 (m = 2), 8 (m = 1 with pool); Reindex 10, 12, 14; window-only 0, 1 | Full at 2, 8, 14, 20; Reindex 24, 28, 32, 36; window-only 0, 1 |
| Indexer and selection | 32 heads of 128; top-k 512; 2,048 candidate blocks of 8; remaining layers 3, 4, 5, 7, 9, 11, 13, 15 are Reuse | 32 heads of 128; top-k 512; 2,048 candidate blocks of 8; layers 3 to 7, 9 to 13, 15 to 19, 21 to 23, 25 to 27, 29 to 31, 33 to 35, 37 to 39 are Reuse |
| Experts | 32 routed, top-4, width 256, 1 shared | 384 routed, top-6, width 2,304, 1 shared |
| Engram | Layers 1, 12; 4,000,000 rows of 32; 8 heads; projection 2,560 × 768 | Layers 1, 14; 384,006,168 and 384,016,682 rows of 256; projection 25,600 × 6,144 |
| Vocabulary and omissions | 129,280 untied; no vision or drafter | 129,280 untied; 485,268,480 vision; 14,225,362,530 drafter |

*This table is this chapter's design, not a release. Parameters count one per number, whatever format training or serving would use.*

The totals are 623,335,264 parameters and 712 bytes per token for the three long-range stores, plus fixed windows of 16 × 128 × 528 = 1,081,344 bytes a session. [The reader's check](#the-readers-check) derives both and compares them with the release's 763,205,315,794 parameters and 890 bytes per token.

### Changed since V4-Flash

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Layers and width | 43 of 4,096 numbers | 40 of 5,120 numbers |
| Tokens and data | 32 trillion, text only | 45 trillion; 7 tokens of text to 1 of mixed data |
| Sequences and sparse attention | 4K, 16K, 64K and 1M; dense for the first 1 trillion tokens | 64K at step 1, sparse from scratch; 1M from 34 trillion |
| Optimisers for tables | AdamW for the embedding and head | Sinkhorn balancing for the embedding, head and Engram tables |
| Cache per token | 3,514 bytes | 890 bytes |
| Extra modules | None | Engram, 196.6 billion parameters at layers 1 and 14; a three-layer drafter |
| Prompt format | V4 tags; three named modes | Spaced DSML tags; numeric effort; a System token |

*Status: reported, and in the code, in the chapters cited: 7 to 18, 21, 22 and 30.*

## The reader's check

Count the parameters and the long-range cache of the 16-layer testbed on [the blueprint page](#the-smaller-testbed), then compare both with the released model. Give parameters as an integer and the cache as bytes per token, excluding the fixed windows. You need:

- 16 layers, width 512; 129,280-token vocabulary; untied head and embedding; 4 copies; 8 attention heads of 512; indexer 32 heads of 128, top-k 512, 2,048 candidate blocks of 8.
- Per layer: query lora 128, output 4 groups of 32, one 128-entry window, 32 routed experts of width 256 (top-4) and one shared expert. Engram at layers 1 and 12 has 4,000,000 rows of 32, projection 2,560 × 768 and gate weights 2 × 4 × 512.
- Layer map: merging stores at 2 and 6 (m = 2); store at 8 (m = 1); Reindex at 10, 12, 14; window-only at 0, 1; Reuse at 3, 4, 5, 7, 9, 11, 13, 15.
- An entry is 288 + 68 = 356 bytes; a merging store pays 178 bytes per token, a one-to-one store 356. The release's comparators: 763,205,315,794 parameters and 890 bytes per token.

Try it before reading on.

| Part | Working | Parameters |
|---|---|---|
| Embedding and head | 2 × 129,280 × 512 | 132,382,720 |
| Attention, 16 layers | 16 × (65,536 + 128 + 524,288 + 262,144 + 512 + 8 + 131,072 + 65,536) = 16 × 1,049,224 | 16,787,584 |
| Compressors and indexers | 2 × 1,131,136 + 868,992 + 3 × 540,672 | 4,753,280 |
| Routed experts | 16 × 32 × 3 × 512 × 256 | 201,326,592 |
| Shared expert | 16 × 3 × 512 × 256 | 6,291,456 |
| Gates and base biases | 16 × (32 × 512 + 32) | 262,656 |
| Norms | 16 × 2 × 512 | 16,384 |
| Final norm | 512 | 512 |
| mHC | 16 × 2 × (24 × 2,048 + 24 + 3) | 1,573,728 |
| Engram tables | 2 × 4,000,000 × 32 | 256,000,000 |
| Engram projections and gates | 2 × (2,560 × 768 + 2 × 4 × 512) | 3,940,352 |
| **In all** | | **623,335,264** |

*Calculated from the shapes on the blueprint page. The testbed is this book's illustrative design; no published figure exists for it.*

The attention row is `wq_a`, `q_norm`, `wq_b`, `wkv`, `kv_norm`, eight sinks, `wo_a` and `wo_b`. The compressor row is two merging Full layers, layer 8's non-merging pair and three Reindex layers. An Engram projection gives 4 keys and 1 value of 512 numbers, so 2,560 outputs from 24 rows of 32, or 768 inputs. The total is 623,335,264 parameters, 1,224 times fewer than 763,205,315,794 (÷ = 1,224.4); against the 748.49 billion trainable parameters that [chapter 20](20-splitting-the-model-across-gpus.md) counts without vision and drafter, the ratio is about 1,200.

| Store | Layer | Working | Bytes per token |
|---|---|---|---|
| Merging store, m = 2 | 2 | 356 ÷ 2 | 178 |
| Merging store, m = 2 | 6 | 356 ÷ 2 | 178 |
| Store, m = 1 | 8 | 356 | 356 |
| **Three stores** | | **2 × 178 + 356** | **712** |

*Calculated from the entry format on the blueprint page and the layer map; fixed windows excluded.*

At 1,048,576 tokens the testbed's stores take 746,586,112 bytes, plus 1,081,344 bytes of windows. The release's 890 bytes per token is exact from 3 × 178 + 356; at a million tokens that is 933,232,640 bytes, plus 2,703,360 bytes of windows ([chapter 11](11-fewer-bits.md), [chapter 27](27-keeping-the-cache-for-days.md); [V4.1 report, Figure 1](https://arxiv.org/html/2609.19969v1#S0.F1)). The testbed's 712 bytes are 80% of 890: the cache shrank by a fifth while parameters shrank 1,224-fold. Cache size follows entry width and store count.

**A second check.** A builder has 10,000 GPUs, assumes each delivers 500 TFLOP/s on the training mix at 40% of peak, and pays $2 per GPU-hour. Using 4.32 × 10²⁴ FLOPs, how long is the run, how many GPU-hours does it take and what does it cost? Is this DeepSeek's bill?

4.32 × 10²⁴ ÷ (10,000 × 500 × 10¹² × 0.4) = 2.16 × 10⁶ seconds, or 25 days (calculated). That is 10,000 × 25 × 24 = 6,000,000 GPU-hours, and at $2 an hour, $12,000,000 (calculated). Every input is illustrative. The changelog names NVIDIA and Ascend 950DT GPUs without a count, split, time or price; Epoch AI records hardware and time as unknown. DeepSeek's last published bill is V3's: 2.788 million H800 GPU-hours in all, including 2.664 million for pre-training on 14.8 trillion tokens, and $5.576 million at an assumed $2 an hour ([V3 report, §1, Table 1](https://arxiv.org/html/2412.19437v2#S1.T1); [chapter 21](21-the-pre-training-run.md)). The arithmetic prices an assumption, not a fact.

## What isn't public

- **How the 1214 weights were trained.** The 45-trillion-token recipe describes September's V4.1-Flash; October and December have no report. [Chapter 30](30-what-changed-in-1214.md) finds the model, kernel, vision and Engram files byte-identical, `config.json` unchanged, all 48 weight-shard objects new and the encoder changed. The training process behind the new weights is missing.
- **What went into the data before tokenisation.** The report names Common Crawl, a few filters, the 7:1 ratio, the padding limit and document masking, but not source shares, filter thresholds, epoch counts, unique tokens, sample order or decontamination ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1); [chapter 17](17-data.md)). The 45 trillion tokens can be constrained, not rebuilt.
- **How the run was distributed and how long it took.** The changelog says "jointly trained on NVIDIA and Ascend 950DT GPUs" and gives no counts, split, cluster, pipeline, expert, context or Engram sizes, throughput, wall-clock time or price ([Change Log](https://api-docs.deepseek.com/updates/); [chapter 21](21-the-pre-training-run.md)). Epoch AI records hardware and time as unknown. NVIDIA's 128-GPU layout is for its own GB300 hosts on mock data, not DeepSeek's.
- **The post-training data, teachers and settings.** The report gives stage order, objectives, the effort penalty and "over 40" teachers, but no SFT data, task counts, RL hyperparameters, reward constants, teacher identities or environment details ([chapter 24](24-post-training-v41.md), [chapter 25](25-training-agents-at-scale.md)); 1214 has no report. A builder can implement the objective, not reproduce the behaviour it produced.
- **Why the shapes and mechanisms were chosen.** The report names a scaling ladder but gives no sizes, budgets, results or ablations for the 384 experts, four stores, five-fold Engram rate or head-wise Muon ([V4.1 report, §4.1](https://arxiv.org/html/2609.19969v1#S4.SS1); [chapter 21](21-the-pre-training-run.md)). The alternatives DeepSeek tested are not listed, so evidence can rank options but cannot say which it rejected.
- **The production serving stack and the size of its approximations.** The report and deployment notes give cache policy and replay bounds ([V4.1 report, §3.2.1](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS1); [chapter 27](27-keeping-the-cache-for-days.md)); the engine contains no store code, and no number is given for the quality loss from bounded replay. Production hit rates, service objectives, cluster sizes and latency targets are not public. The serving arithmetic is reproducible; the service's measured behaviour is not.

## Next

Part VII ends here, and so does the book. The blueprint pages hold the design, the counts and the exact defaults; this chapter has put them in the order in which a builder needs them, marked where the evidence stops and shown what a smaller testbed can and cannot settle. The reader who wants the reference alone can turn to [Appendix A](../appendices/A-config-field-guide.md) to [E](../appendices/E-what-is-not-public.md); the reader who wants to build has a first gate to pass.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.1, §2.5, §3.2.1, §4.1, §4.2.1, §4.2.2, §5.1, §5.1.4, §5.2.4, Figure 1, Table 2 | Shapes, schedule, data, optimisers, post-training, cache and limits | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1, §2.4, §3.4.2, §4.2.2, §4.2.3, §5.1.2 | V4's schedule, loss spikes and remedies, specialist route and optimiser | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §1, §3.1, §3.2, Table 1 | V3's last published training bill and its distributed layout | `deepseek2024v3` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json`, `inference/model.py`, `encoding/encoding.py`, the tokeniser and the shard counts | `deepseek2026v41flash1214` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | Open port's scope, recipe, proxies, smoke configuration and validation limits | `megatron2026v41` |
| [Epoch AI's DeepSeek V4.1 Flash entry](https://epoch.ai/models/deepseek-v4-1-flash) | The independent 4.3 × 10²⁴ FLOP estimate, with hardware and time unknown | `epoch2026v41` |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book) | Roofline and communication framing for the split and the cost | `austin2025scaling` |
| [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Ablation discipline, transfer limits and the cost of ablations | `benallal2025smol` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The hardware sentence for V4.1-Flash | `deepseek2026changelog` |
| [Chinchilla](https://arxiv.org/abs/2203.15556), §3.3 | The 6*ND* rule of thumb | `hoffmann2022chinchilla` |
| [NeMo AutoModel: DeepSeek-V4.1-Flash](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash) | Ten bytes a parameter in an open fine-tuning recipe | `nvidia2026automodel` |
