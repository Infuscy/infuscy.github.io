# Appendix E. What isn't public

*Appendix. First draft, 22 December 2026. [The outline](../outline.md) lists all chapters and appendices.*

Each chapter from 7 on, except chapter 23, ends with a list of what DeepSeek hasn't published about its part of the model. This appendix puts these lists together, so that the gaps can be seen side by side. It rests on the reports, the released files, DeepSeek's website and its posts, as they were on 22 December 2026.

*What stands in* is what this book uses in place of the missing information. Sometimes that's another team's open report, and sometimes a calculation. It's never evidence of what DeepSeek did.

## The design

The design is the best-known part, because the code and the weights can be read. What's missing is mostly the reasons, and the tests behind them.

| Not public | What is known | What stands in | Chapter |
|---|---|---|---|
| What the new parts cost in quality | For some, that the report calls the loss small. There are no measurements with and without a part | Tests of the replay by [LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) and [vLLM](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), nothing for the rest | [7](../chapters/07-smaller-entries.md#what-isnt-public), [9](../chapters/09-reading-with-half-the-network.md#what-isnt-public), [10](../chapters/10-fewer-layers-that-store.md#what-isnt-public), [11](../chapters/11-fewer-bits.md#what-isnt-public), [13](../chapters/13-the-residual-stream.md#what-isnt-public), [14](../chapters/14-engram.md#what-isnt-public), [27](../chapters/27-keeping-the-cache-for-days.md#what-isnt-public) |
| What Engram adds to V4.1, and how much of its tables is used | Its design and its size | The [Engram paper](https://arxiv.org/abs/2601.07372)'s tests on smaller models | [14](../chapters/14-engram.md#what-isnt-public) |
| Which other layouts and formats were tried | The ones that were chosen | Nothing | [10](../chapters/10-fewer-layers-that-store.md#what-isnt-public), [11](../chapters/11-fewer-bits.md#what-isnt-public) |
| How the indexers are trained, above all those that choose for several layers | V4 mentions a warm-up. V4.1 says that attention was sparse from the start | [V3.2's](https://arxiv.org/abs/2512.02556) method | [8](../chapters/08-fewer-entries.md#what-isnt-public), [10](../chapters/10-fewer-layers-that-store.md#what-isnt-public) |
| When the stretch of the positions is switched on | Its factor, 16, which is also the step from 64K to a million tokens | Nothing | [8](../chapters/08-fewer-entries.md#what-isnt-public) |
| What the report counts as the backbone, as parameters at work and as arithmetic | 552 billion, 8 and 16 billion, and a growth by a quarter | This book's own count from the files | [16](../chapters/16-the-whole-model.md#what-isnt-public) |
| How the weights start | A setting of 0.02 that the example code never reads. For the copies, that some factors start small | The start used by [Hyper-Connections](https://arxiv.org/abs/2409.19606) | [13](../chapters/13-the-residual-stream.md#what-isnt-public), [16](../chapters/16-the-whole-model.md#what-isnt-public) |

## Data and pre-training

This is the largest gap. The methods are described, but the data, the machines and the software stayed at DeepSeek.

| Not public | What is known | What stands in | Chapter |
|---|---|---|---|
| The sources of the texts, their shares, and how often they repeat | 45 trillion tokens, seven of text alone for each one of mixed data, and one source by name, Common Crawl | [FineWeb](https://arxiv.org/abs/2406.17557) and [Olmo 3](https://arxiv.org/abs/2512.13961) | [17](../chapters/17-data.md#what-isnt-public) |
| How texts were judged, and whether test questions were taken out | That models scored the texts. Test questions aren't mentioned | [Olmo 3](https://arxiv.org/abs/2512.13961)'s way of doing both | [17](../chapters/17-data.md#what-isnt-public) |
| What was kept from V4's data | V4's report, on V4's own data | Nothing | [17](../chapters/17-data.md#what-isnt-public) |
| How the vision encoder was trained | Its two stages, their data in round numbers, and when it joins the main run | [SigLIP](https://arxiv.org/abs/2303.15343), which publishes its settings | [15](../chapters/15-images.md#what-isnt-public) |
| The trials before the run, and the details of each change during it | The final sizes, rates and moments of change | DeepSeek's curves for [its first model](https://arxiv.org/abs/2401.02954) | [21](../chapters/21-the-pre-training-run.md#what-isnt-public) |
| The course of the loss, and whether Anticipatory Routing was in use | That there was no instability | Nothing | [12](../chapters/12-experts.md#what-isnt-public), [21](../chapters/21-the-pre-training-run.md#what-isnt-public) |
| The finer points of the optimisers: formats, clipping, what exactly is split, and the rule for the encoder and the drafter | The three methods, their formulas and their settings | [V3's](https://arxiv.org/abs/2412.19437) formats and clipping, and [GLM-5](https://arxiv.org/abs/2602.15763)'s test of splitting by head | [16](../chapters/16-the-whole-model.md#what-isnt-public), [18](../chapters/18-optimisers.md#what-isnt-public) |
| How the network was trained in FP8 | V4 mentions a framework, and V4.1 only Engram's tables | [V3's](https://arxiv.org/abs/2412.19437) detailed description | [11](../chapters/11-fewer-bits.md#what-isnt-public) |
| How the experts' biases were trained | The step, 0.001. The files show that the biases hardly changed in V4's post-training, and not at all in V4.1 from September's release on | [V3's](https://arxiv.org/abs/2412.19437) schedule | [12](../chapters/12-experts.md#what-isnt-public), [30](../chapters/30-what-changed-in-1214.md#what-isnt-public) |
| The hardware, the time and the cost | Two kinds of GPU, NVIDIA's and Ascend's, in one sentence of the [changelog](https://api-docs.deepseek.com/updates/) | [Epoch AI's](https://epoch.ai/models/deepseek-v4-1-flash) figure for the arithmetic, and [V3's](https://arxiv.org/abs/2412.19437) GPU hours | [20](../chapters/20-splitting-the-model-across-gpus.md#what-isnt-public), [21](../chapters/21-the-pre-training-run.md#what-isnt-public) |
| How the model was split across GPUs, and how fast it ran | The methods in words, and two of V4's measurements | NVIDIA's settings and speeds, in its [port to Megatron-LM](https://github.com/NVIDIA/Megatron-LM/pull/7224) | [10](../chapters/10-fewer-layers-that-store.md#what-isnt-public), [20](../chapters/20-splitting-the-model-across-gpus.md#what-isnt-public) |
| The training software and its kernels | The kernels for serving, and DualPipe, an example of V3's pipeline | The same [port](https://github.com/NVIDIA/Megatron-LM/pull/7224), which leaves out pictures and the drafter, and NVIDIA's [recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) for the drafter | [19](../chapters/19-kernels.md#what-isnt-public), [20](../chapters/20-splitting-the-model-across-gpus.md#what-isnt-public) |
| The weights before post-training | Their scores | [V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base), the nearest public model | [21](../chapters/21-the-pre-training-run.md#what-isnt-public) |

## Post-training and testing

The two reports give the formulas and few of the numbers.

| Not public | What is known | What stands in | Chapter |
|---|---|---|---|
| The tasks for agents, their number and their mix | How they're made and checked, in outline | [GLM-5](https://arxiv.org/abs/2602.15763), whose report says more | [25](../chapters/25-training-agents-at-scale.md#what-isnt-public) |
| The settings of SFT and reinforcement learning, and what they cost | The method, GRPO, and its formula | Settings of four open projects, in [chapter 24](../chapters/24-post-training-v41.md#settings-from-open-recipes) | [24](../chapters/24-post-training-v41.md#what-isnt-public), [25](../chapters/25-training-agents-at-scale.md#what-isnt-public) |
| The numbers behind the effort levels | The formula, and that low, high and max are 50, 75 and 100 | Example values, marked as such | [22](../chapters/22-what-the-model-reads-and-writes.md#what-isnt-public), [24](../chapters/24-post-training-v41.md#what-isnt-public) |
| The teachers, and how much each counts | That there are more than 40 | Nothing | [24](../chapters/24-post-training-v41.md#what-isnt-public) |
| How training runs are merged | That they are, between the rounds | [Olmo 3](https://arxiv.org/abs/2512.13961), which averages two runs | [24](../chapters/24-post-training-v41.md#what-isnt-public) |
| Who judges answers that can't be checked | V4's judge, which is the model itself. V4.1 mentions none | Nothing | [24](../chapters/24-post-training-v41.md#what-isnt-public) |
| The sizes and age limits of asynchronous training | What is left out of the loss, and why | [AReaL](https://arxiv.org/abs/2505.24298)'s tests on a small model | [25](../chapters/25-training-agents-at-scale.md#what-isnt-public) |
| How post-training prepares for FP4 and for the replay | That it imitates both | Nothing | [9](../chapters/09-reading-with-half-the-network.md#what-isnt-public), [11](../chapters/11-fewer-bits.md#what-isnt-public), [27](../chapters/27-keeping-the-cache-for-days.md#what-isnt-public) |
| The conditions of the tests: number of runs, effort, limits, luck | The program around the model in the tests of code | Outside tests with published conditions ([appendix F](F-outside-evaluations.md)) | [29](../chapters/29-measuring-the-model.md#what-isnt-public), [30](../chapters/30-what-changed-in-1214.md#what-isnt-public) |

## Serving

Much of the software for serving is public. How the service runs day by day is known only from DeepSeek's posts.

| Not public | What is known | What stands in | Chapter |
|---|---|---|---|
| Parts of the software: the store, the dispatchers, the split into groups, and some kernels | Their work, described in DeepSeek's [Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | Nothing | [26](../chapters/26-running-the-model.md#what-isnt-public), [27](../chapters/27-keeping-the-cache-for-days.md#what-isnt-public) |
| The size of the service, and its targets for waiting | One cluster handles 155 trillion tokens a day | Nothing | [26](../chapters/26-running-the-model.md#what-isnt-public) |
| How much the stored cache saves, and how often the windows are gone | The share for V3 and R1 on one day of 2025, 56% | That share | [27](../chapters/27-keeping-the-cache-for-days.md#what-isnt-public) |
| What V4.1's kernels and shared layers gain | How many kernels a layer needs | Timings by [LMSYS](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) and [vLLM](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) | [10](../chapters/10-fewer-layers-that-store.md#what-isnt-public), [19](../chapters/19-kernels.md#what-isnt-public) |
| Whether training and serving give the same bits | That V4 aimed at it | Nothing | [19](../chapters/19-kernels.md#what-isnt-public) |
| How the drafter was trained, and how many guesses pass in daily use | The formulas, and shares measured on one set of prompts | [DeepSpec](https://github.com/deepseek-ai/DeepSpec), the training program for smaller models, and NVIDIA's [recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) for V4.1's drafter | [28](../chapters/28-dspark-drafting-ahead.md#what-isnt-public) |
| What DeepSeek's app tells the model, and how it handles faulty output | The form of the prompts | Nothing | [22](../chapters/22-what-the-model-reads-and-writes.md#what-isnt-public) |

## The release of December

1214 came with a model card, an announcement and a line in the changelog. None of them says how it was made.

| Not public | What is known | What stands in | Chapter |
|---|---|---|---|
| How 1214 was trained | That training went on from October's weights, and how far they moved, as the files show | The [V4.1 report](https://arxiv.org/abs/2609.19969), which describes September's model | [30](../chapters/30-what-changed-in-1214.md#what-isnt-public) |
| What self-feedback means | One sentence in [October's announcement](https://api-docs.deepseek.com/news/news261017/) | Nothing | [30](../chapters/30-what-changed-in-1214.md#what-isnt-public) |
| Whether the API builds its prompts with the released code | That it serves 1214 | Nothing | [30](../chapters/30-what-changed-in-1214.md#what-isnt-public) |

## Values without a reason

The files show these values, and the code shows what they do. DeepSeek doesn't say why it chose them, or what else it tried.

| Value | Setting in `config.json` | Chapter |
|---|---|---|
| Entries of 512 numbers, with narrow middles of 1,280 and 1,024 | `head_dim`, `q_lora_rank`, `o_lora_rank` | [7](../chapters/07-smaller-entries.md#what-isnt-public) |
| Queries without the step that brings each head's to a standard size, which V4 had |  | [7](../chapters/07-smaller-entries.md#what-isnt-public) |
| A window of 128 tokens, 512 entries to read, and 32 heads for the choice | `sliding_window`, `index_topk`, `index_n_heads` | [8](../chapters/08-fewer-entries.md#what-isnt-public) |
| Slower positions for the long-range entries | `compress_rope_theta` | [8](../chapters/08-fewer-entries.md#what-isnt-public) |
| Half of the layers for reading, and a replay of one window |  | [9](../chapters/09-reading-with-half-the-network.md#what-isnt-public) |
| A variant that DeepInfer can run and V4.1 doesn't use, with windows made from the encoder's output |  | [9](../chapters/09-reading-with-half-the-network.md#what-isnt-public) |
| Four stores, and a pool of 2,048 blocks of 8 entries | `kv_source_layer_ids`, `candidate_topk_blocks`, `candidate_block_size` | [10](../chapters/10-fewer-layers-that-store.md#what-isnt-public) |
| One scale for 32 × 32 numbers in FP8, where V4 had 128 × 128 | `weight_block_size` | [11](../chapters/11-fewer-bits.md#what-isnt-public) |
| No Hadamard transform before the index keys are rounded, which V4 had |  | [11](../chapters/11-fewer-bits.md#what-isnt-public) |
| 384 experts in a layer, 6 for each token, and one for all | `n_routed_experts`, `num_experts_per_tok`, `n_shared_experts` | [12](../chapters/12-experts.md#what-isnt-public) |
| Results of the chosen experts times 1.5 | `routed_scaling_factor` | [12](../chapters/12-experts.md#what-isnt-public) |
| Scores from Sqrt(Softplus), and no layers that route by token ID |  | [12](../chapters/12-experts.md#what-isnt-public) |
| Four copies, 20 rounds of balancing, and output weights of up to 2 | `hc_mult`, `hc_sinkhorn_iters` | [13](../chapters/13-the-residual-stream.md#what-isnt-public) |
| 10⁻²⁰ in RMSNorm, where V4 had 10⁻⁶ | `rms_norm_eps` | [13](../chapters/13-the-residual-stream.md#what-isnt-public) |
| 16 million rows for each hash head, and runs of up to four tokens | `engram_vocab_size`, `engram_max_ngram_size` | [14](../chapters/14-engram.md#what-isnt-public) |
| A signed square root in Engram's gate |  | [14](../chapters/14-engram.md#what-isnt-public) |
| Pictures read row by row, with up to 1,024 positions | `max_image_tokens` | [15](../chapters/15-images.md#what-isnt-public) |
| A space before the name of each tag |  | [22](../chapters/22-what-the-model-reads-and-writes.md#what-isnt-public) |
| A drafter with 128 experts in a layer, 3 for each token | `dspark_n_routed_experts`, `dspark_num_experts_per_tok` | [28](../chapters/28-dspark-drafting-ahead.md#what-isnt-public) |

An empty cell means that the choice is built into the code or the prompts, and has no setting of its own.

## What looks like a gap, but isn't

- **The settings.** All 87 are public. [Appendix A](A-config-field-guide.md) lists them.
- **The design of 1214.** It's the same as September's. The files of all three versions can be compared, and among those with code and settings, only the ones that write prompts differ ([chapter 30](../chapters/30-what-changed-in-1214.md#compare-the-files-first)).
- **What older reports hold.** V4.1's report builds on V4's, and V4's on V3's and V3.2's. A step that one of them leaves out is often explained in an earlier one.
- **Tests by others.** Several outside testers have published results for 1214 ([appendix F](F-outside-evaluations.md)).

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969) | What DeepSeek says about V4.1 | `deepseek2026v41` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The two kinds of GPU | `deepseek2026changelog` |
| [DeepSeek-V4.1-Flash-1017: Wish-Driven Programming Made Real](https://api-docs.deepseek.com/news/news261017/) | Self-feedback | `deepseek2026news1017` |
| [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | The parts of the service that aren't released | `deepseek2026deployqa` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) | FP8 training, the step of the biases, formats, clipping and GPU hours | `deepseek2024v3` |
| [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) | The training of an indexer | `deepseek2025v32` |
| [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954) | Curves for the batch size and the learning rate | `deepseek2024llm` |
| [DeepSeek-V4-Flash-Base (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) | The nearest public base model | `deepseek2026v4flashbase` |
| [DeepSpec: a full-stack codebase for training and evaluating speculative decoding algorithms](https://github.com/deepseek-ai/DeepSpec) | How DeepSeek trains drafters for smaller models | `deepseek2026deepspec` |
| [Train a DSpark Drafter for Speculative Decoding (NeMo AutoModel documentation)](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) | A recipe for V4.1's drafter | `nvidia2026dsparkrecipe` |
| [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372) | Tests of Engram | `cheng2026engram` |
| [Hyper-Connections](https://arxiv.org/abs/2409.19606) | How the mixing of copies can start | `zhu2024hyper` |
| [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) | Settings for training a vision encoder | `zhai2023siglip` |
| [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) | An open dataset | `penedo2024fineweb` |
| [Olmo 3](https://arxiv.org/abs/2512.13961) | Open data, removing test questions, merging | `olmo2025olmo3` |
| [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) | Tasks for agents, and splitting Muon by head | `zeng2026glm5` |
| [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298) | Limits on the age of samples | `fu2025areal` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | An open version of V4.1's training code | `megatron2026v41` |
| [DeepSeek V4.1 Flash (model database entry)](https://epoch.ai/models/deepseek-v4-1-flash) | An estimate of the arithmetic | `epoch2026v41` |
| [SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) | A test of the replay, and timings | `lmsys2026v41` |
| [DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) | Another test of the replay | `vllm2026v41` |
| [Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep) | Timings in a large service | `vllm2026pd` |
