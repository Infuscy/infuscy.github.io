# Sources for a book on building DeepSeek-V4.1-Flash-1214

These 180 sources cover what a reader needs to understand how DeepSeek-V4.1-Flash-1214 is designed and trained. Each entry says what the book needs that source for.

Titles, authors, dates, links and licences were checked on 14 and 15 December 2026, and those of later additions from 20 to 22 December. The 7 entries with a detail that couldn't be confirmed are marked **To check**. The catalogue links to everything and copies nothing. [references.bib](references.bib) holds the same sources under the same keys.

**Contents**

- [Read this first](#read-this-first)
- [How to read an entry](#how-to-read-an-entry)
- [Reading order for newcomers](#reading-order-for-newcomers)
- [Reading order for experienced readers](#reading-order-for-experienced-readers)
- [Sources by topic](#sources-by-topic)
- [Where to look for new sources](#where-to-look-for-new-sources)
- [Known gaps](#known-gaps)
- [Which source explains what](#which-source-explains-what)
- [Worked numbers](#worked-numbers)
- [What was left out](#what-was-left-out)

## Read this first

- **1214 is an update to the weights, not a new design.** Its `config.json` and model code are identical to the September and October releases. What changed is the trained weights and the way prompts are turned into tokens.
- **Two reports carry the book.** The [V4.1 report](https://arxiv.org/abs/2609.19969) is the main source, but it's written as a list of changes to V4. Keep the [V4 report](https://arxiv.org/abs/2606.19348) open next to it.
- **DeepSeek hasn't published everything.** It doesn't say how 1214 was trained, what data went in, or what training cost. [Known gaps](#known-gaps) lists what's missing and what to use instead, so the book can say "not disclosed" rather than guess.
- **The nearest thing to open training code isn't from DeepSeek.** DeepSeek released code for running the model. [Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224) is an outside version of the training side, for text only.
- **Plan to draw your own diagrams.** About half the papers here, including both DeepSeek reports, use arXiv's standard licence, which doesn't let others reuse their figures. The V4.1 report may be an exception: DeepSeek also includes its PDF in the [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), which is under the MIT licence. Ask DeepSeek (research@deepseek.com) before relying on that.

## How to read an entry

After each description come the author, date, level, licence and the key used in `references.bib`.

- **Must read (36), Supporting (115), Optional (29):** how much the book depends on the source.
- **Foundation or Core:** foundation sources teach general ideas that experienced machine learning readers can skip. Core sources bear directly on this model.
- **Section numbers** such as §2.4.2 refer to the V4.1 report unless another report is named.

| Licence | What the book can do |
|---|---|
| CC BY | Reuse text and figures with credit |
| CC BY-SA | The same, but adapted versions must carry the same licence |
| CC BY-NC-SA, CC BY-NC-ND | Nothing beyond normal quotation in a book that is sold, unless the author agrees |
| arXiv licence, or none stated | Cite and describe. Ask before reusing a figure, or draw your own |
| MIT, Apache-2.0, CC0 | Quote code. MIT and Apache-2.0 require you to include the licence notice |

Have your publisher confirm before you reuse anything.

## Reading order for newcomers

For readers who can program but are new to machine learning.

1. **Maths and neural networks, if needed.** [Mathematics for Machine Learning](https://mml-book.github.io) (chapters 2, 5 and 6), then [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) or [Understanding Deep Learning](https://udlbook.github.io/udlbook/).
2. **A small language model.** [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) (chapters 2 to 7), with [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) as the reference. Then the parts V4.1 still uses: [the Transformer paper](https://arxiv.org/abs/1706.03762), [rotary embeddings](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467) and [gated activations](https://arxiv.org/abs/2002.05202).
3. **Training at scale.** [Stanford CS336](https://cs336.stanford.edu) as the main course. Add [How to Scale Your Model](https://jax-ml.github.io/scaling-book) for rough calculations, [Chinchilla](https://arxiv.org/abs/2203.15556) for training budgets and the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) for splitting work across GPUs.
4. **Post-training.** [Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch), then [Lambert's RLHF book](https://rlhfbook.com/), [GRPO](https://arxiv.org/abs/2402.03300) and [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
5. **Serving.** [Inference Engineering](https://www.baseten.co/inference-engineering/), then [PagedAttention](https://arxiv.org/abs/2309.06180) and [speculative decoding](https://arxiv.org/abs/2211.17192).
6. **The model itself.** Continue with the order below.

## Reading order for experienced readers

For readers who already know Transformers, mixture of experts and distributed training.

1. **How DeepSeek got here.** [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeekMoE](https://arxiv.org/abs/2401.06066), [loss-free balancing](https://arxiv.org/abs/2408.15664), [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Insights into V3](https://arxiv.org/abs/2505.09343).
2. **Sparse attention.** [NSA](https://arxiv.org/abs/2502.11089), [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556), [vLLM's V4 post](https://vllm.ai/blog/2026-04-24-deepseek-v4), then §2.3 of the [V4 report](https://arxiv.org/abs/2606.19348).
3. **The rest of V4.** [mHC](https://arxiv.org/abs/2512.24880), [Muon](https://kellerjordan.github.io/posts/muon/) and [Muon at scale](https://arxiv.org/abs/2502.16982), then the V4 report in full.
4. **What V4.1 adds.** [YOCO](https://arxiv.org/abs/2405.05254), [Cross-Layer Attention](https://arxiv.org/abs/2405.12981), [IndexCache](https://arxiv.org/abs/2603.12201), [HISA](https://arxiv.org/abs/2603.28458), [Engram](https://arxiv.org/abs/2601.07372) and [DSpark](https://arxiv.org/abs/2607.05147), then the [V4.1 report](https://arxiv.org/abs/2609.19969) in full, with [microscaling formats](https://arxiv.org/abs/2310.10537) and [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) next to §2.4.4.
5. **Post-training.** [GRPO](https://arxiv.org/abs/2402.03300), [DeepSeek-R1](https://arxiv.org/abs/2501.12948), §5 of the V4 report, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation), §5 of the V4.1 report, [GLM-5](https://arxiv.org/abs/2602.15763).
6. **Training and serving it.** [Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224), [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash) and the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md).
7. **1214.** The [changelog](https://api-docs.deepseek.com/updates/) and [1214 announcement](https://api-docs.deepseek.com/news/news261214/), then `encoding/README.md` and `inference/model.py` in the [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

## Sources by topic

### The target model

What DeepSeek itself has published about V4.1-Flash and its December update.

**Must read**

- **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. The main source for the book: architecture (§2), training and serving systems (§3), pre-training (§4) and post-training (§5). It describes the September release; 1214 has no report of its own. *DeepSeek-AI, Sep 2026. Core. arXiv licence.* `deepseek2026v41`
- **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. V4.1 is written as a set of changes to V4, so many mechanisms are only explained here: compressed attention (§2.3), Muon (§2.4), the training framework (§3.4) and FP4 training (§5.2.1). Submitted in April 2026 with the V4 release, although the arXiv number is from June. *DeepSeek-AI, Apr 2026. Core. arXiv licence.* `deepseek2026v4`
- **[DeepSeek-V4.1-Flash-1214 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**. Model card, `config.json`, prompt encoder (`encoding/README.md`) and a readable reference implementation (`inference/model.py`, 1,312 lines). When the reports leave out a detail, this code settles it. *DeepSeek-AI, Dec 2026. Core. MIT.* `deepseek2026v41flash1214`
- **[Change Log](https://api-docs.deepseek.com/updates/)**. Lists what each update changed. Its 14 December entry has the only official statement on training hardware: "jointly trained on NVIDIA and Ascend 950DT GPUs". *DeepSeek-AI, Dec 2026. Core. None stated.* `deepseek2026changelog`
- **[DeepSeek-V4.1-Flash-1214: More Autonomy, Less Effort](https://api-docs.deepseek.com/news/news261214/)**. The release announcement: benchmark gains, computer use and parallel tool calls. It says nothing about how 1214 was trained. *DeepSeek-AI, Dec 2026. Core. None stated.* `deepseek2026news1214`

**Supporting**

- **[DeepSeek-V4.1-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)**. The September release. Holds the report PDF and `evaluation/README.md`, which the 1214 repository leaves out. *DeepSeek-AI, Sep 2026. Core. MIT.* `deepseek2026v41flashrepo`
- **[DeepSeek-V4.1-Flash: Smarter, Faster, More Efficient](https://api-docs.deepseek.com/news/news260910/)**. The September launch announcement: native multimodal support, the 552B backbone, 8B and 16B active parameters, cache ratios and API pricing. *DeepSeek-AI, Sep 2026. Core. None stated.* `deepseek2026news0910`
- **[DeepSeek-V4.1-Flash-1017 (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**. The October weights. Its code and settings are the same as September's, file for file, except for the Jinja template. Its README carries the October benchmark table. *DeepSeek-AI, Oct 2026. Core. MIT.* `deepseek2026v41flash1017`
- **[DeepSeek-V4.1-Flash-1017: Wish-Driven Programming Made Real](https://api-docs.deepseek.com/news/news261017/)**. The October update. Gives the only hint about training after the report: 1017 was improved with reinforcement learning that uses the model's own feedback. *DeepSeek-AI, Oct 2026. Core. None stated.* `deepseek2026news1017`
- **[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)**. The production version of the prompt format: turns chat requests into V4.1 prompts and token IDs, and parses the replies. For the chapter on prompt encoding, where 1214 differs from earlier releases. *DeepSeek-AI, Sep 2026. Core. MIT.* `deepseek2026recipe`

### DeepSeek lineage

Where V4.1's parts came from. Read in release order.

**Must read**

- **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. Introduces Multi-head Latent Attention (MLA), DeepSeek's first step in shrinking the KV cache, the stored keys and values that let a model avoid re-reading its prompt. *DeepSeek-AI, May 2024. Core. arXiv licence.* `deepseek2024v2`
- **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. The base design that V4 inherits (V4 §2.1): FP8 training, loss-free expert balancing and multi-token prediction. Also gives what the V4.1 report doesn't: a training bill, 2.788 million H800 GPU hours. *DeepSeek-AI, Dec 2024. Core. arXiv licence.* `deepseek2024v3`
- **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. Introduces DeepSeek Sparse Attention (DSA), where a small indexer picks the past tokens most worth attending to. The compressed attention in V4 and V4.1 builds on it. *DeepSeek-AI, Dec 2025. Core. arXiv licence.* `deepseek2025v32`

**Supporting**

- **[Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures](https://arxiv.org/abs/2505.09343)**. DeepSeek's reflections on hardware after training V3 on 2,048 H800 GPUs. The reasoning behind designing model and machine together. *Chenggang Zhao et al., May 2025. Core. arXiv licence.* `zhao2025insights`
- **[DeepSeek-V4-Flash-Base (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base)**. The nearest public base model, meaning one released before post-training. DeepSeek lists no base weights for V4.1. *DeepSeek-AI, Apr 2026. Core. MIT.* `deepseek2026v4flashbase`
- **[DeepSeek-V4-Flash (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)**. V4's settings and a readable implementation of its attention. Comparing `inference/model.py` with 1214's copy shows what V4.1 changed, including a step that the V4.1 report doesn't mention. *DeepSeek-AI, Apr 2026. Core. MIT.* `deepseek2026v4flash`
- **[DeepSeek-V3.2-Exp (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp)**. The code behind the V3.2 report. Shows how its cache is laid out, which the report leaves out: FP8 entries, a BF16 position key and a small indexer key. *DeepSeek-AI, Sep 2025. Core. MIT.* `deepseek2025v32exp`

**Optional**

- **[DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954)**. One of DeepSeek's first models, with its own scaling-law study. Shows where the method started, though DeepSeek Coder came out before it. *DeepSeek-AI, Jan 2024. Core. arXiv licence.* `deepseek2024llm`
- **[DeepSeek-Coder-V2: Breaking the Barrier of Closed-Source Models in Code Intelligence](https://arxiv.org/abs/2406.11931)**. V4's section on training data (§4.1) points back to this paper. *DeepSeek-AI, Jun 2024. Core. CC BY 4.0.* `deepseek2024coderv2`

### Attention and the KV cache

Start in the reports: V2 (Multi-head Latent Attention), V3.2 (DeepSeek Sparse Attention), V4 §2.3 (Compressed Sparse Attention, or CSA) and V4.1 §2.2–2.3 (the encoder-decoder split and CSA2).

**Must read**

- **[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)**. DeepSeek's first design for training sparse attention from the start instead of adding it later. V4.1 also trains sparse attention from scratch (§4.2.2). *Jingyang Yuan et al., Feb 2025. Core. arXiv licence.* `yuan2025nsa`
- **[You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)**. The first half of the network builds the cache and the second half reuses it. V4.1 names it as the inspiration for its Causal Encoder-Decoder (§2.2). *Yutao Sun et al., May 2024. Core. arXiv licence.* `sun2024yoco`
- **[Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)**. Shares keys and values between neighbouring layers. V4.1 §2.3 lists layer sharing as one of three ways to shrink the cache. *William Brandon et al., May 2024. Core. CC BY 4.0.* `brandon2024cla`

**Supporting**

- **[DeepSeek V4 in vLLM: Efficient Long-context Attention](https://vllm.ai/blog/2026-04-24-deepseek-v4)**. Explains V4's compressed attention from first principles. A good first read before V4 §2.3. *vLLM Team, Apr 2026. Core. None stated.* `vllm2026v4`
- **[IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/abs/2603.12201)**. Reuses one layer's choice of tokens in the layers after it. CSA2's index reuse (§2.3.1) follows the same idea. *Yushi Bai et al., Mar 2026. Core. arXiv licence.* `bai2026indexcache`
- **[You Only Index Once: Cross-Layer Sparse Attention with Shared Routing](https://arxiv.org/abs/2606.06467)**. Computes the routing once and shares it across layers, on top of YOCO-style cache sharing. CSA2 combines the same two ideas. *Yutao Sun et al., Jun 2026. Core. arXiv licence.* `sun2026yoio`
- **[HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention](https://arxiv.org/abs/2603.28458)**. A two-stage indexer that scores blocks first and tokens second. V4.1 cites it for the Hierarchical Sparse Indexer (§2.3.2). *Yufei Xu et al., Mar 2026. Core. CC BY 4.0.* `xu2026hisa`
- **[HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing](https://arxiv.org/abs/2602.03560)**. Sparse layers take both their token choice and their cache from an earlier full-attention layer. Cited beside IndexCache and YOIO in §2.3. *Yizhao Gao et al., Feb 2026. Core. arXiv licence.* `gao2026hysparse`
- **[PowerAttention: Exponentially Scaling of Receptive Fields for Effective Sparse Attention](https://arxiv.org/abs/2503.03588)**. Analyses how far back stacked attention layers can really see. V4.1 uses this result to justify replaying only a short window of the prompt (§2.2, §3.2.2). *Lida Chen et al., Mar 2025. Core. CC BY-NC-SA 4.0.* `chen2025powerattention`
- **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. Multi-query attention: every head shares one set of keys and values. V4 and V4.1 use it (`num_key_value_heads: 1`). *Noam Shazeer, Nov 2019. Foundation. arXiv licence.* `shazeer2019mqa`
- **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)**. The middle ground between multi-head and multi-query attention, and a common baseline when comparing cache sizes. *Joshua Ainslie et al., May 2023. Foundation. CC BY 4.0.* `ainslie2023gqa`
- **[YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)**. Stretches rotary positions to longer contexts. The 1214 config uses it with factor 16, from 65,536 to 1,048,576 tokens. *Bowen Peng et al., Aug 2023. Core. CC BY 4.0.* `peng2023yarn`
- **[Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)**. Explains attention sinks: why early tokens attract attention, and what breaks when a sliding window drops them. Cited in V4 §2.3.3. *Guangxuan Xiao et al., Sep 2023. Core. CC BY 4.0.* `xiao2023streaming`
- **[Mistral 7B](https://arxiv.org/abs/2310.06825)**. A short, clear description of sliding-window attention, which V4.1 uses alone in its first two layers and as an extra branch elsewhere. *Albert Q. Jiang et al., Oct 2023. Foundation. CC BY 4.0.* `jiang2023mistral`

### Mixture of experts

Start in the reports: V4 §2.1 and V4.1 §2.1. A mixture-of-experts (MoE) layer holds many small networks and runs only a few of them per token.

**Must read**

- **[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)**. Many small experts plus a shared one that always runs. V4.1 keeps both ideas, with 384 routed experts, 6 active per token, and 1 shared. *Damai Dai et al., Jan 2024. Core. arXiv licence.* `dai2024deepseekmoe`
- **[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)**. Balances the load with a per-expert bias instead of an extra loss term. V4.1 extends it with separate biases for text and image tokens (§2.1.1). *Lean Wang et al., Aug 2024. Core. arXiv licence.* `wang2024auxfree`

**Supporting**

- **[Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)**. The paper that made sparsely gated experts practical. Start here if the idea is new. *Noam Shazeer et al., Jan 2017. Foundation. arXiv licence.* `shazeer2017moe`
- **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. Simplifies routing to one expert per token and explains the balancing loss that DeepSeek later removed. *William Fedus et al., Jan 2021. Foundation. arXiv licence.* `fedus2021switch`
- **[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)**. How experts are spread across many devices, the root of today's expert parallelism. *Dmitry Lepikhin et al., Jun 2020. Foundation. arXiv licence.* `lepikhin2020gshard`
- **[Scaling Laws for Fine-Grained Mixture of Experts](https://arxiv.org/abs/2402.07871)**. Scaling laws that treat expert size as a variable. Helps explain the choice of many small experts. *Jakub Krajewski et al., Feb 2024. Core. arXiv licence.* `krajewski2024granularity`
- **[Hash Layers For Large Sparse Models](https://arxiv.org/abs/2106.04426)**. Routes tokens by a fixed hash with no learned gate. V4 does this in its first blocks (§2.1), but the V4.1 code doesn't, so the two make a useful comparison. *Stephen Roller et al., Jun 2021. Core. arXiv licence.* `roller2021hash`

### Residual streams and conditional memory

Start in the reports: V4 §2.2 (mHC), V4.1 §2.4.1 (Single-Pass mHC) and §2.4.2 (Engram).

**Must read**

- **[mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)**. Widens the residual stream, the running sum that carries information between layers, and constrains how the copies mix so that training stays stable. V4.1 uses a cheaper single-pass version. *Zhenda Xie et al., Dec 2025. Core. arXiv licence.* `xie2025mhc`
- **[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)**. Moves memorised facts into a lookup table keyed by short runs of tokens (n-grams). V4.1 drops this paper's causal convolution and trains the table differently (§2.4.2), so don't copy its diagram unchanged. Also in the ACL 2026 proceedings. *Xin Cheng et al., Jan 2026. Core. CC BY 4.0.* `cheng2026engram`

**Supporting**

- **[Engram: Conditional Memory via Scalable Lookup (code)](https://github.com/deepseek-ai/Engram)**. Reference code for the paper's version of Engram. Compare it with `inference/engram.py` in the 1214 repository. *DeepSeek-AI, Jan 2026. Core. Apache-2.0.* `deepseek2026engramrepo`
- **[Hyper-Connections](https://arxiv.org/abs/2409.19606)**. The design that mHC repairs. Read it first to see what went wrong at scale. *Defa Zhu et al., Sep 2024. Core. arXiv licence.* `zhu2024hyper`
- **[Concerning nonnegative matrices and doubly stochastic matrices](https://doi.org/10.2140/pjm.1967.21.343)**. Proves that alternately scaling rows and columns makes both sum to one. mHC uses this directly, and V4.1's optimiser borrows it (§2.5). *Richard Sinkhorn and Paul Knopp, May 1967. Foundation. None stated.* `sinkhorn1967`

### Optimisers

Start in the reports: V4 §2.4 and V4.1 §2.5. V4.1 uses Muon for most weight matrices, AdamW for small parameters, and a Sinkhorn-balanced update for the Engram tables, token embedding and prediction head.

**Must read**

- **[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)**. The original description of Muon: make each weight matrix's update close to orthogonal, using a few steps of Newton-Schulz iteration. *Keller Jordan et al., Dec 2024. Core. None stated.* `jordan2024muon`
- **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. Two fixes that made Muon work at scale: weight decay and a per-parameter update scale. V4.1 uses both, with a scale close to this paper's (§2.5). *Jingyuan Liu et al., Feb 2025. Core. CC BY-NC-ND 4.0.* `liu2025muon`

**Supporting**

- **[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)**. Derives Muon in four steps from a way of measuring linear layers. Useful for explaining why the method works. *Jeremy Bernstein, Mar 2025. Core. None stated.* `bernstein2025muon`
- **[Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)**. V4.1 still uses AdamW for normalisation weights, biases and scaling factors (§2.5). *Ilya Loshchilov and Frank Hutter, Nov 2017. Foundation. arXiv licence.* `loshchilov2017adamw`
- **[Gradient Multi-Normalization for Stateless and Scalable LLM Training](https://arxiv.org/abs/2502.06742)**. Applies Sinkhorn balancing to the gradients of linear layers. V4.1 extends it to its largest tables (§2.5). *Meyer Scetbon et al., Feb 2025. Core. arXiv licence.* `scetbon2025sinkgd`
- **[Why Transformers Need Adam: A Hessian Perspective](https://arxiv.org/abs/2402.16788)**. Shows that parts of a Transformer have very different curvature. V4.1 cites it to explain head-wise Muon, which treats each attention head separately. *Yushun Zhang et al., Feb 2024. Core. CC BY 4.0.* `zhang2024whyadam`
- **[Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers)**. NVIDIA's library of newer optimisers, which Megatron-LM's recipe for V4.1 uses. It holds open versions of V4's Newton-Schulz coefficients and of V4.1's Sinkhorn-balanced update, written to the report's Algorithm 1. *NVIDIA, Aug 2025. Core. Apache-2.0.* `nvidia2025emergingopt`

**Optional**

- **[On the Principles Behind Neural Network Optimizers](https://arxiv.org/abs/2608.16760)**. A thesis on why Adam works and what should follow it. Cited beside the previous paper for head-wise Muon. *Yushun Zhang, Aug 2026. Core. CC BY 4.0.* `zhang2026principles`
- **[Adafactor: Adaptive Learning Rates with Sublinear Memory Cost](https://arxiv.org/abs/1804.04235)**. Keeps row and column statistics instead of one value per weight. V4.1 names this and the next six papers as relatives of Sinkhorn balancing (§2.5). *Noam Shazeer and Mitchell Stern, Apr 2018. Core. arXiv licence.* `shazeer2018adafactor`
- **[Adam-mini: Use Fewer Learning Rates To Gain More](https://arxiv.org/abs/2406.16793)**. Gives each block of parameters one learning rate, about halving Adam's memory. *Yushun Zhang et al., Jun 2024. Core. CC BY 4.0.* `zhang2024adammini`
- **[SRON: State-free LLM Training via Row-wise Gradient Normalization](https://openreview.net/forum?id=BtQLBWr6zI)**. Normalises each row of the gradient and stores no optimiser state. *Ziqing Wen et al., 2025. Core. None stated.* **To check:** OpenReview blocks automated visits, so the title and authors come from V4.1's reference list, not from the paper's own page. `wen2025sron`
- **[Memory-Efficient LLM Pretraining via Minimalist Optimizer Design](https://arxiv.org/abs/2506.16659)**. Asks how little has to be added to plain SGD to match Adam, and starts with column-wise normalisation. *Athanasios Glentis et al., Jun 2025. Core. arXiv licence.* `glentis2025minimalist`
- **[RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based Optimization](https://arxiv.org/abs/2603.20527)**. Replaces Muon's Newton-Schulz step with row normalisation. *Shenyang Deng et al., Mar 2026. Core. CC BY 4.0.* `deng2026rmnp`
- **[Nora: Normalized Orthogonal Row Alignment for Scalable Matrix Optimizer](https://arxiv.org/abs/2605.03769)**. A row-based alternative to Muon that aims to fix instability in RMNP. *Jinghui Yuan et al., May 2026. Core. CC BY 4.0.* `yuan2026nora`
- **[On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer](https://arxiv.org/abs/2603.09952)**. Compares optimisers by how their behaviour changes as a network gets wider. *Ruihan Xu et al., Mar 2026. Core. CC BY 4.0.* `xu2026width`
- **[A method of solving a convex programming problem with convergence rate O(1/k^2)](https://www.mathnet.ru/eng/dan46009)**. The source of Nesterov momentum, which V4.1 applies to Muon. The link goes to the Russian original. *Yurii Nesterov, 1983. Foundation. None stated.* `nesterov1983`

### Low precision

Start in the reports: V3 §3.3 (FP8 training), V4 §5.2.1 (FP4 quantisation-aware training), V4.1 §2.4.4 (FP4 cache).

**Must read**

- **[Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)**. Defines the block formats behind FP4, where a group of values shares one scale. V4.1's indexer cache uses the standard version, MXFP4. *Bita Darvish Rouhani et al., Oct 2023. Core. arXiv licence.* `rouhani2023mx`

**Supporting**

- **[Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)**. NVIDIA's 4-bit format with one scale for every 16 values. V4.1's main cache follows it but leaves out the second, global scale (§2.4.4). *Eduardo Alvarez et al., Jun 2025. Core. None stated.* `nvidia2025nvfp4`
- **[Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)**. The source both reports cite for quantisation-aware training: simulate rounding during training so the weights learn to cope with it. *Benoit Jacob et al., Dec 2017. Foundation. arXiv licence.* `jacob2017qat`
- **[FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)**. Defines the two FP8 formats, E4M3 and E5M2. *Paulius Micikevicius et al., Sep 2022. Foundation. CC BY 4.0.* `micikevicius2022fp8`
- **[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)**. Cited for clamping SwiGLU activations (V4.1 §4.2.1), FP4 training (V4 §5.2.1) and attention sinks (V4 §2.3.3). *OpenAI, Aug 2025. Core. CC BY 4.0.* `openai2025gptoss`
- **[NVIDIA Nemotron 3: Efficient and Open Intelligence](https://arxiv.org/abs/2512.20856)**. An open report on large models trained in NVFP4. Also useful for comparing data and reinforcement learning choices. *NVIDIA, Dec 2025. Core. CC BY 4.0.* `nvidia2025nemotron3`
- **[OCP Microscaling Formats (MX) Specification, Version 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)**. The formal bit layouts of FP8, FP6 and FP4, and the block scales they share. For an appendix on number formats. *Bita Darvish Rouhani et al., Sep 2023. Core. Open specification licence (OWFa 1.0).* `ocp2023mx`

### Vision

Start in the reports: V4.1 §2.1.1 (DeepSeek-ViT), §3.1.1 (training systems) and §4.2.2 (training stages).

**Must read**

- **[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)**. Treats an image as a sequence of patches. DeepSeek-ViT starts from this design (§2.1.1). *Alexey Dosovitskiy et al., Oct 2020. Foundation. arXiv licence.* `dosovitskiy2020vit`
- **[Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)**. The contrastive loss used in the vision encoder's first training stage, on about 47 billion image-text pairs (§4.2.2). *Xiaohua Zhai et al., Mar 2023. Core. CC BY 4.0.* `zhai2023siglip`

**Supporting**

- **[Rotary Position Embedding for Vision Transformer](https://arxiv.org/abs/2403.13298)**. Extends rotary positions to two dimensions, which DeepSeek-ViT uses in place of fixed position embeddings. *Byeongho Heo et al., Mar 2024. Core. CC BY 4.0.* `heo2024ropevit`
- **[DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding](https://arxiv.org/abs/2412.10302)**. DeepSeek's earlier vision model, which cut images into tiles. V4.1 processes varying resolutions directly instead. *Zhiyu Wu et al., Dec 2024. Core. CC BY 4.0.* `wu2024vl2`
- **[DeepSeek-V4-Flash-Vision-Exp (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp)**. The first vision model in the V4 family, made by adding an image encoder to V4-Flash and continuing its training. Compare its `inference/vision.py` with V4.1's. *DeepSeek-AI, Aug 2026. Core. MIT.* `deepseek2026v4vision`
- **[DistTrain: Addressing Model and Data Heterogeneity with Disaggregated Training for Multimodal Large Language Models](https://arxiv.org/abs/2408.04275)**. Trains the vision encoder and the language model as separate jobs. V4.1 cites it for the problem this solves (§3.1.1). *Zili Zhang et al., Aug 2024. Core. CC BY-SA 4.0.* `zhang2024disttrain`

**Optional**

- **[LongCat-Flash-Omni Technical Report](https://arxiv.org/abs/2511.00279)**. Cited in §3.1.1 as a recent system that keeps the encoder separate during training. *Meituan LongCat Team, Oct 2025. Core. arXiv licence.* `longcat2025omni`
- **[DeepSeek-OCR: Contexts Optical Compression](https://arxiv.org/abs/2510.18234)**. DeepSeek's study of how few visual tokens a page of text needs. *Haoran Wei et al., Oct 2025. Core. CC BY 4.0.* `wei2025ocr`
- **[DeepSeek-OCR 2: Visual Causal Flow](https://arxiv.org/abs/2601.20552)**. The follow-up, with an encoder that reorders visual tokens by meaning. *Haoran Wei et al., Jan 2026. Core. CC BY 4.0.* `wei2026ocr2`

### Pre-training data

Start in the reports: V4 §4.1 and V4.1 §4.1. DeepSeek describes its methods but not its sources or mix, so the papers here are comparable examples, not what DeepSeek used.

**Must read**

- **[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)**. Documents how 96 Common Crawl snapshots became a 15-trillion-token dataset, and tests each filtering choice. *Guilherme Penedo et al., Jun 2024. Core. CC BY 4.0.* `penedo2024fineweb`
- **[Olmo 3](https://arxiv.org/abs/2512.13961)**. Releases every stage, checkpoint and data point of a modern model. A public stand-in for steps DeepSeek doesn't disclose. *Team Olmo, Dec 2025. Core. CC BY 4.0.* `olmo2025olmo3`

**Supporting**

- **[DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)**. Controlled experiments on filtering, deduplication and mixing, starting from a 240-trillion-token pool. *Jeffrey Li et al., Jun 2024. Core. CC BY 4.0.* `li2024dclm`
- **[Fewer Truncations Improve Language Modeling](https://arxiv.org/abs/2404.10830)**. Packs documents into training sequences with fewer cuts. V4 cites it, and V4.1 says it improved its own best-fit packing (§4.1). *Hantian Ding et al., Apr 2024. Core. arXiv licence.* `ding2024truncations`
- **[OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents](https://arxiv.org/abs/2306.16527)**. Builds documents that mix images and text from web pages, the same kind of data V4.1 describes. *Hugo Laurençon et al., Jun 2023. Core. CC BY 4.0.* `laurencon2023obelics`
- **[SmolVLM: Redefining small and efficient multimodal models](https://arxiv.org/abs/2504.05299)**. V4.1 uses this small model to score the quality of its image-text data (§4.1). *Andrés Marafioti et al., Apr 2025. Core. CC BY 4.0.* `marafioti2025smolvlm`
- **[FineVision: Open Data Is All You Need](https://arxiv.org/abs/2510.17269)**. 24 million curated image-text samples from more than 200 sources. Comparable to V4.1's domain-specific image data. *Luis Wiedmann et al., Oct 2025. Core. CC BY 4.0.* `wiedmann2025finevision`
- **[StarCoder 2 and The Stack v2: The Next Generation](https://arxiv.org/abs/2402.19173)**. How The Stack v2 gathers source code and handles its licences. V4.1 describes its code data only in outline. *Anton Lozhkov et al., Feb 2024. Core. CC BY-SA 4.0.* `lozhkov2024starcoder2`
- **[The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text](https://arxiv.org/abs/2506.05209)**. 8 TB of openly licensed text. For the discussion of what can legally go into a corpus. *Nikhil Kandpal et al., Jun 2025. Core. CC BY 4.0.* `kandpal2025commonpile`

**Optional**

- **[How to Synthesize Text Data without Model Collapse?](https://arxiv.org/abs/2412.14689)** Tests what happens when synthetic text enters the mix. Cited in V4 §4.1. *Xuekai Zhu et al., Dec 2024. Core. arXiv licence.* `zhu2024synthetic`
- **[LAION-5B: An open large-scale dataset for training next generation image-text models](https://arxiv.org/abs/2210.08402)**. The best-known public set of web images with alt text, comparable to V4.1's 47 billion pairs. *Christoph Schuhmann et al., Oct 2022. Core. CC BY 4.0.* `schuhmann2022laion`

### Scaling and training systems

Start in the reports: V3 §3, V4 §3 and V4.1 §3.1. DeepSeek publishes many kernels but no training framework.

**Must read**

- **[The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook)**. Explains every kind of parallelism the book needs, with measurements from more than 4,000 runs on up to 512 GPUs. *Nouamane Tazi et al., 2025. Foundation. Apache-2.0.* `tazi2025ultrascale`
- **[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)**. How to split a fixed compute budget between model size and training data. *Jordan Hoffmann et al., Mar 2022. Foundation. arXiv licence.* `hoffmann2022chinchilla`
- **[\[Tracking and Reference\] DeepSeek-V4.1-Flash support (pull request #7224)](https://github.com/NVIDIA/Megatron-LM/pull/7224)**. The nearest thing to open training code for V4.1. It covers cache sharing, single-pass mHC, Engram, FP8, head-wise Muon and Sinkhorn balancing, with a benchmark recipe for 128 GB300 GPUs. Vision, DSpark and FP4 training are out of scope. *NVIDIA Megatron-LM contributors, Sep 2026. Core. Mixed; see repository.* `megatron2026v41`

**Supporting**

- **[Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://arxiv.org/abs/2408.14158)**. DeepSeek's account of building a 10,000-GPU cluster. Older hardware, but a detailed look at its network and storage. *Wei An et al., Aug 2024. Core. arXiv licence.* `an2024fireflyer`
- **[DeepSeek-V4 training support (issue #4468)](https://github.com/NVIDIA/Megatron-LM/issues/4468)**. The tracker for training V4 in Megatron-LM, closed on 15 December 2026. The core of V4's text training is in the main branch. FP4 training, vision and further checks were left as follow-ups. *NVIDIA Megatron-LM contributors, Apr 2026. Core. Mixed; see repository.* `megatron2026issue4468`
- **[DeepSeek V4 (Megatron Bridge documentation)](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/deepseek/deepseek-v4.html)**. Tested recipes for pre-training, fine-tuning and long-context runs of V4 on NVIDIA GB200 systems. *NVIDIA, 2026. Core. None stated.* `nvidia2026bridge`
- **[DeepSeek-V4.1-Flash (NeMo AutoModel documentation)](https://docs.nvidia.com/nemo/automodel/model-coverage/large-language-models/deepseek-ai/DeepSeek-V4.1-Flash)**. Fine-tuning recipes for V4.1's text layers and Engram tables. Useful for its list of limits: it doesn't reproduce the report's Engram optimiser, and million-token training isn't supported. *NVIDIA, 2026. Core. None stated; code Apache-2.0.* `nvidia2026automodel`
- **[How to Scale Your Model](https://jax-ml.github.io/scaling-book)**. Teaches how to estimate memory, compute and communication by hand. Useful for every rough calculation in the book. *Jacob Austin et al., Feb 2025. Foundation. None stated.* `austin2025scaling`
- **[Introduction to NVIDIA DGX B200 Systems](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)**. NVIDIA's list of parts for a machine with eight B200s: processors, GPU memory, ordinary memory, SSDs and network cards. *NVIDIA, Oct 2026. Foundation. None stated.* `nvidia2026dgxb200`
- **[The Smol Training Playbook: The Secrets to Building World-Class LLMs](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)**. The decisions, tests and mistakes behind training a model from start to finish. *Loubna Ben Allal et al., Oct 2025. Foundation. None stated.* `benallal2025smol`
- **[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)**. The earlier scaling laws. Read it before Chinchilla to see what changed. *Jared Kaplan et al., Jan 2020. Foundation. arXiv licence.* `kaplan2020scaling`
- **[An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)**. Explains when a bigger batch stops paying off. Background for V4.1's batch of 100.6 million tokens. *Sam McCandlish et al., Dec 2018. Foundation. arXiv licence.* `mccandlish2018largebatch`
- **[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)**. Splits each layer across GPUs (tensor parallelism). *Mohammad Shoeybi et al., Sep 2019. Foundation. arXiv licence.* `shoeybi2019megatron`
- **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)**. Adds pipeline parallelism and shows how to combine the methods. *Deepak Narayanan et al., Apr 2021. Foundation. arXiv licence.* `narayanan2021megatron`
- **[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)**. Splits optimiser state across GPUs to save memory. Cited in V4 §3.4.1 for running Muon at scale. *Samyam Rajbhandari et al., Oct 2019. Foundation. arXiv licence.* `rajbhandari2019zero`
- **[Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts](https://arxiv.org/abs/2502.19811)**. Overlaps expert communication with computation in small slices. Cited in V4 §3.1, which takes the same approach. *Shulai Zhang et al., Feb 2025. Core. CC BY-SA 4.0.* `zhang2025comet`
- **[TileLang: Bridge Programmability and Performance in Modern Neural Kernels](https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html)**. The language DeepSeek uses to write GPU kernels quickly (V4 §3.2). *Lei Wang et al., 2026. Core. None stated.* `wang2026tilelang`
- **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Why the same prompt can give different answers, and how to write kernels that avoid it. V4 §3.3 covers DeepSeek's version. *Horace He and Thinking Machines Lab, Sep 2025. Core. None stated.* `he2025nondeterminism`
- **[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)**. A long, open report on training a 405-billion-parameter model. Useful where DeepSeek is silent, for example on hardware failures. *Aaron Grattafiori et al., Jul 2024. Core. arXiv licence.* `grattafiori2024llama3`
- **[DeepGEMM: clean and efficient BLAS kernel library on GPU](https://github.com/deepseek-ai/DeepGEMM)**. Matrix multiplication in FP8 and FP4, plus the fused Mega-MoE and Mega-mHC kernels named in V4.1 §3.2. *Chenggang Zhao et al., Feb 2025. Core. MIT.* `deepseek2025deepgemm`
- **[TileKernels](https://github.com/deepseek-ai/TileKernels)**. TileLang kernels for expert routing, Engram, quantisation and mHC. Named in V4.1 §3.2. *Xiangwen Wang et al., Apr 2026. Core. MIT.* `deepseek2026tilekernels`
- **[DeepSelect: High-Performance TopK Kernels for DeepSeek Sparse Attention and Sampling](https://github.com/deepseek-ai/DeepSelect)**. Fast top-k selection for sparse attention, with a written explanation of the algorithm. Named in V4.1 §3.2. *Yi Qian et al., Sep 2026. Core. MIT.* `deepseek2026deepselect`
- **[FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA)**. The attention kernels that run V4.1. Support for V3, V3.2 and V4 was removed on 30 September 2026, so use an older version to study those. *Jiashi Li et al., Feb 2025. Core. MIT.* `deepseek2025flashmla`
- **[Fire-Flyer File System (3FS)](https://github.com/deepseek-ai/3FS)**. DeepSeek's distributed file system. It holds the stored KV cache in production and is used by the sandbox platform (V4 §5.2.5). *DeepSeek-AI, Feb 2025. Core. MIT.* `deepseek2025threefs`

**Optional**

- **[DualPipe](https://github.com/deepseek-ai/DualPipe)**. The pipeline schedule from V3, with diagrams that explain it well. *DeepSeek-AI, Feb 2025. Core. MIT.* `deepseek2025dualpipe`

### Post-training

Start in the reports: V4 §5 and V4.1 §5. By its own account V4.1 adds no new algorithm here: supervised fine-tuning, then reinforcement learning, then on-policy distillation.

**Must read**

- **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. Introduces GRPO, the reinforcement learning algorithm used for R1, V4 and V4.1. *Zhihong Shao et al., Feb 2024. Core. arXiv licence.* `shao2024grpo`
- **[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)**. Shows reasoning emerging from reinforcement learning on a base model. The [version in *Nature*](https://doi.org/10.1038/s41586-025-09422-z) is CC BY 4.0, so its figures can be reused with credit. *DeepSeek-AI, Jan 2025. Core. arXiv licence.* `deepseek2025r1`
- **[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation)**. A clear introduction to on-policy distillation, where the student writes and the teacher grades every token. It is the last stage of V4.1's post-training (§5.2.4). *Kevin Lu and Thinking Machines Lab, Oct 2025. Core. None stated.* `lu2025opd`
- **[Reinforcement Learning from Human Feedback](https://rlhfbook.com/)**. Textbook on instruction tuning, reward models, policy gradients, reasoning and distillation. *Nathan Lambert, Jul 2026. Foundation. CC BY-NC-SA 4.0 (chapters), MIT (code).* `lambert2026rlhf`

**Supporting**

- **[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)**. The open report closest to V4.1's approach: DeepSeek's sparse attention, asynchronous agent training and head-wise Muon. *GLM-5-Team, Feb 2026. Core. CC BY 4.0.* `zeng2026glm5`
- **[DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale](https://arxiv.org/abs/2609.22978)**. The platform that runs agents in isolated environments during training (V4.1 §5.1.3). *Jialiang Huang et al., Sep 2026. Core. arXiv licence.* `huang2026dsec`
- **[MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)**. Cited by both reports for on-policy distillation. Explains the choice of loss, reverse KL divergence. *Yuxian Gu et al., Jun 2023. Core. arXiv licence.* `gu2023minillm`
- **[Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495)**. Reward models that reason before they score. Background for the Generative Reward Model in V4 §5.1.1. *Zijun Liu et al., Apr 2025. Core. CC BY-SA 4.0.* `liu2025grm`
- **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. An open reinforcement learning recipe that publishes its settings. Use it where DeepSeek gives formulas without values. *Qiying Yu et al., Mar 2025. Core. arXiv licence.* `yu2025dapo`
- **[AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)**. Fully asynchronous training: what it gains, and how to handle samples written by an older version of the model. Background for V4.1 §5.2. *Wei Fu et al., May 2025. Core. CC BY-NC-ND 4.0.* `fu2025areal`
- **[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)**. Explains why sampling and training must agree, including on which experts are chosen. *Chujie Zheng et al., Dec 2025. Core. arXiv licence.* `zheng2025stabilizing`
- **[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)**. The sequence of fine-tuning, reward model and reinforcement learning that later recipes vary. *Long Ouyang et al., Mar 2022. Foundation. arXiv licence.* `ouyang2022instructgpt`
- **[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)**. The algorithm that GRPO simplifies. *John Schulman et al., Jul 2017. Foundation. arXiv licence.* `schulman2017ppo`
- **[DeepSeek-V4.1 Flash (Miles documentation)](https://miles.radixark.com/docs/models/deepseek/deepseek-v4-1-flash)**. A working open setup for reinforcement learning on V4.1-Flash. It freezes Engram and drops DSpark and vision, so it isn't DeepSeek's recipe. *RadixArk, Dec 2026. Core. Apache-2.0 (code).* `radixark2026miles`
- **[SLAI T-Rex: Full-Parameter Post-training of the DeepSeek-V4 Family on Ascend SuperPOD](https://arxiv.org/abs/2607.20145)**. An outside team post-trains the V4 family on Ascend hardware and reports its efficiency. Relevant because V4.1 was trained partly on Ascend. *Dongfang Li et al., Jul 2026. Core. arXiv licence.* `li2026trex`
- **[Zero Mismatch, Simple Async RL: REINFORCE Zero, DeepSeek-V4.1 and Kimi K3.1](https://vllm.ai/blog/2026-11-06-zero-mismatch-async-rl)**. Makes sampling and training compute the same numbers, with V4.1 as one of its test cases. *Ao Shen et al., Nov 2026. Core. None stated.* `shen2026zeromismatch`

**Optional**

- **[Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276)**. Cited for asynchronous sampling (V4.1 §5.2) and for keeping the vision encoder separate (§3.1.1). *Kimi Team, Feb 2026. Core. CC BY-NC-ND 4.0.* `kimi2026k25`
- **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. A 2.8-trillion-parameter model from the same year. Cited for head-wise Muon (V4.1 §2.5). *Kimi Team, Jul 2026. Core. CC BY-NC-ND 4.0.* `kimi2026k3`

### Inference

Start in the reports: V4 §3.5, V4.1 §2.4.3 (DSpark) and §3.2 (stored cache and bounded replay). Serving has two stages: prefill reads the prompt, and decode writes the answer.

**Must read**

- **[DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)**. V4.1's speculative decoder: a small drafter proposes five tokens at once, and a scheduler decides how many to check, depending on load. *Xin Cheng et al., Jul 2026. Core. CC BY 4.0.* `cheng2026dspark`
- **[DeepInfer: High-performance, large-scale inference framework for DeepSeek models](https://github.com/deepseek-ai/DeepInfer)**. The official inference framework. It leaves out the KV cache store, the split prefill and decode service, and the balancing of requests between GPUs. It does balance the experts. *DeepSeek-AI, Oct 2026. Core. Apache-2.0.* `deepseek2026deepinfer`
- **[DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**. How DeepSeek runs V4.1 in production: group sizes for prefill and decode, where Engram lives, and why cached prompts are kept for more than 72 hours. *DeepSeek-AI, 2026. Core. Apache-2.0.* `deepseek2026deployqa`

**Supporting**

- **[SGLang and Miles Add Day-0 Support for DeepSeek-V4.1](https://www.lmsys.org/blog/2026-09-10-deepseek-v41)**. A detailed outside explanation of cache sharing, sparse retrieval, Engram placement and bounded replay. *SGLang and Miles Teams, Sep 2026. Core. None stated.* `lmsys2026v41`
- **[DeepSeek-V4.1-Flash on vLLM: 5x Agentic Throughput Since Day 0](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)**. A second outside view, covering CSA2, the FP4 cache and bounded replay. *Inferact and the vLLM Team, Oct 2026. Core. None stated.* `vllm2026v41`
- **[Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/3122a25220273cb0806f591e52c4171bd869d8ad/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)**. DeepSeek's overview of how it served V3 and R1. The V4.1 deployment Q&A builds on it. *DeepSeek-AI, Mar 2025. Core. CC0 1.0.* `deepseek2025infra`
- **[DeepSpec: a full-stack codebase for training and evaluating speculative decoding algorithms](https://github.com/deepseek-ai/DeepSpec)**. Code for training and testing draft models. One of the few places where DeepSeek publishes training code. *DeepSeek-AI, Jun 2026. Core. MIT.* `deepseek2026deepspec`
- **[Train a DSpark Drafter for Speculative Decoding (NeMo AutoModel documentation)](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding)**. A recipe for V4.1's own drafter, trained from scratch next to the frozen main network. Its confidence head differs from the released one, and NVIDIA says that stability at full size still has to be tested. *NVIDIA, 2026. Core. None stated; code Apache-2.0.* `nvidia2026dsparkrecipe`
- **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. The basic method: a small model drafts, the large model checks, and the results keep the same distribution. *Yaniv Leviathan et al., Nov 2022. Foundation. CC BY 4.0.* `leviathan2022speculative`
- **[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)**. Multi-token prediction, used in V3 and V4. V4.1 replaces it with DSpark. *Fabian Gloeckle et al., Apr 2024. Core. CC BY 4.0.* `gloeckle2024mtp`
- **[DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)**. A parallel drafter. The DSpark paper describes its own drafter as a minor change to this one. *Jian Chen et al., Feb 2026. Core. CC BY 4.0.* `chen2026dflash`
- **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**. Manages cache memory in pages, the design behind vLLM. *Woosuk Kwon et al., Sep 2023. Foundation. CC BY 4.0.* `kwon2023paged`
- **[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)**. Explains why prefill and decode run on separate machines. *Yinmin Zhong et al., Jan 2024. Foundation. CC BY-SA 4.0.* `zhong2024distserve`
- **[Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)**. A production service built around stored KV caches, for comparison with V4.1 §3.2.1. *Ruoyu Qin et al., Jun 2024. Core. arXiv licence.* `qin2024mooncake`
- **[DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](https://arxiv.org/abs/2602.21548)**. Loads stored caches through both prefill and decode machines to avoid a storage bottleneck. *Yongtong Wu et al., Feb 2026. Core. arXiv licence.* `wu2026dualpath`
- **[Inference Engineering](https://www.baseten.co/inference-engineering/)**. Introduction to serving models: hardware, software and optimisation techniques. *Philip Kiely, 2026. Foundation. None stated.* `kiely2026inference`

**Optional**

- **[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)**. The same idea as Leviathan et al., developed separately. Read one of the two. *Charlie Chen et al., Feb 2023. Foundation. CC BY 4.0.* `chen2023speculative`
- **[Serving DeepSeek-V4.1-Flash at Scale: vLLM Matches DeepInfer and Scales to GB300 NVL72](https://vllm.ai/blog/2026-10-23-deepseek-v41-flash-pd-wide-ep)**. Compares vLLM with DeepInfer when prefill and decode run separately on large systems. *Inferact and the vLLM Team, Oct 2026. Core. None stated.* `vllm2026pd`

### Foundations

Readers who already know machine learning can skip this section.

**Must read**

- **[Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)**. Builds a small GPT model step by step. Suits readers who can program but are new to machine learning. *Sebastian Raschka, Sep 2024. Foundation. Commercial book; code Apache-2.0.* `raschka2024llm`
- **[CS336: Language Modeling from Scratch (Spring 2026)](https://cs336.stanford.edu)**. A full course with assignments on basics, systems, scaling, data, and alignment with reasoning RL. Close to this book's own path. *Tatsunori Hashimoto and Percy Liang, 2026. Foundation. None stated.* `hashimoto2026cs336`
- **[Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/)**. Free textbook. Chapters 2 and 5 to 8 cover tokens, embeddings, neural networks, Transformers and post-training. *Dan Jurafsky and James H. Martin, Aug 2026. Foundation. None stated.* `jurafsky2026slp3`
- **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)**. The Transformer, the architecture everything else here modifies. *Ashish Vaswani et al., Jun 2017. Foundation. arXiv licence.* `vaswani2017attention`

**Supporting**

- **[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)**. Rotary position embedding. V4 applies it to only part of each attention head (§2.3.3). *Jianlin Su et al., Apr 2021. Foundation. CC BY-NC-ND 4.0.* `su2021rope`
- **[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)**. The normalisation layer used in V4.1's language model and vision encoder. *Biao Zhang and Rico Sennrich, Oct 2019. Foundation. arXiv licence.* `zhang2019rmsnorm`
- **[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)**. The gated activations that include SwiGLU, used in V4.1's experts and vision encoder. *Noam Shazeer, Feb 2020. Foundation. arXiv licence.* `shazeer2020glu`
- **[Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)**. Byte-pair encoding, the method behind DeepSeek's tokeniser and most others. *Rico Sennrich et al., Aug 2015. Foundation. CC BY 4.0.* `sennrich2015bpe`
- **[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)**. Video course that builds neural networks and a small GPT from nothing. *Andrej Karpathy, 2022. Foundation. None stated; code MIT.* `karpathy2022zero`
- **[Understanding Deep Learning](https://udlbook.github.io/udlbook/)**. Free textbook on deep learning fundamentals with clear figures. *Simon J. D. Prince, 2023. Foundation. CC BY-NC-ND 4.0.* `prince2023udl`
- **[Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch)**. Covers inference-time scaling, reinforcement learning with GRPO, and distillation, with code. *Sebastian Raschka, Jun 2026. Foundation. Commercial book; code Apache-2.0.* `raschka2026reasoning`
- **[Build a DeepSeek Model (From Scratch)](https://www.manning.com/books/build-a-deepseek-model-from-scratch)**. The nearest existing book. It covers MLA, experts, multi-token prediction, FP8, GRPO and distillation, but not what is new in V4 and V4.1. *Raj Abhijit Dandekar et al., Nov 2026. Core. Commercial book.* `dandekar2026deepseek`

**Optional**

- **[Mathematics for Machine Learning](https://mml-book.github.io)**. Free textbook for readers who need the linear algebra, calculus and probability first. *Marc Peter Deisenroth et al., Apr 2020. Foundation. Commercial book; free PDF.* `deisenroth2020mml`
- **[Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11)**. A text in the public domain. Chapter 3 counts its tokens to build the simplest possible language model. Chapter 4 watches attention heads read it, and chapter 1 uses its length as a measure. *Lewis Carroll, 1865. Foundation. Public domain in the USA.* `carroll1865alice`

### Independent analysis and Chinese-language sources

Use these to cross-check, not as the only evidence for a claim.

**Supporting**

- **[DeepSeek V4.1 Flash (model database entry)](https://epoch.ai/models/deepseek-v4-1-flash)**. Estimates training compute at 4.3×10²⁴ FLOP and lists the hardware as unknown. The estimate agrees with a [hand calculation](#training-steps-and-compute). *Epoch AI, 2026. Core. None stated.* `epoch2026v41`
- **[DeepSeek V4.1 Flash 1214: Intelligence, Performance and Price Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash)**. Artificial Analysis's own index of nine tests, v5.1. At maximum effort, 1214 scores 38 and takes 16.4 minutes per task. [October's 1017](https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017) scores 31 and takes 11.8. Read on 21 December. *Artificial Analysis, Dec 2026. Core. None stated.* `artificialanalysis2026v41flash1214`
- **[Bug Hunt Bench: 105 real bugs in two production repos, graded blind](https://github.com/phuryn/bug-hunt-bench)**. A coding test by one person, who publishes every run. At maximum effort, 1214 found 49.0 of 105 planted bugs on average (three runs), and 1017 found 42.7 (seven runs), both in DeepSeek Harness. The two programs with the bugs aren't public. Commit `24a4f04a6e08d4220d90500e23fb2738ad7870dd`. *Paweł Huryn, Dec 2026. Core. MIT.* `huryn2026bughunt`
- **[LiveBench 2.0](https://livebench.ai/)**. A weighted average of seven kinds of tasks, with one run for each kind. In the release of 16 December, 1214 scores 70.2 and 1017 scores 67.6. *LiveBench, Dec 2026. Core. None stated.* `livebench2026v41flash1214`
- **[DeepSeek V4.1 Flash 1214 Benchmarks and Cost](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214)**. Vals AI's own index gives 1214 61.46% ± 1.30, and [1017](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1017) 59.70% ± 1.11. It also ran [Terminal-Bench 4.1](https://www.vals.ai/benchmarks/terminal-bench-4-1), where its scores are far below DeepSeek's own. *Vals AI, Dec 2026. Core. CC BY 4.0.* `valsai2026v41flash1214`
- **[DeepSeek V4.1 Flash 1214: ARC-AGI Results](https://arcprize.org/results/deepseek-v4-1-flash-1214)**. Puzzles that are kept partly secret. At maximum effort, 1214 scores 95.5% on ARC-AGI-1 and 80.8% on ARC-AGI-2. On ARC-AGI-3 it scores 16.1% with an adapter for DeepSeek, and 1.2% with the standard program. [1017](https://arcprize.org/results/deepseek-v4-1-flash-1017) has a page too. *ARC Prize, Dec 2026. Core. None stated.* `arcprize2026v41flash1214`
- **[MathArena: DeepSeek-V4.1-Flash-1214 Results](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare)**. Maths problems made from each month's new research papers, so that no model can have seen them. 1214 scores 50.70% ± 7.89 on ArXivMath, in Claude Code. [1017](https://matharena.ai/models/deepseek_deepseek_v41_flash_1017_dsh) scores 35.34% ± 6.19, in DeepSeek Harness. *MathArena, Dec 2026. Core. None stated.* `matharena2026v41flash1214`
- **[DeepSWE](https://github.com/datacurve-ai/deep-swe)**. The benchmark behind DeepSeek's main coding score: 113 tasks from real open-source projects, with known solutions and automatic checks. *Datacurve, 2026. Core. Apache-2.0.* `datacurve2026deepswe`
- **[Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1)**. The announcement of a test with 89 tasks, solved by typing commands. It repairs 28 tasks of version 2.0, and shows how faults in a test move the scores. *Terminal-Bench Team, May 2026. Core. None stated.* `tbench2026tb21`
- **[MathArena Apex: Unconquered Final-Answer Problems](https://matharena.ai/apex/)**. The 12 very hard maths problems on which V4.1 gains the most from more effort. *Jasper Dekoninck et al., Aug 2025. Core. None stated.* `dekoninck2025apex`
- **[DeepSeek V4.1 Flash (LLM Architecture Gallery)](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash/)**. An independent summary of the architecture, for checking the book's own diagrams. *Sebastian Raschka, 2026. Core. None stated.* `raschka2026gallery`

**Optional**

- **[From MHA, MQA, GQA to MLA: the tug-of-war between cache and performance](https://kexue.fm/archives/10091)**. Walks from standard attention to MLA one step at a time, a good teaching order. [Machine translation](https://rohin-garg.github.io/kexue-en/translations/translation_10091.html). In Chinese. *Jianlin Su, May 2024. Core. None stated.* **To check:** Read in machine translation only; the original site blocks automated visits. `su2024mla`
- **[An appreciation of the Muon optimizer: from vectors to matrices](https://kexue.fm/archives/10592)**. Explains Muon through matrix norms and shows where the Newton-Schulz step comes from. [Machine translation](https://rohin-garg.github.io/kexue-en/translations/translation_10592.html). In Chinese. *Jianlin Su, Dec 2024. Core. None stated.* **To check:** Read in machine translation only; the original site blocks automated visits. `su2024muon`
- **[MoE tour, part 3: a different approach to allocation](https://kexue.fm/archives/10757)**. Derives DeepSeek's loss-free expert balancing, a step the original paper skips. [Machine translation](https://rohin-garg.github.io/kexue-en/translations/translation_10757.html). In Chinese. *Jianlin Su, Mar 2025. Core. None stated.* **To check:** Read in machine translation only; the original site blocks automated visits. `su2025moe`
- **[DeepSeek V4.1 Flash inference system (Zhihu post)](https://zhuanlan.zhihu.com/p/2095560295930508953)**. DeepSeek's own description of the V4.1 inference system, linked from its deployment Q&A. In Chinese. *DeepSeek-AI, 2026. Core. None stated.* **To check:** The site blocks automated visits, so this page hasn't been opened. The title is a description, not the real one. `deepseek2026zhihu`
- **[DeepSeek V4.1 Flash report, taken apart and tested: cutting the KV cache by three quarters, and three problems left open](https://zhuanlan.zhihu.com/p/2081390789737957346)**. A critical reading, judging by its title. In Chinese. *Zhihu author, name to check, 2026. Core. None stated.* **To check:** The site blocks automated visits, so this page hasn't been opened. The title comes from a search result. `zhihu2026teardown`
- **[Reading the DeepSeek-V4.1-Flash report: architecture, training, post-training RL and infrastructure](https://zhuanlan.zhihu.com/p/2081473793592128921)**. A section-by-section explanation, judging by its title. In Chinese. *Zhihu author, name to check, 2026. Core. None stated.* **To check:** The site blocks automated visits, so this page hasn't been opened. The title comes from a search result. `zhihu2026reading`

## Where to look for new sources

1214 came out on 14 December 2026, so more will appear.

| Where | What to look for |
|---|---|
| DeepSeek's [changelog](https://api-docs.deepseek.com/updates/) | New releases, and any detail on how 1214 was trained |
| DeepSeek on [Hugging Face](https://huggingface.co/deepseek-ai) | Model cards, code and, if released, base weights for V4.1 |
| DeepSeek on [GitHub](https://github.com/deepseek-ai) | Kernels, inference code and tools |
| [arXiv, DeepSeek-AI as author](https://arxiv.org/search/?query=DeepSeek-AI&searchtype=author) | A revised V4.1 report, or papers on single parts of the model |
| [Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224) | Progress on open training code |
| [vLLM](https://vllm.ai/blog) and [LMSYS](https://www.lmsys.org/blog/) blogs | Engineering explanations with measurements |
| [Epoch AI](https://epoch.ai/models) | Independent compute estimates and test results |

## Known gaps

None of this is public. In the book, mark anything that fills a gap as an estimate or a comparison. [Appendix E](../appendices/E-what-is-not-public.md) goes through the gaps in more detail.

| Not public | What is known | What to use instead |
|---|---|---|
| How 1214 was trained | The model card, changelog and announcement give results only. The [October announcement](https://api-docs.deepseek.com/news/news261017/) mentions reinforcement learning that uses the model's own feedback. The weights show that December's training went on from October's ([chapter 30](../chapters/30-what-changed-in-1214.md#how-far-the-weights-moved)). | §5 of the [V4.1 report](https://arxiv.org/abs/2609.19969) as the base |
| Data sources and mix | 45 trillion tokens, with 7 text-only tokens for each multimodal one. Common Crawl is the only source named (V4.1 §4.1). | [FineWeb](https://arxiv.org/abs/2406.17557) and [Olmo 3](https://arxiv.org/abs/2512.13961) as public examples |
| How the vision encoder was trained | Its two stages before the main run, with their data in round numbers and their picture sizes (V4.1 §4.2.2), and when it's unfrozen (§2.5). Not the text side of the first stage, the 4-billion-parameter language model of the second, the encoder's optimiser or its learning rates. The report doesn't mention [V4-Flash-Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp), which has the same encoder design. | [SigLIP](https://arxiv.org/abs/2303.15343), which publishes the settings of its own training |
| Tasks used to train agents | The approach, not the tasks (V4.1 §5.1.1) | [GLM-5](https://arxiv.org/abs/2602.15763), as a comparable report |
| Reinforcement learning settings | Mostly formulas without values (V4.1 §5 and Appendix C) | [DAPO](https://arxiv.org/abs/2503.14476), which publishes its settings |
| Amount of hardware, time and cost | One sentence in the [changelog](https://api-docs.deepseek.com/updates/) names NVIDIA and Ascend 950DT. | [Epoch AI's estimate](https://epoch.ai/models/deepseek-v4-1-flash) for compute, and [DeepSeek-V3](https://arxiv.org/abs/2412.19437) for an older model's GPU hours |
| Training software | Kernels and inference code are public. The only recent training code is for draft models ([DeepSpec](https://github.com/deepseek-ai/DeepSpec)). | [Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224) for text, without FP4 training, vision or DSpark, and [NVIDIA's recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) for the drafter |
| V4.1 base weights | None listed on Hugging Face | [V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) |
| Reasons for some settings | `inference/model.py` and `inference/engram.py` show what these settings do, but DeepSeek doesn't say why it chose their values: `routed_scaling_factor` (1.5), `dspark_n_routed_experts` (128), `dspark_num_experts_per_tok` (3), `weight_block_size` (32×32, where V4 used 128×128), `hc_mult` (4), `engram_vocab_size` (16,000,000) and `engram_max_ngram_size` (4). A comment in `inference/model.py` explains why `compress_rope_theta` exists, but not why it's 160,000. The V4.1 report also doesn't mention that the code drops V4's normalisation of each head's query (V4 §2.3.3), or that `rms_norm_eps` fell from V4's 10⁻⁶ to 10⁻²⁰. Engram's gate takes a signed square root that the Engram paper's formula leaves out, and no reason is given. | Describe what the code does and say the reason isn't public |
| Cost of bounded replay | DeepSeek calls the loss in quality negligible but gives no figures (V4.1 §3.2.2). | The tests in [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) and [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), which found no meaningful difference |
| Parts of the serving system | [DeepInfer](https://github.com/deepseek-ai/DeepInfer) leaves out the KV cache store, the split between reading and writing, and the balancing of requests between GPUs. | The [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md), which describes how DeepSeek runs them |

Outside tests of 1214 are no longer a gap. By 21 December 2026, six testers had measured both 1214 and 1017: [Artificial Analysis](https://artificialanalysis.ai/models/deepseek-v4-1-flash), [Bug Hunt Bench](https://github.com/phuryn/bug-hunt-bench), [LiveBench 2.0](https://livebench.ai/), [Vals AI](https://www.vals.ai/models/deepseek_deepseek-v4.1-flash-1214), [ARC Prize](https://arcprize.org/results/deepseek-v4-1-flash-1214) and [MathArena](https://matharena.ai/models/deepseek_deepseek_v41_flash_1214_claude_cloudflare). [Appendix F](../appendices/F-outside-evaluations.md) lists every test that both versions took.

## Which source explains what

Must-read sources are in **bold**. V3, V4 and V4.1 stand for those reports, followed by the section number.

### The V4.1 report, section by section

| Section | Read with it |
|---|---|
| 2.1.1 Multimodal architecture | **[ViT](https://arxiv.org/abs/2010.11929)**, **[loss-free balancing](https://arxiv.org/abs/2408.15664)**, [RoPE for vision](https://arxiv.org/abs/2403.13298), [RMSNorm](https://arxiv.org/abs/1910.07467), [gated activations](https://arxiv.org/abs/2002.05202) |
| 2.2 Causal Encoder-Decoder | **[YOCO](https://arxiv.org/abs/2405.05254)**, [PowerAttention](https://arxiv.org/abs/2503.03588) |
| 2.3.1 Cross-layer reuse | **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)**, **[Cross-Layer Attention](https://arxiv.org/abs/2405.12981)**, [IndexCache](https://arxiv.org/abs/2603.12201), [YOIO](https://arxiv.org/abs/2606.06467), [HySparse](https://arxiv.org/abs/2602.03560) |
| 2.3.2 Hierarchical Sparse Indexer | **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)**, [HISA](https://arxiv.org/abs/2603.28458) |
| 2.4.1 Single-Pass mHC | **[mHC](https://arxiv.org/abs/2512.24880)**, [Hyper-Connections](https://arxiv.org/abs/2409.19606), [Sinkhorn and Knopp](https://doi.org/10.2140/pjm.1967.21.343) |
| 2.4.2 Engram | **[Engram](https://arxiv.org/abs/2601.07372)**, [Engram code](https://github.com/deepseek-ai/Engram) |
| 2.4.3 DSpark | **[DSpark](https://arxiv.org/abs/2607.05147)**, [DFlash](https://arxiv.org/abs/2602.06036), [multi-token prediction](https://arxiv.org/abs/2404.19737), [NVIDIA's drafter recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) |
| 2.4.4 FP4 cache | **[microscaling formats](https://arxiv.org/abs/2310.10537)**, [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/), [quantisation-aware training](https://arxiv.org/abs/1712.05877) |
| 2.5 Optimisation | **[Muon](https://kellerjordan.github.io/posts/muon/)**, **[Muon at scale](https://arxiv.org/abs/2502.16982)**, [SinkGD](https://arxiv.org/abs/2502.06742), [Why Transformers Need Adam](https://arxiv.org/abs/2402.16788), [AdamW](https://arxiv.org/abs/1711.05101), [Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers) |
| 3.1.1 Multimodal training | **[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)**, [DistTrain](https://arxiv.org/abs/2408.04275), [Kimi K2.5](https://arxiv.org/abs/2602.02276), [LongCat-Flash-Omni](https://arxiv.org/abs/2511.00279) |
| 3.1.2 Training with shared attention | **V4 §3.4.3**, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)** |
| 3.1.3 Engram training | **[Engram](https://arxiv.org/abs/2601.07372)**, **[Megatron-LM's V4.1 branch](https://github.com/NVIDIA/Megatron-LM/pull/7224)** |
| 3.2 Inference kernels | **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepSelect](https://github.com/deepseek-ai/DeepSelect) |
| 3.2.1 Stored KV cache | **[deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**, **V4 §3.5**, [3FS](https://github.com/deepseek-ai/3FS), [Mooncake](https://arxiv.org/abs/2407.00079), [DualPath](https://arxiv.org/abs/2602.21548) |
| 3.2.2 Bounded replay | **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)**, [PowerAttention](https://arxiv.org/abs/2503.03588), [vLLM's V4.1 post](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash), [LMSYS's V4.1 post](https://www.lmsys.org/blog/2026-09-10-deepseek-v41) |
| 4.1 Data | **[FineWeb](https://arxiv.org/abs/2406.17557)**, **[Olmo 3](https://arxiv.org/abs/2512.13961)**, [Fewer Truncations](https://arxiv.org/abs/2404.10830), [SmolVLM](https://arxiv.org/abs/2504.05299), [OBELICS](https://arxiv.org/abs/2306.16527); also a [known gap](#known-gaps) |
| 4.2.1 Model setup | `config.json` in the **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, **V4 §4.2.1**, [gpt-oss](https://arxiv.org/abs/2508.10925) |
| 4.2.2 Training setup | **[SigLIP](https://arxiv.org/abs/2303.15343)**, **[Chinchilla](https://arxiv.org/abs/2203.15556)**, [large-batch training](https://arxiv.org/abs/1812.06162); also a [known gap](#known-gaps) |
| 4.3, 5.3 and Appendix B, evaluation | Model card in the **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**, `evaluation/README.md` in the [September repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) |
| 5.1.1 Task synthesis | [GLM-5](https://arxiv.org/abs/2602.15763); also a [known gap](#known-gaps) |
| 5.1.2 Reinforcement learning | **[GRPO](https://arxiv.org/abs/2402.03300)**, **[DeepSeek-R1](https://arxiv.org/abs/2501.12948)**, **V4 §5.1.1** |
| 5.1.3 DSec | **V4 §5.2.5**, [DSec](https://arxiv.org/abs/2609.22978) |
| 5.1.4 and Appendix C, reasoning effort | **V4 §5.1.1**; also a [known gap](#known-gaps) |
| 5.2.1 to 5.2.3 Asynchronous training | **V4 §5.2.3 and §5.2.4**, [AReaL](https://arxiv.org/abs/2505.24298), [Stabilizing RL](https://arxiv.org/abs/2512.01374), [GLM-5](https://arxiv.org/abs/2602.15763) |
| 5.2.4 On-policy distillation | **[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation)**, **V4 §5.1.2 and §5.2.2**, [MiniLLM](https://arxiv.org/abs/2306.08543) |

### `config.json`, field by field

| Fields | Explained in |
|---|---|
| `architectures`, `model_type`, `dtype`, `transformers_version`, `bos_token_id`, `eos_token_id`, `pad_token_id`, `image_token_id` | Names and token numbers. See `encoding/README.md` in the **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**. |
| `quant_method`, `activation_scheme`, `scale_fmt`, `expert_dtype` | V3 §3.3 and V4 §5.2.1, with **[microscaling formats](https://arxiv.org/abs/2310.10537)** and [FP8 formats](https://arxiv.org/abs/2209.05433) |
| `vocab_size`, `hidden_size`, `num_hidden_layers`, `moe_intermediate_size`, `num_attention_heads`, `head_dim` | V4.1 §4.2.1 |
| `num_key_value_heads`, `q_lora_rank`, `o_lora_rank`, `o_groups` | V4 §2.3.1 and V4.1 §4.2.1, with [multi-query attention](https://arxiv.org/abs/1911.02150) |
| `qk_rope_head_dim`, `rope_theta`, `rope_scaling`, `max_position_embeddings` | V4 §2.3.3, with [rotary embeddings](https://arxiv.org/abs/2104.09864) and [YaRN](https://arxiv.org/abs/2309.00071) |
| `hidden_act`, `swiglu_limit`, `rms_norm_eps` | V4 §4.2.3 and V4.1 §4.2.1, with [gated activations](https://arxiv.org/abs/2002.05202), [gpt-oss](https://arxiv.org/abs/2508.10925) and [RMSNorm](https://arxiv.org/abs/1910.07467) |
| `attention_bias`, `attention_dropout`, `initializer_range`, `use_cache`, `tie_word_embeddings` | Standard settings, not specific to this model. **[Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)** covers most of them. |
| `n_routed_experts`, `n_shared_experts`, `num_experts_per_tok`, `topk_method`, `norm_topk_prob` | V4.1 §4.2.1, with **[DeepSeekMoE](https://arxiv.org/abs/2401.06066)** and **[loss-free balancing](https://arxiv.org/abs/2408.15664)** |
| `scoring_func` | V4 §2.1 |
| `sliding_window`, `compress_ratios` | V4.1 §2.2 and §4.2.1, with [Mistral 7B](https://arxiv.org/abs/2310.06825) |
| `kv_source_layer_ids`, `index_source_layer_ids` | V4.1 §2.3.1 |
| `index_n_heads`, `index_head_dim`, `index_topk` | V4.1 §4.2.1, with **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)** |
| `candidate_source_layer_id`, `candidate_topk_blocks`, `candidate_block_size` | V4.1 §2.3.2, with [HISA](https://arxiv.org/abs/2603.28458) |
| `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` | V4.1 §2.4.1 and §4.2.1, with **[mHC](https://arxiv.org/abs/2512.24880)** |
| `engram_layer_ids`, `engram_num_embeddings`, `engram_max_ngram_size`, `engram_vocab_size`, `engram_n_heads`, `engram_head_dim`, `engram_pad_token_id`, `engram_compressed_vocab_size` | V4.1 §2.4.2 and `inference/engram.py`, with **[Engram](https://arxiv.org/abs/2601.07372)** |
| `num_nextn_predict_layers`, `dspark_block_size`, `dspark_noise_token_id`, `dspark_target_layer_ids`, `dspark_markov_rank` | V4.1 §2.4.3, with **[DSpark](https://arxiv.org/abs/2607.05147)** |
| In `vision_config`: `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `intermediate_size`, `patch_size`, `rope_theta`, `downsample_ratio`, `max_image_tokens`, `min_pixels`, `max_wh_ratio` | V4.1 §2.1.1, §4.2.1 and §4.2.2 and `inference/vision.py`, with **[ViT](https://arxiv.org/abs/2010.11929)** and [RoPE for vision](https://arxiv.org/abs/2403.13298) |
| `weight_block_size`, `compress_rope_theta`, `routed_scaling_factor`, `dspark_n_routed_experts`, `dspark_num_experts_per_tok` | `inference/model.py` in the **[1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** shows what each one does. The reasons for the values aren't public: see [Known gaps](#known-gaps). |

## Worked numbers

The headline numbers can mostly be rebuilt from `config.json`, so the book can show where they come from.

### 890 bytes of cache per token

V4.1 says it stores about 890 bytes of global KV cache for each token. A cache entry has two parts:

| Part | Values, at 4 bits each | Scales, at 1 byte each | Size |
|---|---|---|---|
| Keys and values | 512 values = 256 bytes | One per 16 values = 32 bytes | 288 bytes |
| Indexer key | 128 values = 64 bytes | One per 32 values = 4 bytes | 68 bytes |
| **One entry** | | | **356 bytes** |

Only four layers store entries: 2, 8, 14 and 20. The first three store one entry for every two tokens, and layer 20 stores one for every token. That gives 3 × 356 ÷ 2 + 356 = **890 bytes**.

### 763 billion parameters

Hugging Face shows 763B parameters, while the report gives 552B plus 196B. Most of the difference is in DSpark, the part that drafts tokens ahead.

| Part | Working | Parameters |
|---|---|---|
| Main network | From the report | 552B |
| Engram tables | (384,006,168 + 384,016,682) × 256 | 196.6B |
| DSpark experts | 3 layers × 128 experts × 35.4M | 13.6B |
| **Sum** | | **762.2B** |

One expert has 3 × 5,120 × 2,304 = 35.4 million parameters. The last 1B is smaller parts that this sum doesn't itemise, such as the vision encoder.

### Training steps and compute

- **Steps:** 45 trillion tokens ÷ 100.6 million tokens per batch ≈ 447,000.
- **Compute:** 45 trillion tokens × 16 billion active parameters × 6 ≈ 4.3 × 10²⁴ operations, which matches [Epoch AI's estimate](https://epoch.ai/models/deepseek-v4-1-flash). The 6 is the usual rule of thumb: 2 operations per parameter for the forward pass and 4 for the backward pass.

## What was left out

The V4.1 report cites 99 works. The 52 that explain how something works are all here; one of them, Engram, is cited twice. The other 47 are 41 benchmarks and 6 agent tools, which the book only needs to name. The report's own reference list has their details.

Of the 180 entries, 174 stand in the source table of a chapter or an appendix. The other six are background reading: the [OCP specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), [Raschka's architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-1-flash/), [DeepSeek's September announcement](https://api-docs.deepseek.com/news/news260910/), and three Chinese articles marked **To check**.
