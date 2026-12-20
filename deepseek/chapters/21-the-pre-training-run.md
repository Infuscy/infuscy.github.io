# 21. The pre-training run

*Part IV, Pre-training. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

[Chapter 20](20-splitting-the-model-across-gpus.md) ended with one training step: DeepSeek-V4.1-Flash takes a batch of 100.6 million tokens, passes each through its layers, sums the gradients across the GPUs that hold its parts, and moves every weight a little. This chapter follows that step for the whole run. From the report's few numbers it rebuilds the calendar of 45 trillion tokens: the step count, the learning-rate phases, the switch from 64K to a million, and the encoder's freeze. It then turns to what can go wrong in a run of this length, using V4's account of loss spikes, and ends with how the base model is judged before post-training.

**New to this?** Read from the top. [Chapter 2](02-networks-that-learn.md) explains weights, gradients and learning rates, [chapter 3](03-predicting-the-next-token.md) explains tokens, and [chapter 6](06-training-on-many-machines.md) explains why runs are scheduled in phases. The chapter recalls each term where it's first needed.

**Already know how a large training run is scheduled?** Start at [What can go wrong: the V4 record](#what-can-go-wrong-the-v4-record), or at [the blueprint page](#the-blueprint-page). The first shows what a loss spike is and V4's two remedies; the second collects the settings and arithmetic.

## The problem

Suppose a team has to plan a cluster for DeepSeek-V4.1-Flash from the V4.1 report alone. The report gives the batch, a learning-rate schedule written in tokens and two sequence lengths in a few paragraphs, and the encoder freeze in its optimisation section ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). It says nothing about the GPUs, the days or the cost. Turning its numbers into a calendar takes arithmetic, and three parts of the plan are harder than they look.

- **The milestones are in tokens, not steps.** The report places learning-rate decay at 28 trillion tokens, the switch to million-token sequences at 34 trillion and the end at 45 trillion. Every change happens at a step boundary. With a fixed batch of 100.6 million tokens each point is a division; the 2,000-step warm-up is the reverse, a step count turned into tokens to know where it ends.
- **A batch of tokens has a shape.** 100.6 million tokens is about 1,535 sequences of 64K, or about 96 sequences of a million. The token count stays constant; the number of sequences falls by 16, and with it the shape of the work on each GPU ([chapter 20](20-splitting-the-model-across-gpus.md)). The report states neither count.
- **The run has to survive, and the report gives no loss curve.** V4's report describes loss spikes that kept returning, ties them to outliers in the expert layers and reports two remedies ([V4 report, §4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)). V4.1 says in one clause that its run had "no instability" ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). There is no loss curve or spike count for either model, so the reader has to know exactly what each statement does and does not cover.

## How it works

Figure 21.1 draws the main run on one line: the learning rate above, the sequence lengths and vision encoder below.

### The whole run on one line

The main run lasts for 45 trillion tokens at a fixed batch of 100.6 million tokens a step ([V4.1 report, §4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). That is about 447,316 steps (calculated). Over them, the learning rate rises over 2,000 steps to 2.6 × 10⁻⁴, holds there until 28 trillion tokens, falls along a cosine to 2.6 × 10⁻⁵ at 40 trillion, and stays at that value to the end. The sequences are 64K from the first step and 1M from 34 trillion tokens on. The vision encoder's blocks are frozen until the learning rate starts to fall, at 28 trillion tokens, and train at a smaller rate after that; its final normalisation layer and the projector that turns its features into image tokens train throughout ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

![Figure 21.1. The main pre-training run of DeepSeek-V4.1-Flash on one horizontal token axis from 0 to 45 trillion tokens, with the learning rate above to scale. The curve starts at the end of the 2,000-step warm-up, at 0.2012 trillion tokens; the starting rate is not reported. It holds at 2.6 × 10⁻⁴ to 28 trillion tokens, falls along a cosine to 2.6 × 10⁻⁵ at 40 trillion, and stays there to 45 trillion. Dashed lines mark 28, 34 and 40 trillion; a dot at 34 trillion, halfway through the decay, is labelled 1.43 × 10⁻⁴. Below, three lanes share the axis. The sequence lane shows 64K, 1,535 sequences a step, to 34 trillion tokens in light blue, then 1M, 96 a step, in pale orange. The encoder-blocks lane shows the 32 blocks frozen in grey to 28 trillion, then training in light blue at a smaller rate. The thin green lane shows the final normalisation layer and vision-language projector training throughout. Notes give the shares: 0.45% warm-up, 62.2% frozen, 75.6% at 64K and 24.4% at 1M. An inset not to scale shows the encoder's earlier stages: contrastive SigLIP training on about 47 billion image-text pairs at up to 224 × 224 pixels, then autoregressive training of a 4-billion-parameter mixture-of-experts language model on 236 billion tokens at 544 × 544 to 1,344 × 1,344 pixels, after which that model is discarded. The drawing shows the reported schedule, not a measured loss curve.](figures/21-1-timeline.svg)

*Figure 21.1. The whole run on one timeline: the learning rate, the sequence lengths and the vision encoder.*

The shares marked in the figure are 0.45% for the warm-up, 62.2% with the encoder blocks frozen, 75.6% at 64K and 24.4% at 1M (calculated). The report gives no dates: without the hardware and its throughput, a step count gives neither duration nor cost, and neither is disclosed.

Before step 1 come trials that the report only gestures at. Its data section says a "scaling ladder over model parameters and training data" guided the large runs ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)), without giving sizes, token counts or outcomes. The practice is standard: the Smol Training Playbook (2025) describes small ablations settling architecture and data-mix choices before a main run, and warns that small-scale results may not carry over ([Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)). V4.1's trials are not public.

### A fixed batch of 100.6 million tokens

Every step of V4.1's run processes 100.6 million tokens ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). That is the **batch**, the set of tokens whose gradients are averaged before one optimiser step ([chapter 18](18-optimisers.md)). Keeping it fixed turns tokens into steps by one division: 45 trillion ÷ 100.6 million = 447,316.1, about 447,316 steps (calculated). The same division places the milestones: 28 trillion at about step 278,330, 34 trillion at 337,972 and 40 trillion at 397,614 (calculated).

The report's figures are rounded. Read as exact, 278,330 steps see 27.999998T tokens, two million short of 28T, so the next full step crosses it; at 45T the gap is 10.4 million tokens after 447,316 steps, so a last full step would be the 447,317th. The report gives no step numbers. That is fine for the shape of the schedule, but matters when lining up a training log with the paper's token milestones.

V4 did not fix its batch. Its Flash model raised the batch from a small size to 75.5 million tokens and kept it there for most of a 32-trillion-token run; its Pro model raised it to 94.4 million for 33 trillion tokens ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). Meta's Llama 3 405B run raised its batch from 4 million to 8 million tokens after 252 million tokens, and to 16 million after 2.87 trillion, over 15.6 trillion tokens ([Llama 3, §1](https://arxiv.org/html/2407.21783v3#S1), [§3.4.1](https://arxiv.org/html/2407.21783v3#S3.SS4.SSS1)). A large batch uses parallel hardware well, but beyond a size measured by the **gradient noise scale** it buys little extra progress per token; that scale grows as training proceeds, so a growing batch can pay off ([An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)). V4.1 holds 100.6 million throughout and gives no reason; whether the size came from the scaling ladder isn't stated.

### The batch's shape: sequences, not just tokens

A fixed token batch takes different shapes as the sequence length changes. At 64K one sequence is 65,536 tokens, so a batch holds 100.6 million ÷ 65,536 = 1,535.03 sequences, about 1,535. At 1M one sequence is 1,048,576 tokens, and a batch holds 95.94, about 96 (calculated). Figure 21.2 draws the two batches and one sequence of each length to the same scale.

![Figure 21.2. One batch of 100.6 million tokens drawn at two sequence lengths, with bars to scale. At the top, two bars of equal length stand for the same batch: the light blue one holds about 1,535 sequences of 64K (100.6 million ÷ 65,536 = 1,535.03), the pale orange one about 96 sequences of 1M (100.6 million ÷ 1,048,576 = 95.94; 1M is 16 times 64K). In the middle, a 1M sequence of 1,048,576 tokens is drawn 16 times as long as a 64K sequence of 65,536 tokens. At the bottom, the run is split at 34 trillion tokens: 64K from 0 to 34 trillion (75.6%, 337,972 steps) in light blue, then 1M to 45 trillion (24.4%, 109,344 steps) in pale orange. A footer gives the nearest whole batches: 1,535 × 65,536 = 100,597,760 tokens, 2,240 short of 100.6 million, and 96 × 1,048,576 = 100,663,296, 63,296 over.](figures/21-2-batch-geometry.svg)

*Figure 21.2. One batch of 100.6 million tokens as about 1,535 sequences of 64K, or 96 of 1M.*

| Stage | Working for the steps | Length | Sequences a batch | Steps | Share of the run |
|---|---|---|---|---|---|
| First | 34T ÷ 100.6M | 64K | 1,535.03 | 337,972 | 75.6% |
| Last | 11T ÷ 100.6M | 1M | 95.94 | 109,344 | 24.4% |
| **In all** | 45T ÷ 100.6M | | | **447,316** | **100%** |

*Calculated from the fixed batch of 100.6 million tokens and the switch at 34 trillion tokens. Steps and shares are rounded; the sequence counts are 100.6M ÷ 65,536 and 100.6M ÷ 1,048,576.*

Neither whole count fits exactly: 1,535 sequences of 64K hold 100,597,760 tokens, 2,240 short of 100.6 million, and 96 sequences of 1M hold 100,663,296, 63,296 more. The report fixes the token batch, not the number of sequences; it doesn't say how a dataloader fills so small a remainder.

The tokens a step sees stay the same; the number of documents or images in it does not. With 16 times longer sequences, a step carries 16 times fewer of them. On a fixed number of GPUs a 1M-token sequence spreads over more devices: [chapter 20](20-splitting-the-model-across-gpus.md) calculates 16 times as many GPUs per sequence if tokens per GPU stay fixed. The arithmetic per token also grows, as the indexers score more entries; the hierarchical pool bounds the four later indexers ([chapter 16](16-the-whole-model.md)).

### The learning rate and its four phases

The learning rate is the factor that scales each optimiser step, so its schedule is the run's throttle ([chapter 18](18-optimisers.md)). V4.1's schedule has four phases ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

- **A linear warm-up.** For the first 2,000 steps the rate is raised linearly, ending at 2.6 × 10⁻⁴. At 100.6 million tokens a step that is 201.2 billion tokens, 0.447% of 45 trillion (calculated). The report doesn't give the starting rate.
- **A long hold.** The rate stays at 2.6 × 10⁻⁴ until 28 trillion tokens have been seen, at about step 278,330. The plateau covers 27.8 trillion tokens, 61.8% of the run (calculated).
- **A cosine decay.** From 28 trillion tokens the rate falls along a cosine to 2.6 × 10⁻⁵ at 40 trillion, a factor of 10 over 119,284 steps and 12 trillion tokens, 26.7% of the run (calculated).
- **A floor.** From 40 trillion to 45 trillion tokens the rate stays at 2.6 × 10⁻⁵. That is 5 trillion tokens, 49,702 steps and 11.1% of the run (calculated).

The switch to 1M tokens falls at 34 trillion, exactly halfway through the 12-trillion-token decay. Under the usual cosine interpolation the rate at the midpoint is the mean of the endpoints, (2.6 × 10⁻⁴ + 2.6 × 10⁻⁵) ÷ 2 = 1.43 × 10⁻⁴ (calculated). The report calls the schedule cosine and gives no formula.

Engram's tables have their learning rate scaled by 5 times the base rate ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2); [chapter 18](18-optimisers.md)); the vision encoder, once unfrozen, uses a smaller rate that isn't given ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). The floor departs from V4, whose report says only that the rate was decayed to a tenth "near the end" ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)); V4.1 spends the last 11% of the run at its lowest rate. Why the decay starts at 28 trillion, and what the floor buys, isn't explained.

### 64K from the first step, a million from 34T

V4.1 changes sequence length once. It trains from the start at 64K tokens and extends to 1M at 34 trillion ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). Both lengths are powers of two: 65,536 and 1,048,576 tokens. The 1M stretch is the last 11 trillion tokens, 24.4% of the run and about 109,344 steps (calculated). It begins exactly as the cosine decay passes its halfway point.

The report describes no change to the batch, the optimiser or the data mix at the switch. It says only that samples were jointly prefetched and assigned for "pre-training and context extension", so that they overlap little ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). It doesn't say whether context extension is a separate job, how the longest documents were selected or whether the switch was staged, and it describes no extra indexer warm-up. Documents are packed into sequences and a sample-level mask keeps a token from attending to another document ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [chapter 17](17-data.md)).

This is the largest departure from V4's schedule. V4 began with dense attention for its first 1 trillion tokens, then introduced sparse attention at 64K after a short stage to warm up the lightning indexer; its sequence length rose from 4K through 16K and 64K to 1M ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). V4.1 has sparse attention from step 1 at 64K, "without any dense attention warmup stages" ([§1](https://arxiv.org/html/2609.19969v1#S1)). The indexer and sparse selection are part of the model from random initialisation; there is no dense model to convert ([chapter 8](08-fewer-entries.md)).

### The vision encoder before and during the run

Pictures enter V4.1 from the first step ([§2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)); the corpus holds 7 tokens of text alone for every token of mixed data ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1)). The encoder that turns a picture into vectors was trained on its own first. DeepSeek reports two stages ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). A **contrastive** stage trains DeepSeek-ViT with SigLIP's sigmoid loss on about 47 billion image-text pairs from alt text, with pictures at most 224 × 224 pixels. An **autoregressive** stage joins it to a 4-billion-parameter mixture-of-experts language model and trains on 236 billion tokens of captions, alt text, charts and text read from images, at 544 × 544 to 1,344 × 1,344 pixels. The small language model is then discarded, and only the encoder goes on to the main run ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [chapter 15](15-images.md)).

Their 47 billion pairs and 236 billion tokens are not part of the 45-trillion-token main run, and neither is included in the 4.32 × 10²⁴ operations of [the reader's check](#the-readers-check).

In the main run, the encoder's 32 blocks are frozen until the learning-rate decay begins at 28 trillion tokens. Its final normalisation layer and the vision-language projector remain trainable from the start, so the language model learns to read vectors from a fixed encoder through a moving projection ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [chapter 15](15-images.md)). At the onset of decay, DeepSeek unfreezes the encoder and optimises it jointly with the language model at a smaller learning rate ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). It gives neither that rate nor the optimiser, and no reason for the timing. The frozen stretch is 28 trillion tokens, 62.2% of the run and about 278,330 steps; the encoder then trains for 17 trillion tokens and about 168,986 steps (calculated). Figure 21.1 marks all three points: the stages before step 1, the projector and final norm moving alone to 28 trillion, and the whole encoder joining for the last 17 trillion.

### 45T against the size of the model

A token count alone says little about a run. Relative to the model, 45 trillion tokens is 81.5 per backbone parameter of 552 billion, or 59.0 if the 763.2 billion in the released files is the denominator (calculated, [chapter 16](16-the-whole-model.md)). Relative to what a token uses, it is 2,812.5 tokens per active parameter at the 16 billion of decode, or 5,625 at the 8 billion of prefill (calculated).

Chinchilla's 70-billion-parameter model was trained on 1.4 trillion tokens, 20 for each parameter, and the paper finds for dense Transformers that model size and training tokens should grow together ([Chinchilla, Table 1](https://arxiv.org/html/2203.15556v1#S1.T1), [§3.4](https://arxiv.org/html/2203.15556v1#S3.SS4)). At 20 tokens per parameter, V4.1's 552-billion backbone would take 11.04 trillion tokens; 45 trillion is 4.1 times as many (calculated). For 16 billion active parameters the rule would suggest 0.32 trillion. Neither is a verdict: Chinchilla's fit covered dense Transformers of 70 million to 16 billion parameters, and V4.1 is sparse, multimodal and built for long context ([chapter 6](06-training-on-many-machines.md)).

Two caveats remain. 45 trillion is the number of tokens processed, not necessarily distinct tokens: the data section gives an epoch rule for the two configurations (use the larger count) but gives neither count nor how large either corpus is ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1), [chapter 17](17-data.md)). And it includes multimodal tokens; the only split is 7 to 1, and whether that ratio held in every phase isn't stated.

### What can go wrong: the V4 record

Long pre-training runs do not always stay on their curve. A **loss spike** is a sudden rise in training loss, at which a step moves the weights far from their path. The usual first response is a **rollback**: discard the last steps, reload an earlier checkpoint and resume. V4's report says rollbacks could temporarily restore the training state, but were inadequate as a long-term remedy because they didn't stop the spikes returning ([V4 report, §4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)).

V4's authors report that the spikes were "consistently tied to outliers in the MoE layers" and that routing itself appeared to make the outliers worse ([§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)). An **outlier** is a value far larger than its neighbours. The report offers two remedies and says a full understanding of why they work remains open. Figure 21.3 draws the claims and the remedies.

![Figure 21.3. A schematic of what the two reports say about stability, with no measured loss values and no mathematical scale. Top left, a light blue panel headed "V4.1: the claim" quotes "45T tokens of multimodal data with no instability" and says that no loss curve, loss values, spike count, detection threshold or restart is published. Top right, a pale orange panel headed "V4: the instability described" says spikes were tied to outliers in the MoE layers, routing appeared to make them worse, and rollbacks alone did not stop them returning. The middle panel shows Anticipatory Routing. At step t − Δt, data for step t is fetched in advance and the earlier parameters θ(t − Δt) compute and cache the routing indices in one forward pass; at step t, the current parameters θ(t) compute the features and the cached indices from t − Δt choose the experts. Arrows join the two rows through the cache. A note says the mode is triggered only after a detected loss spike, with a short rollback, and that training returns to normal after a period; added wall-clock time is bounded at about 20% while active and called negligible overall. The bottom panel shows SwiGLU clamping: the gate is capped above at 10 and the linear component kept between −10 and 10, with clipped regions shaded pale orange. A footer says V4 clamped throughout the training of both its models, V4.1 reports a threshold of 10 and sets swiglu_limit to 10.0, and neither report publishes loss values or spike dates.](figures/21-3-stability.svg)

*Figure 21.3. The reported stability claims and the V4 mechanisms, drawn as a schematic.*

**Anticipatory Routing.** In V4's ordinary step, the current weights choose the experts and compute the features. In the modified step at time *t*, the features are still computed with the current weights, but the routing indices are computed and applied with the weights of an earlier step, *t* − Δ*t*. To avoid loading two models, the data for step *t* is fetched at step *t* − Δ*t*, and the routing indices are computed and cached then; hence the name. A single forward pass produces them, and V4 overlaps it with the communication to the experts, bounding the added wall-clock time at about 20% while the mode is on ([§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)).

Decoupling the backbone's updates from the router's improves stability, the report says, but in practice it is not left on. An automatic detector triggers a short rollback and switches Anticipatory Routing on only when a loss spike appears; after a period the system reverts to standard training. V4 calls the overall overhead negligible and says performance is not compromised ([§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)).

**SwiGLU clamping.** The other remedy is local to each expert. In a SwiGLU network, one vector passes through SiLU to act as a gate and another, the linear component, carries the value; their product goes to the output matrix ([chapter 12](12-experts.md)). V4 clamps the gate at 10 from above and keeps the linear component between −10 and 10, throughout training of both V4-Flash and V4-Pro. It reports that this "effectively eliminates outliers and substantially aids in stabilizing the training process, without compromising performance" ([§4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)). The clamp comes from OpenAI's gpt-oss model card, which calls its SwiGLU unconventional without setting this limit ([gpt-oss model card, §2.2](https://arxiv.org/html/2508.10925v1#S2.SS2)). V4.1 keeps it, at "a threshold of 10" ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)), and 1214's `config.json` sets `swiglu_limit` to 10.0 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)).

Against this record, V4.1's report has one sentence: it trains the model on 45T tokens of multimodal data "with no instability" ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). That is the authors' summary, and it is all the report says: no loss curve or spike count, no threshold, no mention of Anticipatory Routing, no statement whether that mechanism was installed. It is not evidence that the loss fell smoothly or that no small anomaly occurred; it is the claim that the run, as DeepSeek reads it, met no instability that required attention. The report does record the clamp at 10 and the same load-balancing bias step and small sequence-level loss weight as V4 ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)); it does not say that either explains the absence of spikes.

The Llama 3 report calls its 405B model's recipe "very stable", with "few loss spikes" and no interventions for divergence ([Llama 3, §3.4.1](https://arxiv.org/html/2407.21783v3#S3.SS4.SSS1)). V4 reports interventions without numbers; V4.1 reports their absence in one word. None of the three publishes a full loss trace.

### Judging the base model before post-training

Pre-training ends with a **base model**: one that predicts the next token, before post-training gives it the answer style and tool format of Part V ([chapter 22](22-what-the-model-reads-and-writes.md)). The V4.1 report evaluates the base model on its own, in Table 1 and Figure 6 ([§4.3](https://arxiv.org/html/2609.19969v1#S4.SS3)): the right place to judge whether the expensive part worked, since later training can improve, hide or change what pre-training put there.

Table 1 compares three base models on 20 benchmarks: world knowledge, language and reasoning, code and mathematics, long context, and, for V4.1 only, multimodal ability. All are run in the same internal framework and settings; a gap of no more than 0.3 is treated as the same level ([V4.1 report, §4.3.1](https://arxiv.org/html/2609.19969v1#S4.SS3.SSS1), [Table 1](https://arxiv.org/html/2609.19969v1#S4.T1)). V4-Flash-Base has 284 billion backbone parameters and 13 billion active, V4-Pro-Base 1.6 trillion and 49 billion, and V4.1-Flash-Base 552 billion and 8 or 16 billion.

| Benchmark (metric, shots) | V4-Flash-Base | V4-Pro-Base | V4.1-Flash-Base |
|---|---|---|---|
| MMLU-Pro (EM, 5) | 68.3 | 73.5 | 74.1 |
| SimpleQA-Verified (EM, 25) | 30.1 | 55.2 | 42.3 |
| BBH (EM, 3) | 86.9 | 87.5 | 86.1 |
| BigCodeBench (Pass@1, 3) | 56.8 | 59.2 | 60.6 |
| HumanEval (Pass@1, 0) | 69.5 | 76.8 | 79.4 |
| GSM8K (EM, 8) | 90.8 | 92.6 | 93.0 |
| MATH (EM, 4) | 57.4 | 64.5 | 61.1 |
| MGSM (EM, 8) | 85.7 | 84.4 | 80.2 |
| LongBench-V2 (EM, 1) | 44.7 | 51.5 | 45.2 |
| MMMU-Pro (EM, 4) | | | 56.5 |
| DocVQA (LLM-Judge, 4) | | | 95.6 |

*Reported in [Table 1 of the V4.1 report](https://arxiv.org/html/2609.19969v1#S4.T1). The empty cells mean the benchmark is not reported for that model; the multimodal rows have no predecessor score.*

Of the 16 rows on which all three models are scored, V4.1-Base has the highest score in 4: MMLU-Pro, BigCodeBench, HumanEval and GSM8K. V4-Pro-Base has the highest in 11 and V4-Flash-Base in 1, MGSM (calculated from Table 1). Against its immediate predecessor V4.1-Base leads on 11 rows, trails on 4 and ties on 1: a mixed picture behind the report's summary that it is "fully on par with its predecessors" ([§4.3.2](https://arxiv.org/html/2609.19969v1#S4.SS3.SSS2)).

A second test uses **bits per byte**, or BPB, on held-out internal corpora built from internal documentation, proprietary code and academic materials. BPB is the average number of bits the model spends on each byte of held-out text; lower is better, and unlike perplexity per token it doesn't depend on how the tokeniser cuts the same bytes. The report gives no BPB values in the text: [Figure 6](https://arxiv.org/html/2609.19969v1#S4.F6) plots them, and its caption says V4.1-Flash-Base is lowest on every task ([§4.3.2](https://arxiv.org/html/2609.19969v1#S4.SS3.SSS2)). The set is DeepSeek's own; the report gives no corpus size, and the aggregate BPB scores appear only as bar labels in Figure 6, with no table or item-level data.

Four cautions follow. The scores come from DeepSeek's internal framework, not an independent evaluation. Few-shot counts differ from row to row and metrics are EM, F1, Pass@1, LLM-judge and accuracy at 0.5, so the rows shouldn't be averaged. No confidence intervals or seeds are given, so a gap inside the 0.3 band shouldn't be read as a difference. And the comparison set is DeepSeek's earlier models. The report's conclusion, that the smaller V4.1-Flash-Base is on par with the larger V4-Pro-Base while using far fewer parameters per token, rests on these numbers and BPB. [Chapter 29](29-measuring-the-model.md) returns to what such scores can and cannot show.

## The blueprint page

This page covers the pre-training run of DeepSeek-V4.1-Flash: its settings, the values the report gives, the order of its phases, its milestones in steps and the differences from V4. DeepSeek's training code isn't public. Most values are reported in V4.1 §2.5 and §4.2; the model settings are in `config.json` ([1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `num_hidden_layers` | 40 | Layers in the backbone: 20 encoder, then 20 decoder | Reported, and in the code |
| `hidden_size` | 5120 | Numbers in each token's vector | Reported, and in the code |
| `max_position_embeddings` | 1048576 | Longest sequence the architecture admits, the million tokens of the last stage | In the code |
| `swiglu_limit` | 10.0 | Clamp threshold of 10 for the two vectors in each expert's SwiGLU ([chapter 12](12-experts.md)) | Reported, and in the code |
| `index_topk` | 512 | Entries a long-range query may select; sparse attention is used from the first step | Reported, and in the code |

*In the code, from `text_config` in `config.json` ([file](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)). The report gives the layer count, width, top-k and clamp as well ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)).*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Tokens trained on | 45T, text and multimodal | V4.1 §1, §4.2.2 |
| Text alone to multimodal | 7 to 1, in tokens | V4.1 §4.1 |
| Batch | 100.6M tokens, fixed throughout | V4.1 §4.2.2 |
| Warm-up | First 2,000 steps, linear | V4.1 §4.2.2 |
| Peak learning rate | 2.6 × 10⁻⁴ | V4.1 §4.2.2 |
| Decay | Cosine from 28T to 40T tokens, from 2.6 × 10⁻⁴ to 2.6 × 10⁻⁵ | V4.1 §4.2.2 |
| Final learning rate | 2.6 × 10⁻⁵, held from 40T to 45T | V4.1 §4.2.2 |
| Sequences | 64K from the start; 1M from 34T tokens | V4.1 §4.2.2 |
| Sparse attention | From scratch at 64K, with no dense warm-up | V4.1 §1, §4.2.2 |
| Load-balancing bias step | 0.001, for text and for image tokens | V4.1 §4.2.2 |
| Stability | "no instability" over the 45T tokens | V4.1 §4.2.2 |
| Backbone size | 552B parameters; 8B active in prefill, 16B in decode | V4.1 §4.2.1 |
| Encoder | Two stages: SigLIP on about 47B image-text pairs; then a 4B-parameter MoE model on 236B tokens; frozen to the decay, then unfrozen at a smaller rate | V4.1 §2.5, §4.2.2 |

*Reported in the sections given. Step numbers and shares are calculated in [the milestones](#milestones).*

### Order of steps

Status: the schedule and the encoder's freeze are reported in V4.1 §2.5 and §4.2.2, and the encoder's earlier stages in §4.2.2. Step counts, token shares and the rate at 34T are calculated from the fixed batch of 100.6 million tokens. The report gives token milestones, not step numbers, and doesn't say whether the 1M stretch was a separate job.

1. **Train the encoder first.** Run its contrastive stage on about 47 billion image-text pairs at up to 224 × 224 pixels, then its autoregressive stage on 236 billion tokens with a 4-billion-parameter mixture-of-experts model at 544 × 544 to 1,344 × 1,344 pixels; discard that model. Neither is part of the 45 trillion tokens.
2. **Warm up.** For steps 1 to 2,000, raise the learning rate linearly to 2.6 × 10⁻⁴, 0.2012 trillion tokens or 0.45% of the run. Sequences are 64K and sparse attention is used from step 1. The encoder blocks are frozen; its final normalisation layer and the projector train.
3. **Hold.** From step 2,001 to about 278,330, keep the rate at 2.6 × 10⁻⁴. Sequences stay 64K and the encoder blocks stay frozen, through 27.8 trillion tokens to the 28 trillion mark.
4. **Decay and unfreeze.** From 28 trillion to 40 trillion tokens, about steps 278,330 to 397,614, lower the rate along a cosine to 2.6 × 10⁻⁵. At the onset, unfreeze the encoder and train it jointly with the language model at a smaller rate.
5. **Switch to 1M.** At 34 trillion tokens, about step 337,972 and halfway through the decay, change to 1M sequences; under the usual cosine interpolation the rate is 1.43 × 10⁻⁴. The batch stays at 100.6 million tokens.
6. **Hold the floor.** From 40 to 45 trillion tokens, about steps 397,614 to 447,316, keep the rate at 2.6 × 10⁻⁵; sequences stay 1M and the encoder stays in joint training.
7. **Train the drafter separately.** After the backbone's pre-training, train DSpark; it is not part of these steps ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1)).

The same steps as formulas, where *p* is the fraction of the 12-trillion-token decay completed and `LR` is the base learning rate:

```text
tokens a step = 100.6M                         fixed from step 1 to the end
steps         = 45T ÷ 100.6M = 447,316.1       about 447,316 steps
warm-up       = 2,000 × 100.6M = 0.2012T       0.447% of 45T

28T           = 278,330 × 100.6M + 2.0M        step 278,330; 2.0M short
34T           = 337,972 × 100.6M + 16.8M       step 337,972; 16.8M short
40T           = 397,614 × 100.6M + 31.6M       step 397,614; 31.6M short
45T           = 447,316 × 100.6M + 10.4M       10.4M short; next step crosses

p             = (tokens − 28T) ÷ 12T           fraction of the decay completed
LR            = 2.6e-5 + (2.6e-4 − 2.6e-5) × (1 + cos(π·p)) ÷ 2
LR at 34T     = 1.43e-4                        p = 0.5; the mean of the endpoints

64K           = 65,536 tokens                  1,535.03 sequences a batch
1M            = 1,048,576 tokens               95.94 sequences a batch
1M ÷ 64K      = 16                             the batch's sequence count falls 16-fold

compute       = 6 × 16B × 45T = 4.32e24 FLOPs  2 forward + 4 backward per active parameter
```

The `LR` line assumes the usual cosine interpolation; the report says "cosine schedule" and gives no formula. The compute line is the rule of thumb 6*ND* for *N* active parameters and *D* tokens; it leaves out attention, the indexers, communication and the encoder's earlier stages, so 4.32 × 10²⁴ is an estimate, not a measurement. As 100.6 million is rounded, the nearest whole batches are 1,535 sequences of 64K and 96 of 1M, not exactly 100.6 million tokens.

### Milestones

| Milestone | Tokens | Steps, rounded | Share of the run | Learning rate | Sequences a step |
|---|---|---|---|---|---|
| Warm-up ends | 0.2012T | 2,000 | 0.45% | 2.6 × 10⁻⁴ | 1,535 |
| Decay begins, encoder unfrozen | 28T | 278,330 | 62.2% | 2.6 × 10⁻⁴ | 1,535 |
| Sequence length becomes 1M | 34T | 337,972 | 75.6% | 1.43 × 10⁻⁴ | 96 |
| Decay ends | 40T | 397,614 | 88.9% | 2.6 × 10⁻⁵ | 96 |
| **Run ends** | **45T** | **447,316** | **100%** | **2.6 × 10⁻⁵** | **96** |

*Calculated from the reported token milestones and the fixed batch of 100.6 million tokens. Steps are rounded to the nearest whole step; read as exact figures, the next step crosses each milestone. Shares are tokens ÷ 45T. The rates at 28T, 40T and 45T are reported; 1.43 × 10⁻⁴ at 34T assumes the usual cosine interpolation. The frozen encoder covers the first 28T tokens, or 62.2% of the run.*

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Tokens | 32T (V4-Pro 33T) | 45T, multimodal |
| Batch | Raised from a small size to 75.5M (V4-Pro 94.4M) | Fixed at 100.6M throughout |
| Learning rate | 2,000-step warm-up; 2.7 × 10⁻⁴ held; cosine to 2.7 × 10⁻⁵ near the end (V4-Pro 2.0 × 10⁻⁴ to 2.0 × 10⁻⁵) | 2,000-step warm-up; 2.6 × 10⁻⁴ held to 28T; cosine to 2.6 × 10⁻⁵ by 40T; held to 45T |
| Sequences | 4K, then 16K, 64K and 1M | 64K from the start; 1M from 34T |
| Sparse attention | Dense for the first 1T tokens, then sparse at 64K after a short indexer warm-up | Sparse from scratch at 64K, with no dense warm-up |
| Multi-token prediction | Depth 1, with a loss weight of 0.3, cut to 0.1 when the learning rate starts to fall | No MTP in the backbone's pre-training; DSpark trained separately after it |
| Pictures | Text only; vision was added later, in V4-Flash-Vision-Exp ([chapter 15](15-images.md)) | Multimodal data from the start, 7 to 1; encoder frozen to 28T |
| Stability | Loss spikes; Anticipatory Routing and SwiGLU clamping | "no instability"; clamping at 10; Anticipatory Routing not mentioned |

*Status: reported in V4 §1, §4.2.1, §4.2.2 and V4.1 §1, §2.1, §2.5, §4.2.1, §4.2.2; the later vision model is from [chapter 15](15-images.md). The V4.1 token shares and steps are calculated.*

## The reader's check

Work out when each change in the schedule happens and how many sequences a step holds. You need:

- 45 trillion tokens in all, at a fixed batch of 100.6 million tokens a step.
- A 2,000-step linear warm-up; a rate of 2.6 × 10⁻⁴ held to 28 trillion tokens; a cosine decay to 2.6 × 10⁻⁵ by 40 trillion tokens; then 2.6 × 10⁻⁵ held to 45 trillion.
- 64K sequences until 34 trillion tokens, then 1M sequences. Take 64K as 65,536 tokens and 1M as 1,048,576.
- 16 billion active parameters per token and 6 operations per active parameter, for the compute in the second check.

Try it before reading on.

| Event | Working | Tokens | Step | Length | Sequences a step | Share of the run |
|---|---|---|---|---|---|---|
| Warm-up ends | 2,000 × 100.6M | 0.2012T | 2,000 | 64K | 1,535 | 0.45% |
| Decay begins, encoder unfrozen | 28T ÷ 100.6M | 28T | 278,330 | 64K | 1,535 | 62.2% |
| Length becomes 1M | 34T ÷ 100.6M | 34T | 337,972 | 1M | 96 | 75.6% |
| Decay ends | 40T ÷ 100.6M | 40T | 397,614 | 1M | 96 | 88.9% |
| **Run ends** | 45T ÷ 100.6M | **45T** | **447,316** | 1M | **96** | **100%** |

*Calculated from the reported schedule and rounded to the nearest whole step or sequence; the sequence counts are 100.6M ÷ 65,536 = 1,535.03 and 100.6M ÷ 1,048,576 = 95.94.*

The run is 45 trillion ÷ 100.6 million = 447,316.1 steps, or 447,316 rounded (calculated). The other milestones follow: 28T gives 278,330.02, 34T gives 337,972.17 and 40T gives 397,614.31; the warm-up is 2,000 steps by definition. In tokens the warm-up is 2,000 × 100.6 million = 201.2 billion, 0.447% of 45 trillion (calculated). Each share is the token milestone ÷ 45 trillion: 28T is 62.2%, 34T is 75.6% and 40T is 88.9% (calculated).

Read as exact, the milestone steps leave a remainder: 278,330 steps see 27.999998 trillion tokens, 2.0 million short of 28 trillion, and 447,316 steps fall 10.4 million short of 45 trillion; at 34 trillion the shortfall is 16.8 million and at 40 trillion 31.6 million.

The sequence counts follow from the batch and the length: 100.6 million ÷ 65,536 = 1,535.03 at 64K and 100.6 million ÷ 1,048,576 = 95.94 at 1M (calculated), a ratio of 16. The switch to 1M is at 34 trillion, halfway from 28 to 40 trillion; under the usual cosine interpolation the rate there is the mean of the endpoints, (2.6 × 10⁻⁴ + 2.6 × 10⁻⁵) ÷ 2 = 1.43 × 10⁻⁴ (calculated).

**A second check.** Test the active-parameter convention behind the run's compute. Multiply 45 trillion tokens by 6 and by 16 billion active parameters. What does that give, and why is 16 billion the right count rather than 8 billion or 552 billion?

45 trillion × 16 billion × 6 = 4.32 × 10²⁴ operations (calculated). Epoch AI's entry for DeepSeek V4.1 Flash records 4.3 × 10²⁴ FLOP for pre-training ([Epoch AI](https://epoch.ai/models/deepseek-v4-1-flash)), which is this calculation rounded to two figures. That is no second measurement: both count six operations for each active parameter, two forward and four backward ([Chinchilla, §3.3](https://arxiv.org/html/2203.15556v1#S3.SS3)). Using 8 billion gives 2.16 × 10²⁴, half as much; 552 billion gives 1.49 × 10²⁶, 34.5 times as much; all 763.2 billion gives 2.06 × 10²⁶. The right count is the 16 billion a token uses when it runs through all 40 layers. In pre-training every position predicts the next token, so every position passes the decoder layers; the 8-billion figure belongs to a prompt token during prefill, which stops after the encoder ([chapter 9](09-reading-with-half-the-network.md)). With [chapter 16](16-the-whole-model.md)'s exact count, 16,130,590,832 active parameters, the product is 4.36 × 10²⁴, 0.8% above the rounded figure (calculated). The rule counts matrix multiplications only; it leaves out attention, the indexers, communication, the encoder's two earlier stages and the drafter's later training.

## What isn't public

- **The hardware, its mix and its count.** The changelog says V4.1-Flash was "jointly trained on NVIDIA and Ascend 950DT GPUs" ([Change Log](https://api-docs.deepseek.com/updates/)). It gives no count of either, no split between them, no chip model on the NVIDIA side and no statement of which parts of training ran where. Without those, neither the run's time nor its efficiency can be calculated.
- **The wall-clock time, throughput and cost.** The report gives no days, no FLOP/s, no GPU or accelerator hours and no price. DeepSeek's last full training bill is for V3: 2.664 million H800 GPU hours for pre-training on 14.8 trillion tokens, 0.119 million for context extension and 0.005 million for post-training, 2.788 million in all, and $5.576 million at an assumed $2 an hour ([V3 report, §1, Table 1](https://arxiv.org/html/2412.19437v2#S1.T1)). There is no such bill for V4 or V4.1. Scaling V3's figure would assume its hardware and efficiency carried over to a different model on a mixed fleet, which the report gives no basis for.
- **The loss path and the evidence behind the stability claim.** V4.1 reports that the run trained "with no instability" ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)), but publishes no loss curve, loss value, validation score, spike count, detector threshold, rollback length or restart. V4 describes spikes and two remedies without the number of spikes, dates, sizes, lag Δ*t*, length of time in the mode or any test isolating the two remedies. V4.1's report does not mention Anticipatory Routing at all, so whether it was used is not stated.
- **The base weights and the training behind 1214.** No V4.1 base model has been released; the nearest public base repository is V4-Flash-Base ([repository](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base)). The Table 1 scores therefore can't be reproduced from weights. Neither the October V4.1-Flash-1017 nor 1214 has a technical report: the 45-trillion-token recipe describes the September V4.1-Flash release, and how the later weights were trained isn't public.
- **The data schedule, the scaling ladder and the move to 1M.** The report gives the 7 to 1 token ratio of text to multimodal data but no mix by phase, no order of samples, no epoch counts and no size of the unique corpus ([§4.1](https://arxiv.org/html/2609.19969v1#S4.SS1), [chapter 17](17-data.md)). It says a "scaling ladder over model parameters and training data" guided the large runs, without sizes, token budgets or results. The move to 1M is placed at 34 trillion tokens and no more: no change of batch or data mix is described, and the report calls the two periods together "pre-training and context extension" without saying how they differ.
- **The vision encoder's training settings.** The report doesn't give the optimiser, learning rate, batch size or step count of either stage, the text encoder it was paired with, or the smaller learning rate after unfreezing at 28 trillion ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5), [§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). [Chapter 15](15-images.md) already notes some of these; the consequence here is that the encoder's training can't be reproduced and the effect of unfreezing can't be separated from the rest of the last 17 trillion tokens.

## Next

Part IV ends here. The base model has been trained on 45 trillion tokens and judged before post-training. Its next-token training is all it knows: it has never seen a chat template, a tool declaration or an instruction. [Chapter 22](22-what-the-model-reads-and-writes.md) opens Part V by turning a conversation into the exact sequence of tokens that the post-training stages will use.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.1, §2.5, §4.1, §4.2.1, §4.2.2, §4.3, Table 1, Figure 6 | Schedule, batch, sequences, encoder stages, stability claim, base evaluation | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §1, §4.1, §4.2.1, §4.2.2, §4.2.3, §4.3 | V4's batch and sequence schedules, loss spikes, Anticipatory Routing, clamping, base model | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §1, Table 1 | The last published training bill: 2.788M H800 GPU hours, 14.8T tokens | `deepseek2024v3` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json`: layer count, width, positions, clamp, top-k | `deepseek2026v41flash1214` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The hardware sentence for V4.1-Flash | `deepseek2026changelog` |
| [Epoch AI's DeepSeek V4.1 Flash entry](https://epoch.ai/models/deepseek-v4-1-flash) | Independent estimate of 4.3 × 10²⁴ FLOP | `epoch2026v41` |
| [Chinchilla](https://arxiv.org/abs/2203.15556), §3.3, §3.4, Table 1 | Equal scaling of parameters and tokens, the 70B model on 1.4T tokens, FLOPs ≈ 6ND | `hoffmann2022chinchilla` |
| [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) | Gradient noise scale and the limits of large batches | `mccandlish2018largebatch` |
| [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), §1, §3.4.1 | Comparison: 15.6T tokens, a batch raised from 4M to 16M, few loss spikes | `grattafiori2024llama3` |
| [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Small ablations before a large run, and the risk that they don't transfer | `benallal2025smol` |
| [gpt-oss-120b and gpt-oss-20b model card](https://arxiv.org/abs/2508.10925), §2.2 | The SwiGLU clamping that V4 adopted | `openai2025gptoss` |
| [DeepSeek-V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) | The nearest public base model; no V4.1 base weights | `deepseek2026v4flashbase` |
