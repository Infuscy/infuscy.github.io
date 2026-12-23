# 21. The pre-training run

*Part IV, Pre-training. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

The last five chapters prepared the parts of a training run: the model ([chapter 16](16-the-whole-model.md)), its data ([chapter 17](17-data.md)), its optimisers ([chapter 18](18-optimisers.md)), its kernels ([chapter 19](19-kernels.md)) and its split across GPUs ([chapter 20](20-splitting-the-model-across-gpus.md)). This chapter puts them to work. It follows DeepSeek-V4.1-Flash through 45 trillion tokens, from the trials that come before the first step to the tests that follow the last one. The learning rate, the length of the sequences and the vision encoder all change on the way, at points fixed by the number of tokens read. The batch size never does.

**New to this?** Read from the top. [Chapter 2](02-networks-that-learn.md) explains the loss, the learning rate and batches, and [chapter 6](06-training-on-many-machines.md) how a budget is divided between a model's size and its data.

**Already know how a large run is planned?** Read [One batch size](#one-batch-size) and [Long sequences, late](#long-sequences-late) for what V4.1 does differently, then go to [the blueprint page](#the-blueprint-page).

## The problem

A full-size run happens once. V4.1's takes about 447,000 steps and 4.3 × 10²⁴ operations ([calculated below](#the-readers-check)), so nobody runs it a second time with other settings to see which were better. That leaves four problems:

- **Choosing settings without trying them.** The batch size, the learning rate and the points where they change have to be picked before anyone can see how the full run responds.
- **Settings that should change on the way.** What suits a network of random numbers doesn't suit one that has read 30 trillion tokens.
- **Things that go wrong.** The loss can suddenly jump, and among thousands of GPUs some will fail before the run is over.
- **A result that can't hold a conversation.** Pre-training ends with a model that only continues text. Whether it's any good has to be known before the next stage begins.

## How it works

The parts below follow the run in order: what comes before the first step, what changes on the way, what can go wrong, and how the result is judged.

### Trials at smaller sizes

The usual answer to the first problem is to train small models first. A trial that changes one thing and keeps the rest is called an **ablation**. Hugging Face's Smol Training Playbook, an open account of how a 3-billion-parameter model was made, gives two rules: change one thing at a time, and put nothing into the recipe that hasn't been tested ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)). Trials aren't cheap. For that model, trials and debugging took 161,280 GPU hours, on top of 276,480 for the main run.

A small model's best settings aren't a large model's best settings, so builders look for a trend and extend it. DeepSeek published such a trend with its first language models, in January 2024. It trained many small models with different batch sizes and learning rates, and kept the settings whose error came within 0.25% of the best. The good settings followed two curves, where C is the compute of the whole run in operations ([DeepSeek LLM, §3.1](https://arxiv.org/html/2401.02954v1#S3.SS1)):

```text
best learning rate = 0.3118 × C^(−0.1250)
best batch size    = 0.2920 × C^0.3271                in tokens
```

So twice the compute calls for a batch about 25% larger and a learning rate about 8% lower (calculated). The paper adds that the good settings form a wide band, which leaves room for error. How far such a curve can be trusted is another matter. DeepSeek fitted this one on runs of up to 2 × 10¹⁹ operations, and V4.1's run is about 216,000 times larger (calculated). [The reader's check](#the-readers-check) tries it anyway.

The length of the run can be studied the same way. The best-known result is Chinchilla's: with a fixed amount of compute, a model and its data should grow together ([chapter 6](06-training-on-many-machines.md)). Chinchilla itself, with 70 billion parameters, read 20 tokens for each of them ([Chinchilla, §1](https://arxiv.org/html/2203.15556v1#S1)). V4.1 reads 82 for each parameter of its main network, and about 2,800 for each one that works on a token (calculated). That's far beyond the rule. But the rule comes from dense models, and it counts only the cost of training. Every token a finished model reads or writes also costs something, which favours a small model trained for longer.

The V4.1 report says little about its own trials. It mentions small models for ablations in passing ([§3.1.1](https://arxiv.org/html/2609.19969v1#S3.SS1.SSS1)), and gives two findings without numbers: Muon works better when each head is updated on its own ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)), and higher resolution in the encoder's first stage costs more than it's worth ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

### One batch size

A batch is what the model reads between two changes of its weights. V4.1's batch is 100.6 million tokens, from the first step to the last ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)).

Why so large? A batch is a sample of the data, so the gradient it gives is an estimate: the right direction, plus noise. A larger batch averages out more of the noise. That pays off at first, then less and less. Once the noise is smaller than the gradient itself, doubling the batch barely improves the update ([large-batch training, §2.1](https://arxiv.org/html/1812.06162v1#S2.SS1)). The size where that happens is called the **critical batch size**, and it tends to grow during a run, as the loss falls ([§1](https://arxiv.org/html/1812.06162v1#S1)).

That suggests a small batch at the start and a larger one later, and many large runs have done so. Llama 3 went from 4 million tokens to 8 million and then 16 million ([Llama 3, §3.4.1](https://arxiv.org/html/2407.21783v3#S3.SS4.SSS1)). V4-Flash grew its batch to 75.5 million, and V4-Pro to 94.4 million ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). V4.1 starts at full size, and the report doesn't say why. One effect is convenient: tokens and steps stay in proportion, so any point in the run can be given in either. Another is room. A batch this large still holds 96 sequences when each is a million tokens long (calculated).

### The learning rate: up, level, down, level

The learning rate scales every change of the weights ([chapter 18](18-optimisers.md)). V4.1's has four stretches ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)):

- **Warm-up.** It rises in a straight line over the first 2,000 steps. The first gradients come from a network of random numbers, so the first changes are kept small. This takes 0.2 trillion tokens, under half a percent of the run (calculated).
- **Level.** It stays at 2.6 × 10⁻⁴ until 28 trillion tokens, 62% of the way (calculated).
- **Decay.** It falls to a tenth of that by 40 trillion tokens, along half a wave of a cosine: slowly at first, fastest in the middle, slowly at the end. With smaller steps, the weights stop bouncing around a good setting and settle into it.
- **Level again.** It stays at 2.6 × 10⁻⁵ for the last 5 trillion tokens.

A level stretch before the decay has a practical advantage. The older habit is one long cosine from the end of the warm-up to the last step, and its length has to be fixed in advance. With a level stretch, a run can be made longer, or its decay started early, without starting again ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)). The usual name for the pattern is **WSD**, for warm-up, stable, decay. V4's report describes the same shape, with its decay near the end, but doesn't say at how many tokens ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)).

### Long sequences, late

For the first 34 trillion tokens, each sequence is 64K tokens long. For the last 11 trillion, it's a million ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). With a fixed batch, a step holds about 1,535 sequences at first and about 96 later. Over the whole run, the model reads some 519 million short sequences and 10.5 million long ones (calculated).

The model needs the long ones to learn how to use distant text, and to meet the rotation angles that mark distant positions ([chapter 8](08-fewer-entries.md)). The released settings mirror the change. YaRN, which stretches the positions, is set to a factor of 16 from an original length of 65,536, which is exactly the step from 64K to a million ([`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)).

Why not train on a million tokens from the start? The report doesn't say. Meta gave a reason for Llama 3: the work of full attention grows with the square of the length ([Llama 3, §3.4.2](https://arxiv.org/html/2407.21783v3#S3.SS4.SSS2)). That hardly applies to V4.1, whose work per token barely grows with length ([chapter 16](16-the-whole-model.md)). But long sequences are harder to split. If each GPU keeps the same number of tokens, a sequence has to be spread over 16 times as many of them ([chapter 20](20-splitting-the-model-across-gpus.md)).

A sequence isn't one document. Several documents are packed into each, and a token sees only its own document ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2), [chapter 17](17-data.md)). So even a sequence of a million tokens may be full of short texts, and only the long documents among them teach the model about long distances. How long V4.1's documents are isn't public.

V4-Flash took a slower road to the same place. It started at 4K tokens and grew through 16K and 64K to a million, and it used full attention for its first trillion tokens ([V4 report, §4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)). V4.1 drops both preparations. It uses sparse attention on sequences of 64K from the first step ([§1](https://arxiv.org/html/2609.19969v1#S1)).

### The encoder joins in

The vision encoder comes to the run already trained. For the first 28 trillion tokens it stays frozen, apart from its final RMSNorm. The projector, which passes its output to the language model, trains from the start. When the learning rate begins to fall, the whole encoder is unfrozen and trains along, at a smaller rate that the report doesn't give ([§2.5](https://arxiv.org/html/2609.19969v1#S2.SS5)). [Chapter 15](15-images.md) tells this story from the encoder's side.

Figure 21.1 puts all these changes on one line.

![Figure 21.1. The run to scale, from 0 to 45 trillion tokens. The learning rate rises over 2,000 steps to 2.6 times 10 to the minus 4th, stays level until 28 trillion tokens, falls along a cosine through 1.43 times 10 to the minus 4th at 34 trillion to 2.6 times 10 to the minus 5th at 40 trillion, and stays there. Below it are five lanes. The batch is 100.6 million tokens in every step. Sequences are 64K tokens long until 34 trillion, about 1,535 a step, then 1M long, about 96 a step. The language model trains with sparse attention from the first step. The projector and the encoder's final RMSNorm train throughout. The rest of the vision encoder is frozen until 28 trillion tokens, then trains at a smaller rate. The marks at 28, 34, 40 and 45 trillion tokens are steps 278,330, 337,972, 397,614 and 447,316.](figures/21-1-timeline.svg)

*Figure 21.1. The whole run on one timeline.*

### When the loss jumps

During a run the loss should fall, fast at first and then ever more slowly. Sometimes it jumps up instead. That's a **loss spike**. Some spikes fade within a few steps. After others, the model ends up worse than before, or never recovers. The causes vary: a learning rate that's too high, a stretch of bad data, or an unlucky meeting of certain data with certain weights ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)).

The first remedy is a **rollback**: return to a saved state from before the spike and go on from there, usually without the batches around it. DeepSeek met spikes while training V4, and rollbacks weren't enough, because the spikes came back. They went with outliers in the expert layers, and routing seemed to make the outliers worse ([V4 report, §4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)). [Chapter 12](12-experts.md#clipped-at-10) introduces the two remedies DeepSeek found: clamping inside each expert, which is always on, and **Anticipatory Routing**, which isn't. This is how the second one runs.

Normally, the weights of step t do two jobs at once: they pick each token's experts and they compute the result. If a change in the weights creates an outlier, routing reacts to it in the same step. Anticipatory Routing separates the two jobs, as in Figure 21.2. The data for step t is loaded some steps early, and the weights of that moment pick the experts. At step t, the current weights do the computing, but use the stored choice.

![Figure 21.2. Two parts. The upper part is a loss curve drawn by hand, not measured. The loss falls during normal training, then jumps. The spike is detected, training rolls back a short way, and a stretch with Anticipatory Routing follows, in which each step takes about 20% longer. After it, normal training continues. The lower part compares the two modes. In a normal step t, the newest weights both pick the experts and compute the result. With Anticipatory Routing, step t's data is loaded some steps early, the weights of that earlier step pick the experts, and the choice is stored. At step t, the newest weights compute the result with the stored choice.](figures/21-2-anticipatory-routing.svg)

*Figure 21.2. A spike, a rollback, and a stretch of Anticipatory Routing.*

The extra pass makes a step take about 20% longer, even after DeepSeek hid part of it behind other work. So the mode is used only when it's needed. A detector watches the loss. When it sees a spike, training rolls back a little, runs in this mode for a while and then returns to normal. If the mode were on for 5% of a run, the run would take 1% longer (calculated). DeepSeek doesn't say how often it was on in V4's training, only that the overall cost was negligible ([V4 report, §4.2.3](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS3)).

V4.1's training went more smoothly. The report says the model was trained on 45 trillion tokens "with no instability" ([§4.2.2](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS2)). It keeps the clamps at 10 ([§4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)) and doesn't mention Anticipatory Routing, so it's unknown whether the mode was on, on standby or left out.

### When a machine fails

The other kind of interruption is mechanical. While Llama 3 trained on 16,000 GPUs, Meta counted 419 unexpected interruptions in 54 days, one every three hours (calculated). It put about 78% of them down to hardware, confirmed or suspected ([Llama 3, §3.3.4](https://arxiv.org/html/2407.21783v3#S3.SS3.SSS4)). A single faulty GPU can stop everything, because each step waits for all of them. Testing every GPU hard before the start helps. For the Smol Training Playbook's model, this caught two bad ones among 384 ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)).

The remedy for the rest is again a saved state, called a **checkpoint**. It holds the weights and the optimisers' numbers, and a run needs to know where it was in the data. For V4.1's main model, the weights and the optimisers' numbers come to several terabytes, depending on their formats ([chapter 20](20-splitting-the-model-across-gpus.md)).

DeepSeek described its system for this in 2024. Every few minutes, typically five, the state is copied from the GPUs to the machines' ordinary memory. From there it's written to 3FS, DeepSeek's file system, while training goes on. After a failure, only the last five minutes have to be repeated ([Fire-Flyer, §VII-A](https://arxiv.org/html/2408.14158v2#S7.SS1)). Each machine can write more than 10 GiB a second, so 64 machines could save a state of 7.5 TB in about 11 seconds (calculated). The V4.1 report mentions neither failures nor the time between checkpoints.

### Judging a base model

The run ends with a **base model**. It can continue any text, but it hasn't been taught to answer questions or follow instructions, which is the subject of [chapter 23](23-learning-from-rewards.md). There are two ways to judge it.

**Write the test as a text to continue.** The prompt shows a few solved examples, then an unsolved one, and the model's continuation is marked. The number of solved examples is given as shots, so a 5-shot test shows five. The report compares three of DeepSeek's base models this way, under the same conditions, and treats gaps of up to 0.3 points as level ([Table 1](https://arxiv.org/html/2609.19969v1#S4.T1)). Figure 21.3 shows the 16 tests on text.

![Figure 21.3. A dot plot of 16 text benchmarks, in percent, for the base models of V4-Flash, V4-Pro and V4.1-Flash, with the scores beside it. V4.1-Flash is ahead of V4-Flash on 11, level on 1 and behind on 4. It's ahead of V4-Pro on MMLU-Pro, BigCodeBench, HumanEval and GSM8K, and behind on the other 12. The widest gap is on SimpleQA-Verified, 42.3 against 55.2 for V4-Pro and 30.1 for V4-Flash. On HumanEval, V4.1-Flash leads with 79.4 against 76.8 and 69.5. On LongBench-V2, it scores 45.2 against 51.5 and 44.7. On MGSM, maths in several languages, it scores lowest, 80.2 against 84.4 and 85.7.](figures/21-3-base-models.svg)

*Figure 21.3. Three base models on 16 text benchmarks.*

V4.1-Flash scores above V4-Flash on 11 of them, level on 1 and below on 4. Against V4-Pro, which uses three times as many parameters for each token, it's ahead on 4 and behind on 12 (calculated). It leads on both code tests. It trails furthest on SimpleQA, a test of recalled facts, with 42.3 against 55.2, and on LongBench-V2, a test of long texts. The report concludes that V4.1 is on a par with both predecessors ([§4.3](https://arxiv.org/html/2609.19969v1#S4.SS3)). The table supports that for code and for most of the reasoning tests, but less so for facts, long texts and several languages.

V4's report made the same comparison one generation earlier ([V4 report, §4.3](https://arxiv.org/html/2606.19348v1#S4.SS3)). There, V4-Flash was ahead of V3.2 on 17 of 24 tests, with about a third of the parameters at work (calculated).

**Measure how well it predicts text it hasn't seen.** This needs no questions. The result is given in bits per byte, which doesn't depend on how the text is cut into tokens ([chapter 3](03-predicting-the-next-token.md)). DeepSeek collected documents, code and academic texts from its own daily work, and V4.1-Flash predicted all three best ([Figure 6](https://arxiv.org/html/2609.19969v1#S4.F6)):

| Bits per byte, lower is better | V4-Flash | V4-Pro | V4.1-Flash |
|---|---|---|---|
| Internal documents | 0.617 | 0.590 | 0.564 |
| Internal code | 0.1562 | 0.1494 | 0.1443 |
| Academic texts | 0.4929 | 0.4677 | 0.4305 |

*Reported in Figure 6 of the V4.1 report, all for base models.*

A byte has 8 bits, so a model that needs 0.4305 bits for each could compress those academic texts to 5.4% of their size (calculated). This way of testing suits a base model well. Any text will do, and nothing depends on the format of an answer. But outsiders can't repeat DeepSeek's test, because the texts are private. Nor can they run the tests in Figure 21.3 on V4.1's base model, because it hasn't been released. The nearest public one is [V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base).

Neither kind of test has to wait for the end of a run. The Smol Training Playbook's model was tested every 10 billion tokens, more than a thousand times on the way to 11 trillion ([playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)).

### What it cost

DeepSeek gives one fact about the hardware: V4.1-Flash was trained on NVIDIA GPUs and Ascend 950DT GPUs together ([Change Log](https://api-docs.deepseek.com/updates/)). How many there were, how long they ran and what they cost isn't public. What can be worked out is the arithmetic, 4.3 × 10²⁴ operations in all. Epoch AI's database gives the same figure, and lists the hardware and the time as unknown ([Epoch AI](https://epoch.ai/models/deepseek-v4-1-flash)).

Two published speeds give a sense of scale. One is V3's own, and the other comes from NVIDIA's port of V4.1's text model to Megatron-LM ([pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224)):

| | Tokens a second, per GPU | GPU hours for 45 trillion tokens |
|---|---|---|
| V3 in its own pre-training, on H800 GPUs | 1,543 | 8.1 million |
| V4.1's text model in the port's benchmark, on GB300 GPUs | 8,098 | 1.5 million |

*Calculated: V3 from 14.8 trillion tokens in 2.664 million GPU hours ([V3 report, §1](https://arxiv.org/html/2412.19437v2#S1)), the benchmark from steps of 16.8 million tokens in 16.186 seconds on 128 GPUs ([recipe](https://github.com/hxbai/Megatron-LM/blob/2c9ea68672580b1e7f75230feb4852c452109e30/examples/moe_recipes/deepseek_v41_flash/gb300/mxfp8_THD64K_128GPU_TP1PP1EP64CP16.yaml#L8-L21)).*

Neither row is an estimate of DeepSeek's cost. V3 is a different model, with 37 billion active parameters. The benchmark runs on made-up data without pictures, and leaves out failures. But together they show that a run like this takes GPU hours by the million.

For V3, DeepSeek did publish a bill: 2.788 million H800 hours, or $5.576 million at an assumed rent of $2 an hour. It covers the final training only, and not the trials that came before it ([V3 report, §1](https://arxiv.org/html/2412.19437v2#S1)).

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting | Value | What it does | Status |
|---|---|---|---|
| `max_position_embeddings` | 1048576 | The longest sequence, as in the last 11 trillion tokens | In the code |
| `rope_scaling.original_max_position_embeddings` | 65536 | The length that positions are stretched from, as in the first 34 trillion | In the code |
| `rope_scaling.factor` | 16 | The stretch, from 64K to a million | In the code |
| `swiglu_limit` | 10.0 | The clamp inside every expert | In the code |

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Data | 45 trillion tokens of text and pictures | V4.1 §4.2.2 |
| Batch | 100.6 million tokens, fixed | V4.1 §4.2.2 |
| Learning rate | 2,000 steps up to 2.6 × 10⁻⁴, held to 28T tokens, cosine to 2.6 × 10⁻⁵ by 40T, held to 45T | V4.1 §4.2.2 |
| Sequences | 64K tokens, then 1M from 34T | V4.1 §4.2.2 |
| Attention | Sparse from the first step, and only within a sample | V4.1 §1, §4.2.2 |
| Vision encoder | Frozen until the learning rate falls, except its final RMSNorm, then trained at a smaller rate | V4.1 §2.5 |
| Load balancing | Bias speed 0.001 for text and for images, balance loss weight 0.0001 | V4.1 §4.2.2 |
| Anticipatory Routing, in V4 | About 20% more time while it's on, started by a detected spike after a short rollback | V4 §4.2.3 |
| Hardware | NVIDIA and Ascend 950DT GPUs | Change Log, 14 December 2026 |

The optimisers' own settings are in [chapter 18](18-optimisers.md#values-deepseek-reports).

### Schedule

| Tokens read | Step | What changes |
|---|---|---|
| 0 | 0 | Training starts: sequences of 64K, sparse attention, encoder frozen |
| 0.2T | 2,000 | The learning rate reaches 2.6 × 10⁻⁴ |
| 28T | 278,330 | The learning rate starts to fall, and the encoder is unfrozen |
| 34T | 337,972 | Sequences grow to 1M, with the learning rate at 1.43 × 10⁻⁴ |
| 40T | 397,614 | The learning rate reaches 2.6 × 10⁻⁵ |
| 45T | 447,316 | The run ends |

*Token counts reported in V4.1 §4.2.2. Steps and the rate at 34T: calculated.*

### Order of steps

1. **Test** the design and the settings at small sizes, one change at a time, and extend the trends to full size.
2. **Prepare the encoder** in its own two stages ([chapter 15](15-images.md)), and freeze everything in it but the final RMSNorm.
3. **Start** with random weights in the language model, sequences of 64K tokens and sparse attention. Raise the learning rate over 2,000 steps.
4. **Watch** the loss at every step. After a spike or a fault, go back to the last good checkpoint.
5. **Unfreeze** the encoder at 28 trillion tokens, at a smaller rate than the rest, and start the decay.
6. **Lengthen** the sequences to a million tokens at 34 trillion.
7. **Hold** the final rate from 40 trillion tokens to 45 trillion.
8. **Judge** the base model with tests written as text to continue, and by bits per byte on texts it can't have seen.

### Formulas

```text
step(T)  = T / (100.6 × 10⁶)                    T is the number of tokens read
x        = (T − 28 × 10¹²) / (12 × 10¹²)        how far the decay has come, 0 to 1
rate(T)  = 2.6 × 10⁻⁵ + 2.34 × 10⁻⁴ × (1 + cos(π·x)) / 2
sequences per step = 100.6 × 10⁶ / length       1,535 of 65,536, or 96 of 1,048,576
operations = 6 × active parameters × T          2 for the forward pass, 4 for the backward
extra time = 0.2 × s                            if Anticipatory Routing is on for a share s
```

*Calculated from the reported values. The cosine is the usual one, which the report names but doesn't write out. The 6 is the usual rule of thumb, and it counts only the parameters that work on a token.*

### Changed since V4

| | V4-Flash | V4.1-Flash |
|---|---|---|
| Data | 32 trillion tokens | 45 trillion tokens, with pictures |
| Batch | Raised to 75.5 million, then fixed | 100.6 million from the first step |
| Learning rate | 2.7 × 10⁻⁴, falling to 2.7 × 10⁻⁵ near the end | 2.6 × 10⁻⁴, falling to 2.6 × 10⁻⁵, then level |
| Sequences | 4K, 16K, 64K, 1M | 64K, then 1M |
| Attention | Full for the first trillion tokens, then sparse after a short stage for the indexer | Sparse from the first step |
| Drafting module | Trained with the model, at a loss weight of 0.3, then 0.1 | Trained afterwards ([chapter 28](28-dspark-drafting-ahead.md)) |
| Stability | Spikes, met with clamps and Anticipatory Routing | None reported, clamps kept |

*Reported in V4 §4.2.2 and §4.2.3, and in V4.1 §1, §2.1, §4.2.1 and §4.2.2.*

## The reader's check

This check works out the size of the run and compares it with an outside estimate.

You need:

- the data, 45 trillion tokens, and the batch, 100.6 million tokens
- the parameters that work on each token in training, 16 billion ([chapter 16](16-the-whole-model.md))
- 6 operations for each of those parameters and each token

1. How many steps does the run take?
2. How many operations does it take in all, and in one step?
3. What's the learning rate at 31 trillion tokens, a quarter of the way through the decay?

Try it before reading on.

1. 45 × 10¹² ÷ (100.6 × 10⁶) ≈ 447,316 steps.
2. 6 × 16 × 10⁹ × 45 × 10¹² = 4.32 × 10²⁴ operations. Epoch AI gives 4.3 × 10²⁴. One step takes 9.7 × 10¹⁸.
3. x = 0.25 and cos(π ÷ 4) = 0.707, so the rate is 2.6 × 10⁻⁵ + 2.34 × 10⁻⁴ × 1.707 ÷ 2 ≈ 2.26 × 10⁻⁴. After a quarter of the decay, 87% of the peak rate is left.

**A second check.** Put V4.1's compute into the two curves DeepSeek published in 2024. The learning rate comes out at 0.3118 × (4.32 × 10²⁴)^(−0.125) ≈ 2.6 × 10⁻⁴, which is the rate V4.1 used. The batch comes out at 0.2920 × (4.32 × 10²⁴)^0.3271 ≈ 33 million tokens, a third of V4.1's.

The match may be luck. The curves come from much smaller runs with ordinary dense models, and the report doesn't say they were used. For V4-Flash they give 2.8 × 10⁻⁴ against the 2.7 it used, and for V4-Pro 2.3 × 10⁻⁴ against 2.0. A trend stretched this far tells you where to start testing, and not where to stop.

## What isn't public

- **Hardware, time and cost.** Two kinds of GPU are named, without their numbers, the length of the run or its price.
- **The trials.** The report doesn't say which sizes and settings were tried, or how the batch, the learning rate and the points of change were chosen.
- **The course of the loss.** There's no plot of it. Neither is there a count of interruptions, or a word on whether Anticipatory Routing was in use.
- **The details of each change.** The unfrozen encoder's learning rate isn't given, nor whether the move to a million tokens was sudden or gradual, nor whether the mix of data changed on the way.
- **The base model.** Its scores are published, but not its weights, so nobody outside DeepSeek can repeat or extend the tests.

## Next

The base model continues text. To become an assistant, it first needs a fixed way to tell a question from an answer, and its own thinking from both. [Chapter 22](22-what-the-model-reads-and-writes.md) opens the part on post-training with that format: the special tokens and the layout of every prompt the model reads.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §1, §2.5, §3.1.1, §4.2.1, §4.2.2, §4.3, Figure 6, Table 1 | The schedule, the batch, the frozen encoder, the clamps, training without instability, and the base model's scores | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §4.2.2, §4.2.3, §4.3 | V4's schedules, its loss spikes, Anticipatory Routing, and V4-Flash compared with V3.2 | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §1 | V3's GPU hours and their price | `deepseek2024v3` |
| [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954), §3.1 | The curves for the best batch size and learning rate | `deepseek2024llm` |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), §1 | Tokens for each parameter, as a yardstick for the length of the run | `hoffmann2022chinchilla` |
| [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162), §1, §2.1 | Noise in the gradient, and when a larger batch stops paying off | `mccandlish2018largebatch` |
| [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), §3.3.4, §3.4.1, §3.4.2 | A batch that grows, long sequences at the end, and a count of failures | `grattafiori2024llama3` |
| [Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://arxiv.org/abs/2408.14158), §VII-A | Checkpoints every five minutes | `an2024fireflyer` |
| [The Smol Training Playbook: The Secrets to Building World-Class LLMs](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Ablations and what they cost, WSD, and kinds of spikes | `benallal2025smol` |
| [DeepSeek V4.1 Flash (model database entry)](https://epoch.ai/models/deepseek-v4-1-flash) | An outside estimate of the compute | `epoch2026v41` |
| [Change Log](https://api-docs.deepseek.com/updates/) | The kinds of GPU | `deepseek2026changelog` |
| [Megatron-LM pull request #7224](https://github.com/NVIDIA/Megatron-LM/pull/7224) | The speed of V4.1's text model on GB300 GPUs | `megatron2026v41` |
| [DeepSeek-V4-Flash-Base (model repository)](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) | The nearest public base model | `deepseek2026v4flashbase` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `config.json` | `deepseek2026v41flash1214` |
