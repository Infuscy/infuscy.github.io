# 28. DSpark: drafting ahead

*Part VI, Serving. First draft, 20 December 2026. Chapters are linked directly; [the outline](../outline.md) gives each one's longer summary.*

Every token DeepSeek-V4.1-Flash-1214 writes needs a pass through its 552-billion-parameter main network. Guessing ahead can put several tokens behind one pass, if a small drafter proposes them and the main model checks them together. This chapter explains DSpark, V4.1's drafter: three blocks that score five draft positions in one pass, a small head that orders the guesses, a confidence score and a scheduler that choose how many to check under load, and training that keeps the drafter's gradient out of the main network.

**New to this?** Read from the top. It uses the attention and mixture-of-experts layers of [chapter 7](07-smaller-entries.md) and [chapter 12](12-experts.md), the residual copies of [chapter 13](13-the-residual-stream.md) and the decode step of [chapter 26](26-running-the-model.md), and recalls each term where it first appears.

**Already know speculative decoding?** Start at [the three-block drafter](#the-three-block-drafter), or at [the blueprint page](#the-blueprint-page). The first shows what DSpark reads and how five positions become drafts and confidence scores; the second gathers the settings, counts, steps and formulas.

## The problem

A coding agent works through a repository one model call at a time. When a call writes an answer, each **decode** step gives the model the prompt, its earlier output and a cache of attention states, and it writes one token. DeepSeek-V4.1-Flash-1214 has 552 billion backbone parameters, of which the report counts 8 billion active per token during prefill and 16 billion during decode ([V4.1 report, §4.2.1](https://arxiv.org/html/2609.19969v1#S4.SS2.SSS1)). One token's arithmetic is modest; the cost is that the steps are serial, because token *n* + 1 needs token *n*.

A **drafter** breaks that seriality. A smaller model proposes the next several tokens; the **target**, the main model, scores them all in one forward pass. If the guesses follow the target's distribution, most are accepted and one pass yields several tokens. At the first rejection, the target draws its own token there and later drafts are discarded. Under stochastic sampling the rule is exact in distribution, not an approximation ([Leviathan et al., §2.3](https://arxiv.org/html/2211.17192v2#S2.SS3)).

Three costs decide whether it pays: the drafter must be cheaper than the pass it saves; rejected drafts spend target work that could serve other requests in a batch; and the drafter must keep pace with a target that changes during post-training.

- **A drafter that is parallel and coherent.** A fully parallel drafter predicts every position from the same context, so later positions ignore earlier sampled tokens. The DSpark paper calls this suffix decay and gives the example "of problem" from "of course" and "no problem" ([DSpark, §3.1](https://arxiv.org/html/2607.05147v1#S3.SS1)). A fully autoregressive drafter avoids that but pays a pass per token.
- **A verifier that spends capacity where it pays.** Acceptance varies by position and domain: code and mathematics accept more than open chat ([DSpark, §3.2](https://arxiv.org/html/2607.05147v1#S3.SS2)). Rejected drafts cost little under light load and take capacity from other requests under heavy load.
- **A drafter trained for the model being served.** V3 and V4 trained multi-token prediction heads jointly with the backbone ([V3 report, §2.2](https://arxiv.org/html/2412.19437v2#S2.SS2); [V4 report, §2.1](https://arxiv.org/html/2606.19348v1#S2.SS1)). V4.1 trains DSpark after pre-training with the backbone frozen, then beside post-training without its gradient entering the backbone ([V4.1 report, §2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)).

DSpark is V4.1's answer to these costs. The method comes from the DSpark paper; 1214 supplies the shapes and counts.

## How it works

Figure 28.1 follows one round in four bands: draft, score, verify and accept. Its confidences are illustrative.

![Figure 28.1. One DSpark round in four numbered bands, with illustrative confidences and not to scale. Band 1, Draft: an anchor box A is followed by five draft boxes B, C, D, E and F, labelled x1 to x5. Band 2, Score: five confidence bars, c1 = 0.95, c2 = 0.90, c3 = 0.60, c4 = 0.40 and c5 = 0.20; the first three are blue and kept (ℓ = 3), the last two pale orange and dropped. Band 3, Verify: one target pass checks A and the kept B, C and D; B and C are accepted, D is rejected, and E and F are grey and hatched as not checked. The first rejection ends the prefix and the target supplies a corrected token. Band 4, Accept: the three new tokens are B, C and D*, the last orange as the target's correction; anchor A came from the previous round. A footer notes that if all five drafts had been accepted, a bonus token would make six new tokens, the maximum. These are illustrative values, not DSpark measurements.](figures/28-1-one-round.svg)

*Figure 28.1. One DSpark round with illustrative confidences: five drafts, three checked, two accepted and a corrected third token.*

### One target pass, several guesses

The rule that makes guesses safe is **speculative sampling** ([Leviathan et al., §2.3](https://arxiv.org/html/2211.17192v2#S2.SS3); [Chen et al., §4.2](https://arxiv.org/html/2302.01318v1#S4.SS2)). Let *q*(*v*) be the draft's probability of token *v* and *p*(*v*) the target's. A draft *x* is accepted with probability min(1, *p*(*x*) ÷ *q*(*x*)); on rejection the target draws a replacement from the normalised max(0, *p* − *q*). Acceptance runs left to right; the first rejection discards later drafts. If all *K* drafts pass, the target's distribution after the last supplies a **bonus token**. A round emits at least one and at most *K* + 1 tokens: accepted drafts plus one target token.

The test is lossless. A token drawn from *q* is accepted with probability *q*(*x*) · min(1, *p*(*x*) ÷ *q*(*x*)) = min(*p*(*x*), *q*(*x*)); corrections from max(0, *p* − *q*) fill the rest, so the emitted token has distribution *p*. The expected acceptance rate at a position is Σ_v min(*p*, *q*) = 1 − ½ Σ_v |*p* − *q*|, one minus the total variation distance, which DSpark's confidence head learns. The argument assumes sampling from *q*; greedy decoding matches the target's argmax instead. The paper uses temperature 1.0 ([DSpark, §4.1](https://arxiv.org/html/2607.05147v1#S4.SS1)).

Speed depends on the ratio. If drafting and verification take *T*_draft and *T*_verify and a round yields *τ* tokens, latency per token is (*T*_draft + *T*_verify) ÷ *τ*. Under independent acceptance at rate *α*, *K* drafts have expected length 1 + *α* + … + *α*ᴷ = (1 − *α*ᴷ⁺¹) ÷ (1 − *α*) ([Leviathan et al., §3.1](https://arxiv.org/html/2211.17192v2#S3.SS1)); each further position adds *α*ᴷ expected tokens. [The reader's check](#the-readers-check) uses *α* = 0.8.

Verification is parallel, but not free: the target processes the anchor and drafts as a batch of queries. The DSpark paper makes engine steps per second a function of that batch size ([DSpark, §3.2.2](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS2)), so the best number of drafts is not a constant.

### What V3 and V4 did with MTP

DeepSeek's earlier drafters were **multi-token prediction**, or MTP, heads ([Gloeckle et al.](https://arxiv.org/abs/2404.19737)). V3 arranged them as a chain ([V3 report, §2.2](https://arxiv.org/html/2412.19437v2#S2.SS2)). At depth *k*, a module concatenates the normalised hidden state from depth *k* − 1 with the embedding of the token *k* positions later, projects the pair to the model width, runs one Transformer block and reads the shared output head. The losses are cross-entropies at each depth, averaged and scaled by *λ*. V3 sets depth *D* = 1 ([V3 report, §4.2](https://arxiv.org/html/2412.19437v2#S4.SS2)). They train jointly with the backbone, mainly to improve it rather than speed inference ([V3 report, §2.2](https://arxiv.org/html/2412.19437v2#S2.SS2)).

V3 reports 85% to 90% acceptance for the second token and 1.8 times throughput when the module is used for speculation ([V3 report, §5.4.3](https://arxiv.org/html/2412.19437v2#S5.SS4.SSS3)). Its loss weight is 0.3 for the first 10 trillion tokens and 0.1 for the remaining 4.8 trillion ([V3 report, §4.2](https://arxiv.org/html/2412.19437v2#S4.SS2)). V4 adopts V3's configuration unchanged ([V4 report, §2.1](https://arxiv.org/html/2606.19348v1#S2.SS1)): V4-Flash and V4-Pro both use depth 1, with loss weight 0.3 and 0.1 from the start of learning-rate decay ([V4 report, §4.2.1](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS1), [§4.2.2](https://arxiv.org/html/2606.19348v1#S4.SS2.SSS2)).

One extra token is cheap to verify and easy to accept. A chain of MTP heads is not: each depth runs after the previous one. The DSpark paper reports that production stayed at one step because static multi-token drafters such as MTP-3 and MTP-5 strictly degraded aggregate throughput under high concurrency, so that baseline stayed at MTP-1 ([DSpark, §5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)).

V4.1 omits the MTP module during backbone pre-training and trains DSpark in a dedicated stage after pre-training; DSpark then continues training beside post-training to accelerate online serving and rollout generation for RL and OPD ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)). DSpark is not an MTP head with extra depth: it is a separate drafter against a backbone that is frozen at first and later moves under its own objective.

### The three-block drafter

DSpark's draft backbone is a **block-parallel** Transformer that reads features from the target. DFlash established the pattern: concatenate hidden states from several target layers, project them to the draft width and inject them as keys and values into every draft layer, so a block of future positions can be predicted in one pass ([DFlash](https://arxiv.org/abs/2602.06036); [DSpark, §2.2](https://arxiv.org/html/2607.05147v1#S2.SS2)). DSpark keeps that structure and changes its inputs and output layer ([DSpark, §3.1](https://arxiv.org/html/2607.05147v1#S3.SS1)).

The features are the attention inputs of layers 37, 38 and 39, not their outputs. Each is the mean of the four mHC residual copies; the three 5,120-number vectors are concatenated to 15,360, projected by `main_proj` to 5,120 and normalised by `main_norm` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1264-L1269), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1114-L1117)). That vector is the context each DSpark block reads. Other drafters use other layers: DeepSpec's Qwen3-14B configuration lists 1, 10, 19, 28 and 37 ([configuration](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_14b.py#L11-L16)); 1214 lists 37 to 39.

Each of the three DSpark blocks is a full Transformer block at the backbone's width, with attention, a mixture-of-experts feed-forward network and mHC ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1103-L1123)):

- **Attention reads a sliding window of 128 target tokens plus the five draft positions.** There is no compressed KV store or sparse indexer; the configuration sets each drafter layer's compression ratio to 0 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1034-L1037)).
- **Each feed-forward layer has 128 routed experts, chooses 3 per token and adds one shared expert.** The routed counts come from `get_moe_config`; the shared expert follows the backbone's mixture-of-experts code ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L142-L149), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L888-L889)).
- **Three blocks carry four copies of the draft stream through mHC.** Norms, gates and mixing match the backbone's; no Engram table sits in these blocks, and the draft stream is text only.

The context enters through attention. `DSparkAttention` projects it to keys and values and keeps a ring cache of 128 entries; it also projects the five draft positions and appends them ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1034-L1069)). During prefill the layer only fills the cache; during decoding it writes the new anchor's entry and attends over the window and the five positions. The five positions attend to one another, so their hidden states share information, but none can condition on sampled tokens yet.

The drafter borrows the target's embedding and language-model head: every DSpark block's `embed` and `head` are the backbone's matrices ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1210-L1216)). Its own parameters are the three blocks, input projection and norm, final norm, Markov head and confidence head: 14,225,362,530, or 1.86% of the 763,205,315,794 in the 1214 checkpoint (calculated), counted from the shard headers in [chapter 16](16-the-whole-model.md).

Figure 28.2 draws the dataflow and the three heads the next sections explain: the shared language-model head, the Markov head and the confidence head.

![Figure 28.2. The DSpark drafter and its heads as a dataflow, not to scale. On the left, three pale blue boxes for the attention inputs of target layers 37, 38 and 39, each 5,120 numbers and the mean of four mHC copies, are concatenated into 15,360 numbers, projected by main_proj to 5,120 and normalised to H_ctx. Below, a draft-input box holds the anchor at position 1 and four copies of token 128,799, embedded by the shared embedding into five vectors of 5,120 numbers and copied four times for mHC. A bus carries H_ctx into the three DSpark blocks; the draft inputs enter block 1. Each block has window attention over 128 target tokens plus five draft positions, 128 routed experts with 3 chosen and one shared, and mHC, with no Engram or compressed KV path. Hidden states h1 to h5 emerge at the top. On the right, the shared LM head gives base logits U1 to U5; the orange Markov head of rank 256 adds a bias from the previous token through W1 and W2 and samples x1 to x5 left to right from x0; the orange confidence head combines h_k and the Markov embedding into 5,376 inputs and outputs c_k; a grey scheduler box holds prefix survival a_j and chooses a verification length ℓ of at most 5. Pale blue marks target features and hidden states, green shared backbone weights and orange DSpark's new sequential heads.](figures/28-2-drafter-dataflow.svg)

*Figure 28.2. How three DSpark blocks turn target features and five input positions into base logits, sampled drafts and confidence scores, not to scale.*

### Five logits in one pass, a dependence at a time

DSpark's draft backbone takes five input slots: the anchor token and four copies of token ID 128,799, the configuration's `dspark_noise_token_id` ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1131-L1138), [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L145-L155)). The shared embedding makes 5 × 5,120 numbers, copied four times for mHC. The three blocks compute hidden states *h*_1 to *h*_5 in one pass.

The shared language-model head maps them to five vectors of **base logits**, *U*_1 to *U*_5, one per position ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1140-L1148)). This is the parallel stage. A base logit at position *k* cannot depend on the token that will be sampled at *k* − 1; the five logits alone would be a fully parallel drafter of DFlash's kind.

DFlash reads logits only from mask positions after an anchor. DSpark makes the anchor itself the first prediction slot, so five inputs, anchor plus four placeholders, give five draft logits rather than four ([DSpark, §3.1](https://arxiv.org/html/2607.05147v1#S3.SS1)). In the 1214 code every draft position attends to all five ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1022-L1031)); sampled drafts begin to depend on one another in the next part.

The **Markov head** adds that dependence with one bias vector per position. It is an embedding *W*₁ of 129,280 rows by 256 numbers and a projection *W*₂ from 256 back to 129,280 logits ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1080-L1089)). At position *k*, the previous token *x*_(k−1), the anchor *x*_0 for *k* = 1, selects row *W*₁[*x*_(k−1)]; *W*₂ turns it into a bias added to *U*_k. A softmax gives *p*_k(*v*) = softmax(*U*_k(*v*) + *B*_k(*x*_(k−1), *v*)), and the draft samples *x*_k left to right. The bias sees only the immediately preceding token.

The code loops over the five positions, adding the previous token's projection and sampling the next ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1149-L1157)); at temperature 0 it takes argmax. The loop is sequential but small: a 256-number lookup and a 256 → 129,280 projection per position. Hence **semi-autoregressive**: a parallel, expensive backbone and a cheap sequential head. The paper measures its latency at 0.2% to 1.3% of a round over DFlash for block sizes 4 to 16 at batch size 128 ([DSpark, §4.3.2](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS2)).

### The confidence head and prefix survival

The drafter can propose five tokens; whether to check all five needs a probability for each position. DSpark's **confidence head** is one linear projection of the hidden state *h*_k and the Markov embedding *W*₁[*x*_(k−1)]. It concatenates 5,120 + 256 = 5,376 inputs and maps them to one logit. The DSpark paper applies a sigmoid to that logit to give *c*_k in (0, 1) ([DSpark, §3.2.1](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1)); the 1214 reference implementation returns the raw logit without applying a sigmoid ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1092-L1100)).

The value is conditional: the probability that draft *k* survives, given that all earlier drafts survived. By the chain rule, the probability that the first *j* drafts all survive is *a*_j = *c*_1 *c*_2 … *c*_j, the **prefix survival**. The scheduler uses that cumulative product, not *c*_j alone: a high *c*_4 is worth little if *c*_1 is low.

The training label is analytic. For the draft distribution *p*ᵈ and target distribution *p*ᵗ, the probability that a token drawn from the draft passes acceptance is 1 − ½ Σ_v |*p*ᵈ(*v*) − *p*ᵗ(*v*)| ([DSpark, §3.2.1](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1)). The paper labels this target with a star and trains the sigmoid output against it with binary cross-entropy; the label is soft, not a 0 or 1 from an actual acceptance ([DSpark, §3.3](https://arxiv.org/html/2607.05147v1#S3.SS3)). Because the draft distribution includes the Markov bias, the label is conditional on the prefix presented. The code detaches it ([loss](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L152-L181)).

Raw confidences discriminate but are overconfident: on Qwen3-4B, ROC-AUC is 0.81 to 0.90 and expected calibration error 3% to 8% ([DSpark, §4.3.3](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS3)). DSpark applies **Sequential Temperature Scaling**, or STS, on held-out validation data. At each position *k* from 1 to 5 it grid-searches one temperature for the cumulative product up to *k*, keeping earlier temperatures fixed, to minimise that product's calibration error. After STS the average error is about 1% ([DSpark, §3.2.1](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1), [§4.3.3](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS3)).

The absolute numbers matter because the scheduler multiplies them by a throughput table; an overconfident *c*_k would make a cheap draft look more valuable than it is ([DSpark, §3.2.1](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1)). The 1214 code has the head but no sigmoid call, calibration step or temperature fields, and the paper publishes no fitted temperatures; see [What isn't public](#what-isnt-public).

### Verification length is a throughput decision

The cost of checking drafts is not fixed per accepted token. The paper treats the choice of *ℓ*_r, the verification length for request *r*, as a batch-level optimisation ([DSpark, §3.2.2](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS2)). The inputs are each request's confidences *c*_(r,1) to *c*_(r,5), the prefix survivals *a*_(r,j), and a table SPS(*B*): the engine's steps per second for a verification pass of *B* tokens, profiled once at engine initialisation. For *R* requests, the pass has *B* = Σ_r (1 + *ℓ*_r) tokens and expected accepted count *τ* = Σ_r (1 + the sum of *a*_(r,j) for *j* from 1 to *ℓ*_r). The objective is *Θ* = *τ* · SPS(*B*).

Marginal gains give a greedy solution. Extending request *r* from *j* − 1 to *j* adds *a*_(r,j) expected tokens, and *a*_(r,j) ≤ *a*_(r,j−1), so gains fall along a prefix. With *B* fixed, taking the globally largest survival probabilities would automatically keep each request's prefix. To choose *B*, Algorithm 1 sorts candidates by *a*_(r,j), admits them one at a time, recomputes *Θ* and stops when *Θ* stops rising. The paper notes this is globally optimal when *Θ* is unimodal in the admitted set, which assumes a smooth capacity curve ([DSpark, §3.2.2](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS2)).

Losslessness adds a constraint. Admission of token *k* must not depend on *x*_k or on any later token; otherwise tokens followed by confident continuations would be admitted more often and the output distribution would change. Appendix A gives a two-token counterexample: with *p* = (0.7, 0.3) and *q* = (0.5, 0.5), letting admission depend on the first token's value yields (0.85, 0.15) rather than (0.7, 0.3) ([DSpark, Appendix A](https://arxiv.org/html/2607.05147v1#A1)). The Markov confidence makes the danger concrete, since *c*_(k+1) depends on *x*_k. The early stop keeps Algorithm 1 non-anticipating: it never evaluates a candidate whose confidence depends on a token not yet admitted ([DSpark, §3.2.2](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS2)).

Production breaks both assumptions: steps per second fall in steps, and CUDA-graph replay needs the next batch size before the current step finishes. The paper uses confidence outputs from two steps earlier to set the capacity *K*, while current candidates fill that budget by top-K on their actual survival scores. This preserves the non-anticipating property and allows an unconstrained search over historical capacity ([DSpark, §5.2](https://arxiv.org/html/2607.05147v1#S5.SS2)). DeepInfer's helper gives each sequence one query token and allocates the rest by the largest cumulative products of previous confidence rates ([code](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L70-L115)); `DEEPINFER_ENABLE_MTP_VARLEN=1` enables it, and `DEEPINFER_USE_NEXTN_DECODE` defaults to 5 ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L20-L24)).

Figure 28.3 uses illustrative confidences and an assumed SPS curve; the best uniform prefix length is three at high load and five at low load.

![Figure 28.3. Two panels of illustrative scheduler arithmetic, not measurements. The left panel plots expected tokens per round, 1 + the sum of prefix survival probabilities, against draft positions verified from 0 to 5: a steady acceptance of 0.9 ends at 4.69 tokens at position 5, the confidence profile of Figure 28.1 ends at 3.56, and a steady 0.6 ends at 2.38. The right panel plots expected throughput, total expected accepted tokens times engine steps per second, for 32 identical requests with the Figure 28.1 profile. The x-axis is the verification batch B from 32 to 192 tokens, with the per-request length ℓ from 0 to 5 below it. A solid blue busy-engine curve assumes SPS 2.0, 2.0, 1.9, 1.7, 1.4 and 1.0 steps per second and peaks at 180.5 tokens per second at B = 128 (ℓ = 3); a dashed green light-load curve with SPS 2.0 throughout reaches 228.1 at B = 192 (ℓ = 5). The SPS values are assumptions, not measurements.](figures/28-3-verification-choice.svg)

*Figure 28.3. Expected tokens against verification length, and an illustrative scheduler choice at two engine loads; every value is illustrative, not measured.*

DeepInfer's deployment Q&A gives a measured version on Open-PerfectBlend: dynamic verification cuts verified drafts per step from 5.00 to 3.2 to 4.4, while accepted length moves from 3.29 to 3.20 and throughput rises 4% to 7% at about 60 concurrent sequences per rank ([DeepInfer Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L299-L317)). These are DeepSeek's own EP64/DP64 figures.

### Training after pre-training, beside post-training

V4.1 trains DSpark in two settings. After backbone pre-training it trains only DSpark and keeps the backbone frozen ([V4.1 report, §2.1](https://arxiv.org/html/2609.19969v1#S2.SS1), [§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)). During post-training it continues to train DSpark alongside the backbone, without propagating the DSpark objective's gradients into the backbone ([V4.1 report, §2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)). "Frozen backbone" thus has two meanings: in the dedicated stage the whole target is fixed; in post-training the backbone moves under its own losses, and DSpark rides on those changes. The report says this keeps DSpark able to accelerate online serving and rollout generation for RL and OPD.

The DSpark paper says the target is frozen throughout training, and the draft shares and freezes the target's embedding and output head; only the backbone drafter, the sequential block and the confidence head are trained ([DSpark, §3.3](https://arxiv.org/html/2607.05147v1#S3.SS3)). DeepSpec's open Qwen3 and Gemma code follows this: `set_embedding_head_trainable(False)` is called when the draft is built, and the training step receives cached target hidden states, not a target model ([code](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py#L283), [trainer](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/trainer/dspark_trainer.py#L24-L38)). DeepSpec is an open recipe for other targets, not DeepSeek's V4.1 training code. Its Qwen3-14B configuration uses five draft layers, block size 7, learning rate 6e−4, 10 epochs and batch 512 ([configuration](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_14b.py#L11-L45)); those are not V4.1's settings.

The objective has three weighted terms ([DSpark, §3.3](https://arxiv.org/html/2607.05147v1#S3.SS3)). Cross-entropy trains the draft on the target token. A distribution-matching term penalises the L1 distance between draft and target distributions; the paper writes it as a sum of L1 norms, while the acceptance target uses half that distance. A confidence term is binary cross-entropy between *c*_k and its soft acceptance label. The paper uses weights 0.1, 0.9 and 1.0. Each term at position *k* is weighted by exp(−(*k* − 1) ÷ *γ*), where the paper's *γ* is the block length: 7 in its main experiments and 5 for DSpark-5. DeepSpec's open Qwen3-14B configuration uses the same three weights and block size 7, with a separate position-decay parameter `loss_decay_gamma` set to 4.0 ([configuration](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_14b.py#L27-L31), [loss](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/loss.py#L25-L37)).

At inference the Markov bias uses the sampled previous token; in training the open code feeds the true previous token, so all five positions are supervised at once ([code](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/modeling/dspark/qwen3/modeling.py#L473-L493)).

For scale, the paper communicates target hidden states before the language-model head and packs sampled anchors into dense batches with token-level indices ([DSpark, §5.1](https://arxiv.org/html/2607.05147v1#S5.SS1)). V4.1's data, optimiser, learning rate and step count are not reported.

### What DSpark buys and where it stops

Controlled comparisons use Qwen3-4B, 8B, 14B and Gemma4-12B, five-layer dense DSpark drafters and a seven-position block, trained on Open-PerfectBlend prompts and evaluated at temperature 1.0 ([DSpark, §4.1](https://arxiv.org/html/2607.05147v1#S4.SS1)). All drafters are retrained in the same framework, against Eagle3 (autoregressive) and DFlash (parallel). Across the three Qwen3 sizes, DSpark's macro-average accepted length is 30.9%, 26.7% and 30.0% higher than Eagle3's, and 16.3%, 18.4% and 18.3% higher than DFlash's ([DSpark, §4.2](https://arxiv.org/html/2607.05147v1#S4.SS2)). For Qwen3-4B the averages are 5.57 on mathematics, 5.12 on code and 3.49 on chat, including the target's bonus token.

Position-wise acceptance explains the gain. At position 1 a deep parallel drafter can beat a shallow autoregressive one: DFlash starts at 0.88 against 0.81 on mathematics and 0.72 against 0.53 on chat. Deeper in the block independence hurts: DFlash's conditional acceptance falls from 0.87 to 0.78 on code and 0.72 to 0.63 on chat, while Eagle3's rises from 0.53 to 0.74 on chat. DSpark keeps the high first-position acceptance, 0.93 on mathematics, and the Markov head keeps later positions from decaying as fast ([DSpark, §4.3.1](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS1)). A two-layer DSpark outperforms a five-layer DFlash at block size 7 ([DSpark, §4.3.2](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS2)).

Those are offline results on other model families with a different drafter: five dense layers rather than three mixture-of-experts blocks, block 7 rather than 5. The production results are not V4.1's either. DSpark-5 ran against MTP-1 in the V4-Flash preview and V4-Pro preview serving systems. At matched aggregate throughput, per-user generation is reported 60% to 85% faster for V4-Flash and 57% to 78% faster for V4-Pro; at 80 tok/s/user for V4-Flash, aggregate throughput is 51% higher. At 120 tok/s/user the baseline is near its capacity limit and the nominal gap is 661%, which the paper treats as an extended frontier rather than a typical speed-up; V4-Pro's figures are +52% at 35 tok/s/user and a nominal 406% at 50. At fewer than 200 concurrent requests for V4-Flash and 150 for V4-Pro, the scheduler allocates 4 to 6 verification tokens per request against MTP-1's static 2; the average falls as concurrency rises ([DSpark, §5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)).

The V4.1 report introduces DSpark into V4.1-Flash but gives no accepted-length or serving comparison. The 1214 configuration repeats the design, and its reference inference code includes only the drafter's forward path: the README says generation is plain autoregressive sampling, and a file comment says nothing calls `forward_spec` outside its self-test ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/README.md#L4-L9), [code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L129-L136)). DeepInfer advertises DSpark and variable-length verification ([DeepInfer README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L24)). The architecture is therefore verifiable in the 1214 files; the sources here contain no separate gain measurement for V4.1-Flash or 1214.

The paper's own limitation is the fixed cost of drafting five positions: the parallel backbone runs before the scheduler knows whether any draft will be accepted, so a low-acceptance request still pays for all five ([DSpark, §5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)). The scheduler trims verification, not that upfront cost.

## The blueprint page

This page covers the 1214 DSpark settings, the drafter's counts, one decoding round and the scheduler's objective. It uses `config.json` and `inference/config.json` for settings, `inference/model.py` for mechanics and the DSpark paper for what the code does not implement.

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting in `config.json` | Value | What it sets | Status |
|---|---|---|---|
| `num_nextn_predict_layers` | 3 | DSpark blocks after the 40-layer backbone; called `n_mtp_layers` in the inference file | Reported, and in the code |
| `dspark_block_size` | 5 | Draft positions per round; the largest verifiable prefix | Reported, and in the code |
| `window_size` | 128 | Target tokens visible to each DSpark attention layer, plus the five drafts | Reported, and in the code |
| `dspark_target_layer_ids` | 37, 38, 39 | Backbone layers whose attention inputs feed the drafter | In the code |
| `dspark_markov_rank` | 256 | Width of the Markov head's embedding and bias | Reported, and in the code |
| `dspark_n_routed_experts` | 128 | Routed experts in each DSpark block | In the code |
| `dspark_num_experts_per_tok` | 3 | Routed experts chosen per draft token; `dspark_n_activated_experts` in the inference file | In the code |
| `n_shared_experts` | 1 | Shared expert in each DSpark block, as in the backbone | In the code |
| `dspark_noise_token_id` | 128,799 | Placeholder token ID in the four non-anchor draft inputs | In the code |
| `vocab_size` | 129,280 | Rows of the shared embedding and LM head, and of the Markov matrices | In the code |

*From public `config.json` under `text_config` and `inference/config.json`, with aliases in the table ([public config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L145-L155), [inference config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json#L6-L40)). Blocks, positions and window are reported in V4.1 §2.4.3; the Markov rank is in DSpark §3.1; the rest is only in the configuration and code.*

### What the drafter holds

| Part | Shape | Parameters | Stored as |
|---|---|---|---|
| Attention, 3 blocks | 126,617,408 each | 3 × 126,617,408 = 379,852,224 | FP8; norms BF16; sinks FP32 |
| Routed experts, 3 × 128 | 35,389,440 each | 3 × 128 × 35,389,440 = 13,589,544,960 | FP4 |
| Shared experts, 3 | 35,389,440 each | 3 × 35,389,440 = 106,168,320 | FP8 |
| Gates, 3 | 128 × 5,120 and two 128-value biases | 3 × 655,616 = 1,966,848 | BF16 weights, FP32 biases |
| Block norms, 6 | 5,120 each | 6 × 5,120 = 30,720 | BF16 |
| mHC, 3 blocks | 2 × 24 × 20,480, plus 2 × 24 and 2 × 3 | 3 × 983,094 = 2,949,282 | FP32 |
| Input projection and norm | 5,120 × 15,360; 5,120 | 78,643,200 + 5,120 = 78,648,320 | FP8; norm BF16 |
| Final norm | 5,120 | 5,120 | BF16 |
| Markov head | 129,280 × 256 and 256 × 129,280 | 2 × 33,095,680 = 66,191,360 | BF16 |
| Confidence head | 5,376 × 1, no bias | 5,376 | BF16 stored, FP32 computed |
| **In all** | | **14,225,362,530** | |

*Calculated from the code's shapes. Each block's attention is the backbone's 126,617,408; the shared embedding and head, 2 × 661,913,600, are borrowed and not added. Gates include text and image biases. The total matches [chapter 16](16-the-whole-model.md) and Hugging Face's 14.2 billion.*

### Values DeepSeek reports

| Value | Reported | Where |
|---|---|---|
| Macro-average accepted-length gain over Eagle3 (Qwen3-4B, 8B, 14B) | 30.9%, 26.7%, 30.0% | DSpark §4.2 |
| Macro-average accepted-length gain over DFlash (Qwen3-4B, 8B, 14B) | 16.3%, 18.4%, 18.3% | DSpark §4.2 |
| Sequential-head latency over DFlash, block 4 to 16 | 0.2% to 1.3% of a round | DSpark §4.3.2 |
| Per-user speed at matched aggregate throughput, V4-Flash preview; V4-Pro preview | 60% to 85% faster; 57% to 78% faster | DSpark §5.4 |
| Aggregate throughput at 80 tok/s/user (V4-Flash preview); 35 (V4-Pro preview) | 51% higher; 52% higher than MTP-1 | DSpark §5.4 |
| Verification budget at moderate concurrency, against MTP-1's static 2 | 4 to 6 tokens per request, below 200 (Flash) or 150 (Pro) concurrent requests | DSpark §5.4 |
| Fixed-5 vs dynamic verification, Open-PerfectBlend | verified drafts 5.00 to 3.2 to 4.4; accepted length 3.29 to 3.20; +4% to 7% at about 60 sequences per rank | DeepInfer Q&A, Speculative decoding |

*Offline figures use Qwen3 and Gemma4 targets, five-layer drafters and block 7; deployment figures are DSpark-5 on V4-Flash and V4-Pro previews, not V4.1-Flash or 1214. DeepInfer figures use its EP64/DP64 data.*

### Order of steps

Status: steps 1 to 6, plus the head and raw logit in step 7, are in the code, from `Transformer.forward`, `Transformer.forward_spec`, `DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead` and `DSparkConfidenceHead` in `inference/model.py`. The sigmoid and STS calibration in step 7 are reported in DSpark §3.2.1. Steps 8 to 10 are reported in DSpark §2.1 and §3.1 to §3.2.2; the 1214 reference generator has no scheduler or verification loop.

1. **Prefill the window cache.** The target records the attention inputs of layers 37 to 39, averages the four mHC copies, concatenates 3 × 5,120, projects with `main_proj` and normalises. Each DSpark block writes its last 128 positions into its key-value ring; no drafts are returned.
2. **Generate the anchor.** A target decode pass emits the next token and records its features; each DSpark block writes the anchor's key and value into its ring.
3. **Fill five input slots.** Embed the anchor in slot 1 and token 128,799 in slots 2 to 5; copy the five vectors into four mHC streams.
4. **Run the three blocks.** Each block attends from all five draft positions to the 128-token window and the five positions, then applies its mixture of experts and mHC.
5. **Read five base logits.** The shared LM head maps the five hidden states to *U*_1 to *U*_5 in one pass.
6. **Add Markov bias and sample.** For *k* = 1 to 5, add *W*₁[*x*_(k−1)] *W*₂ to *U*_k, take the softmax and sample *x*_k; *x*_0 is the anchor.
7. **Score the five positions.** The confidence head concatenates *h*_k with the Markov embedding and projects to a raw logit. The paper applies a sigmoid to give *c*_k and calibrates it with STS to give *a*_j in production; the reference code stops at the raw logit.
8. **Choose verification lengths.** The scheduler maximises *τ* · SPS(*B*) from *a*_(r,j) and the throughput table; in production capacity comes from scores two steps earlier.
9. **Verify the chosen prefix.** The target scores the anchor and chosen drafts in one pass, accepts the longest prefix, supplies a corrected token at the first rejection or a bonus token if all pass.
10. **Commit and repeat.** Append the accepted drafts and target token, update caches and begin again.

The same steps as formulas, where *p* and *q* are the target and draft distributions, *U*_k the base logit vector, *x*_0 the anchor, *c*_k a confidence, *a*_j its cumulative product, *ℓ*_r the request's verification length, *B* the batch, SPS(*B*) the engine steps per second, and *τ* the expected accepted tokens:

```text
accept x with probability        min(1, p(x) ÷ q(x))
on rejection, resample from      norm(max(0, p − q))
if all K drafts pass             sample a bonus from the next target distribution
tokens emitted per round         1 + accepted drafts       (1 ≤ emitted ≤ K + 1)

DSpark draft at position k       p_k(v) = softmax(U_k(v) + B_k(x_(k−1), v))
Markov bias                      B_k(a, ·) = W1[a] W2                 rank 256
confidence                       c_k = sigmoid(w · [h_k; W1[x_(k−1)]])
confidence target                c_k* = 1 − ½ ‖p_k^d − p_k^t‖_1
prefix survival                  a_j = c_1 × c_2 × … × c_j             a_1 ≥ a_2 ≥ … ≥ a_5
expected tokens, request r       τ_r = 1 + Σ_(j=1)^(ℓ_r) a_(r,j)
batch tokens                     B = Σ_(r=1)^R (1 + ℓ_r)
expected throughput              Θ = (Σ_(r=1)^R τ_r) · SPS(B)

independent case, p = 0.8        E[tokens] = Σ_(j=0)^K p^j = (1 − p^(K+1)) ÷ (1 − p)
five drafts, K = 5               E[tokens] = 3.68928      accepted drafts = 2.68928
```

The first group is the acceptance rule, the second DSpark's draft distribution and confidence, the third the scheduler's objective. The independent case belongs to the reader's check; the block leaves out the training losses and calibration search.

### Changed since V4

| | V4 | V4.1-Flash |
|---|---|---|
| Drafter | MTP depth 1: one sequential block with a projection and shared embedding and head | DSpark: three 128-expert mixture-of-experts blocks, a Markov head and a confidence head |
| Drafting | One chain of MTP modules, each combining the previous hidden state with the next token's embedding | Parallel base logits, then a Markov bias from the previous sampled token; left-to-right sampling |
| Target features | The main model's representation at the token's position (V3's first depth) | Attention inputs of layers 37 to 39, averaged, concatenated and projected |
| Verification budget | MTP-1 baseline with a static 2-token budget (DSpark paper) | 0 to 5 drafts per request from calibrated confidence and SPS; the average falls with load |
| Training | Jointly with the backbone; MTP loss weight 0.3, then 0.1 from the start of learning-rate decay | Dedicated stage after pre-training, backbone frozen; then alongside post-training without gradients into the backbone |

*Reported in V4 §2.1, §4.2.1, §4.2.2; V4.1 §2.1, §2.4.3; DSpark §3.1 to §3.3, §5.4; layer choices are in the 1214 code and configuration. V4 follows V3 §2.2.*

## The reader's check

Work out the expected number of new tokens from one round of DSpark's five-position draft plus target verification, in tokens, if each draft token is accepted independently with probability 0.8 and the target's own token is counted. All five are checked; a rejection at *j* discards *j* to 5; every round emits one target token.

You need:

- Five drafts *x*_1 to *x*_5, checked in one pass; their acceptance tests are independent, each passed with probability 0.8.
- A rejected draft ends the round; the target supplies the corrected token there and later drafts are discarded.
- If all five are accepted, the target supplies one bonus token from the next distribution.
- Accepted length includes the target's token, as in DSpark's Table 1 ([DSpark, §4.2](https://arxiv.org/html/2607.05147v1#S4.SS2)).

Try it before reading on.

| Part | Working | Tokens |
|---|---|---|
| Target's token | 1 | 1 |
| Draft 1 accepted | 0.8 | 0.8 |
| Draft 2 accepted | 0.8² = 0.64 | 0.64 |
| Draft 3 accepted | 0.8³ = 0.512 | 0.512 |
| Draft 4 accepted | 0.8⁴ = 0.4096 | 0.4096 |
| Draft 5 accepted | 0.8⁵ = 0.32768 | 0.32768 |
| **One round** | 1 + 0.8 + 0.64 + 0.512 + 0.4096 + 0.32768 | **3.68928** |

*Calculated under the independent-acceptance convention stated above; the target's token is included.*

Expected accepted drafts are 0.8 + 0.64 + 0.512 + 0.4096 + 0.32768 = 2.68928; with the target's token the total is 3.68928, about 3.7 (calculated). This is Leviathan et al.'s expected length with *α* = 0.8 and *γ* = 5: (1 − 0.8⁶) ÷ (1 − 0.8) = 3.68928 ([§3.1](https://arxiv.org/html/2211.17192v2#S3.SS1)). It includes the target's token, as DSpark does ([§4.2](https://arxiv.org/html/2607.05147v1#S4.SS2)). The outline's "about 3.7" therefore holds under this convention; excluding the target's token would give 2.68928.

The 0.8 is stipulated, not measured. DSpark's positions are not independent: the Markov head makes position *k*'s distribution depend on *x*_(k−1), so acceptance differs by position, which is why there is a confidence head. And the scheduler may check fewer than five. DSpark's own seven-position results, bonus included, are 5.57 on mathematics, 5.12 on code and 3.49 on chat for Qwen3-4B ([§4.2](https://arxiv.org/html/2607.05147v1#S4.SS2)); DeepInfer reports 3.29 accepted length for fixed-5 on Open-PerfectBlend ([Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L299-L317)). The number 3.7 establishes arithmetic and convention, not a measured DSpark speed.

**A second check.** One routed expert has 3 × 5,120 × 2,304 = 35,389,440 parameters. The three blocks hold 3 × 128 routed and 3 shared experts, so 387 × 35,389,440 = 13,695,713,280. Attention adds 3 × 126,617,408 = 379,852,224. The rest adds 149,797,026: gates 1,966,848, block norms 30,720, mHC 2,949,282, input projection and norm 78,648,320, final norm 5,120, Markov head 66,191,360 and confidence head 5,376, each worked out in [the blueprint table](#what-the-drafter-holds). The sum is 14,225,362,530, which matches [chapter 16](16-the-whole-model.md)'s shard-header count. The shared embedding and language-model head, 2 × 129,280 × 5,120 = 1,323,827,200, are borrowed and not counted; the gate total includes both 128-value biases per block ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L807-L809)).

## What isn't public

- **Why the three blocks use 128 routed experts and choose 3.** The configuration gives those values. The report describes three Transformer blocks with a sliding attention window of 128, but gives no expert counts, and neither says why these counts were chosen ([V4.1 report, §2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3), [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json#L145-L155)). The paper's ablations vary depth and proposal length for dense Qwen3 and Gemma4 drafters, not the production mixture-of-experts drafter's expert counts ([DSpark, §4.3.2](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS2)). The single shared expert follows the backbone's code ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L888-L889)).
- **Any DSpark acceptance or speed measurement for V4.1-Flash or 1214.** The V4.1 report publishes no accepted length, acceptance rate or throughput comparison for the drafter. The DSpark paper's offline tables use Qwen3 and Gemma4 targets, block 7 and five-layer dense drafters; its deployment figures are DSpark-5 on V4-Flash and V4-Pro previews against MTP-1 ([DSpark, §4.1](https://arxiv.org/html/2607.05147v1#S4.SS1), [§5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)). The 1214 reference generator does not run speculation ([README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/README.md#L4-L9)); DeepInfer supports it, but its dynamic-versus-fixed table is on Open-PerfectBlend ([Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md#L299-L317)).
- **The dedicated training run's data and hyperparameters.** The report names the stage and the frozen backbone but gives no data, token count, optimiser, learning rate, batch size, step count or loss weights for V4.1. The paper's weights 0.1, 0.9 and 1.0, its decay and STS come from other targets; DeepSpec's Qwen3-14B configuration is an open recipe for a different target and architecture ([configuration](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/config/dspark/dspark_qwen3_14b.py#L11-L45), [DSpark, §3.3](https://arxiv.org/html/2607.05147v1#S3.SS3)).
- **The scheduler's cost table, calibration and production limits.** The paper says SPS(*B*) is profiled once at engine initialisation and STS temperatures are fitted on held-out validation data, but gives no table, temperatures, validation set or capacity threshold ([DSpark, §3.2.1](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1), [§3.2.2](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS2)). The 1214 configuration has no calibration fields and the reference code has no scheduler. DeepInfer exposes switches, a top-K kernel, and a confidence-head temperature defaulting to 1.0; it applies a sigmoid with that temperature ([environment](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/environ.py#L143-L153), [confidence head](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/mtp/dflash.py#L62-L84)). It publishes no profiling data or fitted temperatures ([README](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L20-L24), [kernel](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py#L70-L115)).
- **How DSpark is kept aligned during post-training.** V4.1 says DSpark trains alongside the backbone without gradients into it, letting it accelerate serving and RL/OPD rollouts ([§2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)). It does not say at which post-training stages this happens, how often DSpark updates, or how it is refreshed as the policy changes. The gradient's direction is reported; the schedule and data are not.

## Next

Under the chapter's 80% assumption, one round of five drafts plus the target's token yields 3.69 tokens, and the blueprint makes that convention explicit. Whether DSpark delivers such gains for a given model is empirical, and benchmark tables are the next evidence to examine. [Chapter 29](29-measuring-the-model.md) looks at what DeepSeek's reported scores show, how effort and scaffold change them, and what outside tests add.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.1, §2.4.3, §4.2.1 | DSpark design, omitted MTP, training stages, model settings | `deepseek2026v41` |
| [DSpark paper](https://arxiv.org/abs/2607.05147), §2.1 to §2.2, §3.1 to §3.3, §4.1 to §4.3, §5.1 to §5.4, Appendix A | Verification, drafter, heads, calibration, scheduler, training, experiments, deployment | `cheng2026dspark` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.1, §4.2.1, §4.2.2 | Inherited MTP design, depth and loss weight | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §2.2, §4.2, §5.4.3 | Sequential MTP modules, depth, loss weight, acceptance | `deepseek2024v3` |
| [1214 repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), `inference/model.py`, `inference/config.json`, `config.json`, `inference/README.md`, `tokenizer.json` | Drafter code, settings, counts, reference generation, token ID | `deepseek2026v41flash1214` |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer), `README.md`, `schedule_mtp_varlen.py` | Variable-length switches, confidence-ranked top-K allocation | `deepseek2026deepinfer` |
| [DeepInfer deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md), Speculative decoding | Scheduler in production; fixed-5 against dynamic verification | `deepseek2026deployqa` |
| [DeepSpec](https://github.com/deepseek-ai/DeepSpec), `README.md`, `config/dspark/dspark_qwen3_14b.py`, `deepspec/modeling/dspark/`, `deepspec/eval/dspark/` | Open training recipe: losses, weighting, teacher forcing, frozen embedding and head | `deepseek2026deepspec` |
| [Leviathan et al., 2023](https://arxiv.org/abs/2211.17192), §2.3, §3.1, §3.2 | Speculative sampling, expected tokens, acceptance rate | `leviathan2022speculative` |
| [Chen et al., 2023](https://arxiv.org/abs/2302.01318), §4.2 | Modified rejection sampling, 1 to K + 1 tokens | `chen2023speculative` |
| [Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737) | Multi-token prediction background | `gloeckle2024mtp` |
| [DFlash](https://arxiv.org/abs/2602.06036) | Parallel block-diffusion drafter that DSpark modifies | `chen2026dflash` |
