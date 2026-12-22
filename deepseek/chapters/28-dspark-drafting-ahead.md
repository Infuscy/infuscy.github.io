# 28. DSpark: drafting ahead

*Part VI, Serving. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

Writing an answer is slow, because the whole network has to run once for every token. **DSpark** is a small network beside the main one that guesses five tokens ahead. The main network checks these guesses in one go, and keeps the ones that pass. This chapter shows how the guessing works, and why the answers stay as good as without it.

**New to this?** Read [chapter 3](03-predicting-the-next-token.md) for how a token is drawn from the network's probabilities, and [chapter 26](26-running-the-model.md) for how answers are written in steps.

**Already know how guesses are checked?** Skip to [The drafter](#the-drafter), then go to [the blueprint page](#the-blueprint-page).

## The problem

A network can read thousands of tokens in one pass, but it writes only one. Each new token depends on the one before, so the passes have to wait for each other.

This also leaves the GPUs badly used. Much of a pass is fixed effort that hardly depends on the number of tokens, such as loading the experts from memory ([chapter 26](26-running-the-model.md)). DeepSeek's measurements for V4.1 show it. A pass with 96 tokens takes about 11 milliseconds. One with six times as many takes only 19 (calculated from the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L309-L316)).

So there's room for more tokens in each pass. But which ones, if the next token isn't known yet? They have to be guessed, and that raises three questions:

- **Correctness.** How can a guess be checked so that the model's answers don't change?
- **Speed.** Who can guess well in a small part of the time?
- **Cost.** A wrong guess takes up room in the pass. How many are worth checking?

## How it works

The first two subsections explain the method, which works with any model. The others follow DeepSeek's use of it, from V3's single guess to V4.1's five.

### Guess and check

The trick is to turn writing into reading. Suppose someone hands the network the next five tokens of its answer. It can read them all in one pass. At each place, it also calculates how probable every possible next token is. So one pass is enough to see whether it would have written these tokens itself.

In **speculative decoding**, this someone is a small network, the **drafter**. One round goes like this:

1. The drafter guesses a few tokens. They're called **drafts**.
2. The main network reads them in one pass.
3. The drafts are checked from left to right, and those that pass are kept.
4. The first that fails is replaced by a token from the main network. Everything after it is thrown away.

Figure 28.1 shows such a round, in which one pass gives four tokens.

![Figure 28.1. One round in four rows, for the answer The cat sat. In row 1, the drafter guesses five tokens in one pass: on, the, warm, mat and and. Row 2 gives each draft's chance to be kept, with a bar: 97%, 92%, 65%, 40% and 14%. In row 3, the main network checks the first four drafts in one pass. On, the and warm pass, and mat fails. The fifth draft wasn't sent, because its chance was too low. In row 4, the three drafts that passed are kept, and the main network puts its own token, roof, in the place of mat. So the answer goes on with on the warm roof: four new tokens from one pass of the main network.](figures/28-1-one-round.svg)

*Figure 28.1. One round of drafting, with example numbers.*

If all drafts pass, the main network adds one token of its own, since it has already worked out the probabilities for that place. So a round always gives at least one token, just like a pass without drafts.

### Why the answers don't change

If the model always wrote its most probable token, checking would be simple. A draft would pass if it was that token. But tokens are usually drawn at random ([chapter 3](03-predicting-the-next-token.md)). Then the check compares two probabilities for the draft: the main network's and the drafter's ([Leviathan and others, §2.3](https://arxiv.org/html/2211.17192v2#S2.SS3)).

- **The main network's is at least as high:** the draft passes.
- **It's lower:** the draft passes only some of the time. With 30% against 60%, it's half of the time.
- **The draft fails:** the new token is drawn only from those that the main network likes better than the drafter did.

An example with just two tokens, A and B, shows that this works. The main network wants A in 70% of the cases and B in 30%. The drafter proposes each of them half of the time:

| Draft | How often | What happens |
|---|---|---|
| A | 50% | It always passes |
| B | 30% | It passes, as 30 ÷ 50 of the drafts with B do |
| B | 20% | It fails, and A takes its place |

In the end, A comes out in 70% of the cases and B in 30%, exactly as the main network wanted. The same can be proved for any two networks ([Chen and others, §4.2](https://arxiv.org/html/2302.01318v1#S4.SS2)). A bad drafter costs time, but never quality.

### From one guess to five

DeepSeek-V3 already had a drafter: one extra layer that guesses one token ahead. It was trained together with the main network, because learning to look further ahead can make the main network better too ([Gloeckle and others, §1](https://arxiv.org/html/2404.19737v1#S1)). Its guesses passed 85 to 90% of the time, and V3 wrote 1.8 times as fast ([V3 report, §5.4.3](https://arxiv.org/html/2412.19437v2#S5.SS4.SSS3)). V4 came out with the same design ([V4 report, §2.1](https://arxiv.org/html/2606.19348v1#S2.SS1)).

Why not guess more? There are two difficulties:

- **Guessing one by one takes time.** Each guess needs the one before it, so five guesses take five runs of the drafter ([DSpark, §2.2](https://arxiv.org/html/2607.05147v1#S2.SS2)).
- **Checking takes room.** When V4's service was busy, always checking three or five drafts lowered the total output ([DSpark, §5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)).

DSpark was made to solve both. Two weeks after V4's preview came out, it replaced the old drafter in DeepSeek's service. With the same total output, users of V4-Flash then got their answers 60 to 85% faster ([DSpark, §5.4](https://arxiv.org/html/2607.05147v1#S5.SS4)). V4.1 came with it from its first release.

### The drafter

V4.1's drafter has three layers. They're built like the main network's, but each has only 128 experts, 3 of them active, and there are no long-range entries. With 14.2 billion parameters, the drafter makes up 2% of the model. Figure 28.2 shows what goes in and what comes out.

![Figure 28.2. A diagram that runs from top to bottom in five columns, one for each place. At the top are the inputs: the last token of the answer, roof, and four placeholders marked with a question mark. They go into the drafter, a wide box with 3 layers that handles all five places in one pass. From the left, it also gets vectors of the main network from just before layers 37, 38 and 39, joined into one for each of the last 128 tokens. Below, the main network's head gives a set of scores for each place. The drafts are drawn from left to right: and, fell, asleep, a full stop, and The. Orange arrows lead from each draft to the scores of the next place. They stand for the Markov head, through which each draft changes the next scores. The last row shows each draft's chance to be kept, with example numbers: 88%, 61%, 52%, 41% and 20%.](figures/28-2-drafter-dataflow.svg)

*Figure 28.2. How the drafter guesses five tokens.*

**It builds on what the main network has worked out.** For each of the last 128 tokens, it gets the main network's vectors from just before layers 37, 38 and 39 ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1267-L1269)). By then, the main network has done nearly all of its thinking. The drafter only has to look a little further.

**It guesses all five tokens in one pass.** Its input is the last token of the answer and four placeholders that mean *not known yet* ([code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1131-L1138)). The five places are worked out at the same time, so five guesses take hardly longer than one. This idea comes from an earlier drafter called [DFlash](https://arxiv.org/abs/2602.06036).

The main network's own head then scores the vocabulary for each place, so the drafter needs no large head of its own.

### Guesses that fit together

Guessing everything at once has a weakness. Suppose someone has said thank you. The answer could begin with *of course* or with *no problem*. So the drafter finds *of* and *no* equally likely for the first place, and *course* and *problem* for the second. Neither place knows what the other one takes. Half of the drafts will be *of problem* or *no course* ([DSpark, §3.1](https://arxiv.org/html/2607.05147v1#S3.SS1)).

DSpark adds a small step against this, the **Markov head**. It's a table that says which tokens tend to follow which. First the draft for the first place is drawn. Then its row of the table is added to the scores for the second place, the second draft is drawn, and so on. After *of*, the score of *course* goes up, and that of *problem* goes down.

A full table would hold 129,280 × 129,280 numbers, almost 17 billion. DSpark uses two narrow ones of 129,280 × 256 and multiplies one row with the other table when it's needed. That's so little work that taking the places one by one hardly matters.

DeepSeek tested this with three smaller models. In each round, 16 to 18% more tokens came out than with DFlash ([DSpark, §4.2](https://arxiv.org/html/2607.05147v1#S4.SS2)). The paper sums it up in a heading: "A Little Autoregression Goes a Long Way" ([DSpark, §4.3.2](https://arxiv.org/html/2607.05147v1#S4.SS3.SSS2)). Autoregression means that each token depends on the ones before.

### How sure is each guess?

Some guesses are nearly certain, like the closing bracket in a program. Others are a gamble, like the next word of a story. The **confidence head** tells them apart. It has only 5,376 parameters. For each draft, it gives the chance that it passes, provided that all drafts before it did ([DSpark, §3.2.1](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS1)).

A draft is useful only if all earlier ones pass as well. So the chances have to be multiplied. If each of the five drafts passes in 90% of the cases, the fifth is kept in only 0.9 × 0.9 × 0.9 × 0.9 × 0.9 = 59%.

Networks tend to be too sure of themselves. So DeepSeek corrects the values after training, on examples set aside for this. Then, of all drafts with a chance of 70%, about 70% are really kept.

### How many to check

Every draft that's checked makes the pass a little longer, for all answers in it. DeepSeek's measurements follow a simple rule, to within about 5%: a pass takes 9 milliseconds, plus 1 for every 60 tokens (calculated).

So one more draft costs a sixtieth of a millisecond. Is it worth that? It depends on what the GPU would write in this time anyway:

- **On a quiet GPU with 16 answers**, that's 0.08 tokens. Even a draft with a chance of 10% is worth checking.
- **On a busy GPU with 96 answers**, it's 0.31 tokens. The same draft would now cost the others more than it brings.

DSpark's scheduler makes this comparison in every round. It sorts the drafts of all answers by their chance to be kept. Then it adds them to the pass, the best ones first, for as long as the expected output per second goes up ([DSpark, §3.2.2](https://arxiv.org/html/2607.05147v1#S3.SS2.SSS2)). Figure 28.3 shows the outcome for four answers. On the quiet GPU, 18 of the 20 drafts are checked, and on the busy one 14.

![Figure 28.3. A table of four answers with five drafts each, and each draft's chance to be kept. Program code: 98, 95, 90, 87 and 81%. A calculation: 95, 84, 75, 60 and 45%. A chat: 80, 48, 34, 17 and 10%. A story: 50, 20, 10, 4 and 1%. Dark blue cells are worth checking both with 16 and with 96 answers per GPU. Light blue ones, such as the chat's fourth and fifth draft, are worth it only with 16 answers. Grey ones, the last two drafts of the story, never are. Two columns on the right count the drafts checked. With 16 answers per GPU it's 5, 5, 5 and 3, so 18 of 20. With 96 it's 5, 5, 3 and 1, so 14.](figures/28-3-verification-choice.svg)

*Figure 28.3. Which drafts are worth checking. Calculated, with example chances.*

With 60 answers on each GPU, V4.1 checks 3.6 of the 5 drafts on average, and writes 5% more than if it checked them all. With 96 answers, it checks 3.2 and gains 11% ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L309-L316)).

There's one trap. Suppose the scheduler looked at the whole draft before deciding about its first token. Then tokens with a promising continuation would get through more often than the main network wants, and the answers would change after all. So in DeepSeek's service, the number of drafts for a pass is set beforehand, from the values of two rounds earlier ([DSpark, §5.2](https://arxiv.org/html/2607.05147v1#S5.SS2)).

### Training the drafter

V3's drafter learned together with the main network. V4.1's comes later. When pre-training is finished, the main network is frozen, and only the drafter learns. During post-training, it goes on learning beside the main network, to keep up with its changes. But nothing of this flows back into the main network ([V4.1 report, §2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)).

What does it learn? Mainly to give each token the same probability as the main network does. The closer the two are, the more drafts pass. This has a weight of 0.9 in the training, and guessing the right token only 0.1. At the same time, the confidence head learns how often drafts pass. The first places in a draft count more than the later ones, because nothing after a failed draft is used ([DSpark, §3.3](https://arxiv.org/html/2607.05147v1#S3.SS3)).

It's worth keeping the drafter up to date, because it also speeds up the training itself. In reinforcement learning, the model has to write a huge number of answers ([chapter 25](25-training-agents-at-scale.md)).

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting | Value | What it does | Status |
|---|---|---|---|
| `num_nextn_predict_layers` | 3 | Layers of the drafter | In the code |
| `dspark_block_size` | 5 | Tokens guessed in a round | In the code |
| `dspark_target_layer_ids` | [37, 38, 39] | Main layers whose inputs the drafter gets | In the code |
| `dspark_noise_token_id` | 128799 | The placeholder for a token that isn't known yet | In the code |
| `dspark_markov_rank` | 256 | Width of the Markov head's two tables | In the code |
| `dspark_n_routed_experts` | 128 | Experts in each of its layers | In the code |
| `dspark_num_experts_per_tok` | 3 | Experts that each token is sent to | In the code |
| `sliding_window` | 128 | Tokens that the drafter looks back | In the code |

The placeholder has no token of its own. Its number is that of `<｜System｜>`, which opens the instructions of a chat ([chapter 22](22-what-the-model-reads-and-writes.md)).

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| The drafter | Three layers with windows of 128 tokens | V4.1 §2.4.3 |
| Its training | After pre-training with the main network frozen, then beside it in post-training | V4.1 §2.4.3 |
| Drafts in a round | 5 | Q&A, Speculative decoding |
| Tokens from a round, if all drafts are checked | 3.29 | Q&A, Speculative decoding |
| Tokens from a round, if fewer are checked | 3.20 | Q&A, Speculative decoding |

*Q&A* stands for the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1), followed by the heading to look under. It doesn't say whether the token that the main network adds is counted. The paper on DSpark counts it, so this chapter does too.

### Checking all drafts or fewer

| Answers per GPU | Drafts checked | Tokens from a round | Output, compared with checking all 5 |
|---|---|---|---|
| 16 | 4.44 | 3.24 | −1.5% |
| 32 | 3.65 | 3.17 | +1.6% |
| 48 | 3.94 | 3.26 | +3.6% |
| 60 | 3.58 | 3.21 | +5.4% |
| 72 | 3.24 | 3.12 | +6.7% |
| 96 | 3.24 | 3.15 | +11.0% |

*Reported in the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L309-L316), for groups of 64 GPUs and prompts from a public collection of chats, maths and programs.*

### Order of steps

One round, for all answers in the batch:

1. **Collect** the main network's vectors from before layers 37, 38 and 39, averaged over the 4 copies, for the tokens kept in the last round.
2. **Join** the three vectors of each token, shorten them to 5,120 numbers, and add them to the drafter's windows.
3. **Guess.** Run the drafter's 3 layers on the last token and 4 placeholders, and score the vocabulary for each place.
4. **Draw** the drafts from left to right. Add the Markov head's row for the token before to the scores of each place.
5. **Rate** each draft with the confidence head, and multiply the chances from left to right.
6. **Choose** the best drafts of all answers, up to the number set for this pass.
7. **Check** them in one pass of the main network, together with the last token of each answer.
8. **Keep** the drafts that pass, and add one token from the main network.
9. **Clear** the cache entries of the drafts that failed. For this, each window has room for 6 more tokens than it needs ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L245)).

When a prompt is read, the drafter only fills its windows. The upper half of the main network reads no more than the end of a prompt ([chapter 9](09-reading-with-half-the-network.md)), but the drafter doesn't look back any further.

### Formulas

```text
scores of place k     = head(h_k) + W1[token k − 1] × W2           W1, W2: the two narrow tables
chance of draft k     = sigmoid(w · [h_k, W1[token k − 1]])        w: 5,120 + 256 numbers
chance to be kept     = product of the chances of drafts 1 to k
chance that x passes  = min(1, p(x) / q(x))                        p: main network, q: drafter
new token if x fails  = drawn from max(0, p − q), scaled to a sum of 1
tokens from a round   = 1 + sum of the chances to be kept, over the drafts checked
output per second     = tokens from the round, over all answers / time of the round
```

The paper's formula for training, with its standard weights:

```text
loss of place k       = 0.1 × cross-entropy + 0.9 × |q − p| + 1.0 × confidence loss
weight of place k     = exp(−(k − 1) / 5)
aim for the chance    = 1 − |q − p| / 2                            summed over the vocabulary
```

### Changed since V4

| | V4 at its release | V4.1 |
|---|---|---|
| Layers of the drafter | 1 | 3 |
| Tokens guessed in a round | 1 | 5 |
| Trained | Together with the main network | Afterwards, without changing it |
| Drafts checked | The one there is | As many as pay off |

## The reader's check

How much does drafting bring? This check takes a GPU that writes 60 answers.

You need:

- drafts that each pass in 80% of the cases, if the ones before them did
- the rule from above: a pass takes 9 milliseconds, plus 1 for every 60 tokens

1. How many tokens does a round with five drafts give on average?
2. How many tokens does the GPU write per second, without drafts and with five for each answer?

Try it before reading on.

1. One token is certain. The five drafts are kept in 80%, 64%, 51%, 41% and 33% of the cases. Together that's 1 + 0.80 + 0.64 + 0.51 + 0.41 + 0.33 = 3.69 tokens.
2. Without drafts, a pass has 60 tokens and takes 10 milliseconds. That makes 6,000 tokens per second. With five drafts, it has 360 tokens and takes 15 milliseconds, but gives 60 × 3.69 = 221 tokens. That's about 14,800 per second, 2.5 times as many.

**A second check.** On DeepSeek's test, a round gave 3.29 tokens with all five drafts checked. How often did each draft pass, if all places were equal? With 75%, the sum is 1 + 0.75 + 0.56 + 0.42 + 0.32 + 0.24 = 3.29. So it's about three in four.

## What isn't public

- **Why these sizes.** The drafter has 128 experts per layer, with 3 active. DeepSeek doesn't say what else it tried.
- **How V4.1's drafter was trained.** The paper gives formulas and standard weights. The data and the length of the training aren't given. The program [DeepSpec](https://github.com/deepseek-ai/DeepSpec) shows how DeepSeek trains drafters for smaller models from other makers. NVIDIA has written a [recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) for V4.1's own drafter, which starts it afresh next to the frozen main network. But its confidence head reads normalised vectors, unlike the released one. And whether training stays stable at full size still has to be tested, NVIDIA says.
- **How many drafts pass in daily use.** The numbers come from one collection of prompts. They may be higher for programs and lower for chats.
- **The gain for V4.1's users.** The 60 to 85% were measured with V4-Flash. DeepSeek hasn't compared V4.1 with a version that guesses only one token.
- **The newest drafter.** DeepSeek's own service uses a slightly newer one, and says that the difference is small ([deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md?plain=1#L320)).

## Next

The model is built, trained and running. How good is it? [Chapter 29](29-measuring-the-model.md) looks at how DeepSeek and others have measured it.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib). Links to code in this chapter point to fixed versions of each file, so later updates can't move the lines.

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.4.3 | The drafter and its training | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §2.1 | V4's first drafter | `deepseek2026v4` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §5.4.3 | V3's drafter, and how often its guesses passed | `deepseek2024v3` |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The settings, and the path through the drafter | `deepseek2026v41flash1214` |
| [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147), §2.2, §3.1, §3.2.1, §3.2.2, §3.3, §4.2, §4.3.2, §5.2, §5.4 | How DSpark works, how it's trained, and its results with V4 | `cheng2026dspark` |
| [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md) | Measurements with V4.1 | `deepseek2026deployqa` |
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), §2.3 | The rule for checking a draft | `leviathan2022speculative` |
| [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318), §4.2 | The proof that the answers don't change | `chen2023speculative` |
| [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737), §1 | Why learning to look ahead helps the main network | `gloeckle2024mtp` |
| [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) | Guessing all places in one pass | `chen2026dflash` |
| [DeepSpec: a full-stack codebase for training and evaluating speculative decoding algorithms](https://github.com/deepseek-ai/DeepSpec) | A public program for training drafters | `deepseek2026deepspec` |
| [Train a DSpark Drafter for Speculative Decoding (NeMo AutoModel documentation)](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dspark-speculative-decoding) | A recipe for V4.1's drafter, and its limits | `nvidia2026dsparkrecipe` |
