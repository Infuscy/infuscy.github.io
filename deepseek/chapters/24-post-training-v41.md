# 24. Post-training V4.1

*Part V, Post-training. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 23](23-learning-from-rewards.md) explained three ways to learn after the main run: from examples, from scores and from a teacher. This chapter puts them together as DeepSeek does. Many models are trained, each for one kind of task, and then a single student learns from all of them. On the way, the model also learns to think more or less when a number in its instructions says so.

**New to this?** Read [chapter 23](23-learning-from-rewards.md) first, for the words policy, reward, advantage and distillation.

**Already know GRPO and on-policy distillation?** Read [One number for effort](#one-number-for-effort) and [One token or the whole list](#one-token-or-the-whole-list), then go to [the blueprint page](#the-blueprint-page).

## The problem

A model like V4.1 has to do many things well: maths, programming, long tasks with tools, plain conversation, good writing. Teaching all of that brings three problems:

- **Skills compete.** A step that improves the model's maths can make its writing worse. Each area also has its own judges, and works best with its own settings.
- **Answers grow.** The reward is for being right, and more thinking makes that more likely. So the model learns to think at length, even about a question that needs a quick answer.
- **Runs reach a limit.** The tasks are many and slow, and one run of RL can only go so far.

DeepSeek's solution has no new algorithm in it. The report is plain about that: "we refrain from introducing novel post-training algorithms" ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). It says that nearly all gains came from better and more varied tasks, which are the subject of [chapter 25](25-training-agents-at-scale.md). This chapter covers the recipe around them.

The report describes that recipe briefly and gives almost no settings. V4's report explains more, and V4.1's builds on it. So this chapter says for each part which of the two it comes from.

## How it works

The recipe has three stages: SFT, then RL, then on-policy distillation, or **OPD** ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)). Figure 24.1 shows how they fit together.

![Figure 24.1. A diagram that runs from left to right. On the left is the base model. Arrows lead from it to five rows, one for each area: maths, programming, tasks with tools, writing, and more areas. In every row, a model first copies examples, which is SFT, and then tries answers and learns from scores, which is GRPO. Each row ends in a teacher, drawn as an orange dot. Over 40 teachers take part in V4.1. On the right is a single blue box, the student. In step 1 it writes an answer, which goes to the teacher of that area. In step 2 the teacher sends back how likely it finds every token. In step 3 the student moves closer to the teacher.](figures/24-1-pipeline.svg)

*Figure 24.1. Many teachers, one student. The four areas shown are examples.*

### Specialists first

For V4, DeepSeek trained a separate model for each area, a **specialist**. Each one started with SFT. GRPO followed, with questions and judges chosen for its area ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). V4's report doesn't list the areas, but V3.2's does. It names maths, programming, logic, general tasks with tools, programming with tools and search with tools, next to writing and general questions ([V3.2 report, §3](https://arxiv.org/html/2512.02556v1#S3)).

This way of working has two practical advantages:

- **Every area keeps its own settings.** For maths, V3.2 did better with a weak leash or none at all ([V3.2 report, §3.1](https://arxiv.org/html/2512.02556v1#S3.SS1)). The leash is [chapter 23's](23-learning-from-rewards.md#ppo-small-steps) charge for moving away from the reference.
- **Every area moves at its own speed.** A specialist can be tested, dropped or trained again, and the others don't change.

### Who judges

Where a program can check the result, it does. Every task made for V4.1 comes with its own way of checking ([V4.1 report, §5.1.1](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS1)).

A letter or a piece of advice can't be checked like that. For those, V4 gave up reward models that only return a number. Its judge is a **generative reward model**. That's a language model that reads the answer together with a list of criteria, a **rubric**, and writes down its reasoning before it scores. Two choices stand out ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)):

- **The judge is the model itself.** The same network writes answers and judges them.
- **Judging is trained too.** It's one more skill that RL improves, and it needs only a few examples marked by people.

An earlier DeepSeek paper shows how such a judge can work. First it writes down what a good answer to this question should do ([the paper, §3.1](https://arxiv.org/html/2504.02495v3#S3.SS1)). Then it holds the answer against that, and only then it scores. Asking several times and combining the scores makes the result more reliable ([§4](https://arxiv.org/html/2504.02495v3#S4)).

V4.1's report doesn't say how answers like these are judged.

### Runs that are merged

With the algorithm settled, V4.1 grew two other things: the amount of RL, and the number of scaffolds. A **scaffold** is the program around the model that runs its tools and hands back the results. Scores on programming tasks kept rising with more steps, both in one scaffold and across several ([V4.1 report, §5.1.2](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS2)).

To get further than one run can, DeepSeek uses **merging**. Several runs train side by side, with different scaffolds or settings. Their parameters are then combined into one model, and the next round of runs starts from it.

The report doesn't say how the parameters are combined. The simplest way is an average, number by number. Olmo 3 is an open example: its fine-tuned model is a weighted average of two runs with different learning rates ([Olmo 3, §4.2.2](https://arxiv.org/html/2512.13961v2#S4.SS2.SSS2)).

### One number for effort

V4 had three modes: no thinking, high and max. DeepSeek trained separate specialists for them, with a different price for length in each ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). V4.1 has a number instead, from 1 to 100, the **effort**. It stands in a line at the start of the prompt, as [chapter 22](22-what-the-model-reads-and-writes.md#how-hard-to-think) shows. What the number means is learned during RL ([V4.1 report, §5.1.4](https://arxiv.org/html/2609.19969v1#S5.SS1.SSS4)):

1. The model answers each question several times at each of a few effort levels.
2. Answers to the same question at the same level form a group. They're compared only with each other.
3. An answer's score is its result, less a price for the tokens it spent on thinking. The price depends on the level.

```text
score = result − min(C_max, k(b) × tokens / L_norm)
k(b)  = k₀ × exp(−(b − b_min) / τ)
```

Here b is the effort, and b_min is the lowest level used in training. At that level, L_norm tokens cost k₀. Each time the effort rises by τ, the price falls to 37%, or 1/e. No answer can lose more than C_max.

DeepSeek hasn't published its constants, so the example below uses made-up ones: levels 25, 50, 75 and 100, τ = 50, and a price of 0.5 for 10,000 tokens at level 25. A right answer earns 1 and a wrong one 0. The model can think briefly and be right half of the time, or think at length and be right 80% of the time:

| Effort | Price of 10,000 tokens | Average score with 2,000 tokens | Average score with 10,000 tokens |
|---|---|---|---|
| 25 | 0.50 | **0.40** | 0.30 |
| 50 | 0.30 | 0.44 | **0.50** |
| 75 | 0.18 | 0.46 | **0.62** |
| 100 | 0.11 | 0.48 | **0.69** |

*Calculated, with example values. The better choice at each level is in bold.*

At 25, brief thinking wins. From 50 on, thinking at length wins, and by a growing margin. One set of parameters learns both habits, because the number in the prompt says which price applies.

There's a trap here. In [chapter 23](23-learning-from-rewards.md#grpo-compare-answers-to-the-same-question), GRPO divides each advantage by the spread of its group. Say that four answers are all right, and used 8,000, 10,000, 12,000 and 14,000 tokens. Then they differ only in their price, and dividing by the spread blows up even the smallest difference. The shortest answer gets 1.34 at effort 25, and 1.34 at effort 100 as well (calculated). The price would no longer matter. So only the average should be taken off, and that's what the report describes. V3.2's formula did the same ([V3.2 report, §3.1](https://arxiv.org/html/2512.02556v1#S3.SS1)).

### Why the price falls this way

Why does the price fall by a fixed share, and not by a fixed amount? The report gives a reason ([Appendix C](https://arxiv.org/html/2609.19969v1#A3)). Thinking has falling returns: the first thousand tokens help a lot, and the twentieth thousand hardly at all. The best length is where the gain from one more token equals its price.

Suppose that the gain shrinks by the same share with every thousand tokens. If the price also shrinks by the same share with every step in effort, then every step adds the same amount of thinking. Figure 24.2 shows this for the example.

![Figure 24.2. Two charts, calculated with example values. The left one shows what 1,000 more tokens of thinking are worth for one problem. A blue curve for the gain falls quickly at first and then ever more slowly. Four orange level lines show the price at effort 25, 50, 75 and 100, each lower than the one before. The curve crosses them at 4,000, 6,000, 8,000 and 10,000 tokens, which are equal steps. Those are the best lengths. The right chart plots best length against effort. The same four points form a straight blue line. A second, black line belongs to a problem where thinking pays for longer. It's straight as well, but steeper, from 10,000 to 22,000 tokens.](figures/24-2-effort-price.svg)

*Figure 24.2. Equal steps in effort give equal steps in length. Calculated, with example values.*

The line on the right is straight, so a user can guess what a number will do. It's steeper for a problem where thinking keeps paying for longer.

DeepSeek's tests fit this picture. From effort 25 to 100, answers grew from 4,600 to 11,400 tokens on AIME 2026, and from 29,100 to 86,100 on the harder MathArena Apex. Over all eight reasoning tests, answers became 2.0 to 3.1 times as long ([Appendix B.3](https://arxiv.org/html/2609.19969v1#A2.SS3)). In tasks with tools, the link is looser. Length still rises with effort, but success dips here and there on the way up ([Appendix B.2](https://arxiv.org/html/2609.19969v1#A2.SS2)).

Only a few levels are used in training, but the numbers between them work as well. The API's names are three points on the scale: low is 50, high is 75 and max is 100 ([Table 2](https://arxiv.org/html/2609.19969v1#S5.T2)).

### Many teachers, one student

The last stage turns the specialists into one model. V4 used more than ten teachers for this ([V4 report, §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)), and V4.1 more than 40 ([V4.1 report, §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4)). It works as in [chapter 23](23-learning-from-rewards.md#learning-from-a-teacher). The student writes, a teacher reads along, and at every token the student moves towards the teacher's probabilities. A maths question goes to the maths teacher, and a programming question to the programming teacher:

```text
loss = Σ wᵢ × KL(student ‖ teacher i)
```

The weight wᵢ says how much a teacher counts. A student learns fast this way, since it hears something about every token. In one test with small models, OPD matched the results of RL for a fraction of the cost ([Lu's introduction](https://thinkingmachines.ai/blog/on-policy-distillation)).

V3.2 did this part differently. Its specialists wrote examples for the student to imitate, and one more stage of RL on all areas mixed followed ([V3.2 report, §3](https://arxiv.org/html/2512.02556v1#S3)). V4 replaced the mixed RL with OPD ([V4 report, §5.1](https://arxiv.org/html/2606.19348v1#S5.SS1)). Its report says that mixed RL often costs some of the specialists' ability, and so does merging their parameters.

Three things make V4.1's version flexible:

- **Teachers can come from any stage.** The best model for one area may be older than the best for another.
- **Teachers can be built differently.** Their architecture may differ from the student's. The comparison only needs both to use the same list of tokens.
- **The mix can change during the run.** DeepSeek keeps testing the student. It then changes the share of each dataset, how many answers are in progress for it, and which teachers take part.

### One token or the whole list

There's a cheap way to compare a student with a teacher, and a thorough one. The cheap way asks both how likely they found the one token that the student wrote. GLM-5, another open model, does that ([GLM-5, §3.5](https://arxiv.org/html/2602.15763v2#S3.SS5)). The thorough way compares the probabilities of all 129,280 tokens in the vocabulary. DeepSeek has done that since V4.

Take [chapter 23's example](23-learning-from-rewards.md#learning-from-a-teacher) again. The teacher gives three tokens 50%, 49% and 1%, and the student gives them 34%, 33% and 33%. Figure 24.3 shows what each way tells the student.

![Figure 24.3. Two bar charts about the same position in an answer, with three possible tokens. On the left, the student is compared on the one token that it wrote. It writes token 1 in 34% of cases and then hears minus 0.39. It writes token 2 in 33% and hears minus 0.40. It writes token 3 in 33% and hears plus 3.50. The average is 0.89, but it never hears that number. On the right, all three tokens are compared together. They add minus 0.13, minus 0.13 and plus 1.15, which is always 0.89 in all, and almost all of it points at token 3.](figures/24-3-one-or-all.svg)

*Figure 24.3. One token against the whole list. Calculated.*

The whole list says 0.89 every time, and points at the third token. A single token says −0.39, −0.40 or +3.50, depending on chance. Its average is the same 0.89. But two times out of three, the student hears nothing about its real mistake. V4's report says that this makes training noisy and often unstable ([V4 report, §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS2)).

The thorough way has its own cost. A list of 129,280 numbers in BF16 takes 259 KB, for every token of every answer. V4's way out is to store something smaller ([V4 report, §5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS2)). A model works out its list from its last internal state, with one large table at the end. So DeepSeek stores the teacher's last state, and works out the list again when the student trains. In V4.1 that state has 5,120 numbers, which is 25 times smaller (calculated). The answers are also sorted by teacher, so only one teacher's table is in a GPU's memory at a time.

### What else is trained now

Several parts of the model get their final form only in this phase. They're trained as they will run:

| Part | What's new after the main run | Chapter |
|---|---|---|
| Global stores | They're rounded to FP4, and training simulates the rounding ([V4.1 report, §2.4.4](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS4)) | [11](11-fewer-bits.md) |
| Experts and index keys | They were rounded to FP4 here in V4 ([V4 report, §5.2.1](https://arxiv.org/html/2606.19348v1#S5.SS2.SSS1)) | [11](11-fewer-bits.md) |
| Later indexers | They search only a pool of blocks ([V4.1 report, §2.3.2](https://arxiv.org/html/2609.19969v1#S2.SS3.SSS2)) | [10](10-fewer-layers-that-store.md) |
| Decoder windows | Training simulates the replay of a shortened window ([V4.1 report, §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)) | [9](09-reading-with-half-the-network.md) |
| DSpark | It's trained alone first, with the rest frozen, and then alongside the model ([V4.1 report, §2.4.3](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS3)) | [28](28-dspark-drafting-ahead.md) |

The order makes sense. RL needs huge numbers of answers, and all of these parts make writing them cheaper.

One part is left alone, the biases that balance the experts. The released weights show it for V4's post-training, and for the training that led from September's version to 1214 ([chapter 30](30-what-changed-in-1214.md#how-far-the-weights-moved)).

## The blueprint page

Each value is marked as **reported** (DeepSeek states it), **in the code** (read from its released files) or **calculated** (worked out here).

### Settings

| Setting | Value | What it does | Status |
|---|---|---|---|
| `vocab_size` | 129280 | Probabilities compared at every token during OPD | In the code |
| `hidden_size` | 5120 | Numbers in a teacher's stored last state, if it's built like V4.1 | In the code |

### Values DeepSeek reports

| What | Value | Where |
|---|---|---|
| Stages | SFT, then RL, then on-policy distillation | V4.1 §5.1 |
| Method for RL | GRPO, for V4's specialists | V4 §5.1.1 |
| Groups | One question at one effort level, with only the average taken off | V4.1 §5.1.4 |
| Effort | Whole numbers from 1 to 100 | V4.1 §5.1.4 |
| Names in the API | Low 50, high 75, max 100 | V4.1 §5.1.4, Table 2 |
| Between RL runs | Merged checkpoints from different scaffolds or settings | V4.1 §5.1.2 |
| Teachers | More than 40, which may differ in stage and architecture | V4.1 §5.2.4 |
| Compared in OPD | The whole vocabulary | V4.1 §5.2.4 |
| Direction of the KL divergence | Reverse, on the student's own answers | V4 §5.1.2 |

### Order of steps

1. **Fine-tune** the base model on examples written in the format of [chapter 22](22-what-the-model-reads-and-writes.md).
2. **Prepare the running form.** Switch on FP4, the pool and the replay, and train DSpark alongside from now on.
3. **Train specialists** with GRPO, each with the questions and judges of its area.
4. **Teach effort** in the same runs, with one group for each question and level, and a price for length.
5. **Merge** runs with different scaffolds or settings, and start the next round from the result.
6. **Choose the teachers**: for each area the best model, from any stage.
7. **Distil** them into one student, on its own answers and with the whole vocabulary.
8. **Adjust** the mix and the teachers while the run goes on, as tests of the student suggest.

DeepSeek describes these steps, but not when exactly step 2 begins.

### Formulas

```text
score(j)     = result(j) − min(C_max, k(b) × tokens(j) / L_norm)
k(b)         = k₀ × exp(−(b − b_min) / τ)
τ            = λ × average gap between the effort levels used in training
advantage(j) = score(j) − average score in the group      one question, one effort level
best length  ≈ C − s × ln(k₀) + (s / τ) × (b − b_min)     s: how slowly the gain shrinks
loss of OPD  = Σ wᵢ × KL(student ‖ teacher i)             over the whole vocabulary
```

### Settings from open recipes

DeepSeek gives formulas without values, so these have to stand in. They come from comparable projects, and may differ from DeepSeek's own. For RL:

| | DeepSeek-R1-Zero | GLM-5 | Olmo 3 Think, 32B | Miles, for V4.1-Flash |
|---|---|---|---|---|
| Learning rate | 3 × 10⁻⁶ | Not given | 2 × 10⁻⁶ | 10⁻⁶ |
| Answers for each question | 16 | 32 | 8 | 8 |
| Questions in each step | 32 | Not clear | 128 | 16 |
| Clipping, down and up | 10, given for R1 | 0.2 and 0.28 | 0.2 and 0.272 | 0.2 and 0.28 |
| β, the price of distance | 0.001 | None | None | 0 |

*Reported in [R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1) and [§3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1), [GLM-5, §3.2](https://arxiv.org/html/2602.15763v2#S3.SS2), [Olmo 3, §4.4.1](https://arxiv.org/html/2512.13961v2#S4.SS4.SSS1) and [Table 49](https://arxiv.org/html/2512.13961v2#Ax2.T49), and [the Miles guide](https://miles.radixark.com/docs/models/deepseek/deepseek-v4-1-flash).*

Three of them let a probability rise a little further than it may fall. The idea comes from DAPO. With a limit of 0.2, a token at 1% can only reach 1.2% in one round, so rare ideas hardly get a chance ([DAPO, §3.1](https://arxiv.org/html/2503.14476v2#S3.SS1)).

The Miles guide is the closest to V4.1, since it trains V4.1-Flash itself, or 1214, on only 16 GPUs. It's a small example, with answers of up to 2,048 tokens. It also leaves out DSpark and pictures.

For SFT:

| | DeepSeek-R1 | Olmo 3 Think, 32B | T-Rex, on V4-Flash |
|---|---|---|---|
| Learning rate | From 5 × 10⁻⁵ to 5 × 10⁻⁶ | 10⁻⁴ and 5 × 10⁻⁵, merged | From 5 × 10⁻⁶ to 5 × 10⁻⁸ |
| Passes over the data | 2 to 3 | 2 | Not given |
| Longest example | 32,768 tokens | 32K | 8,192 tokens |

*Reported in [R1, Appendix B.4.2](https://arxiv.org/html/2501.12948v2#A2.SS4.SSS2), [Olmo 3, §4.2.2](https://arxiv.org/html/2512.13961v2#S4.SS2.SSS2) and [Table 47](https://arxiv.org/html/2512.13961v2#Ax2.T47), and [T-Rex, Table 19](https://arxiv.org/html/2607.20145v3#A3.T19).*

### Changed since V4

| | V4 | V4.1 |
|---|---|---|
| Effort | Three modes, with separate specialists | A number from 1 to 100 in one model |
| Teachers | More than 10 | More than 40, and they may be built differently |
| Between RL runs | Nothing reported | Merged checkpoints |
| Judging open answers | The model itself, with a rubric | Not reported |
| Algorithms | GRPO and OPD | The same |

## The reader's check

This check uses the price of length with the example values from above.

You need:

- the price of 10,000 tokens at effort b, which is 0.5 × exp(−(b − 25) / 50)
- two ways to answer: 2,000 tokens and right half of the time, or 10,000 tokens and right 80% of the time

1. How far has the price fallen at effort 75, and at effort 100?
2. At which effort do the two ways score the same?

Try it before reading on.

1. From 25 to 75 the effort rises by τ, so the price falls to 1/e, or 37%. That's 0.18. From 25 to 100 it rises by 1.5 τ, and exp(−1.5) is 22%, so the price is 0.11.
2. The longer way earns 0.3 more and uses 8,000 more tokens. They tie when 8,000 tokens cost 0.3, so when 10,000 cost 0.375. That's at 25 + 50 × ln(0.5 ÷ 0.375) = 39. Below 39 the model should think briefly, and above it at length.

**A second check.** What happens to that point if k₀ doubles? The price has to fall to half once more, which takes 50 × ln 2 = 35 further points of effort. The tie moves to 74. So k₀ moves the whole scale, and τ stretches it.

## What isn't public

- **The constants of the effort formula.** That covers k₀, λ, C_max, L_norm, the levels used in training, and the number of answers at each. Appendix C also mentions a normalisation inside the groups, without details.
- **The settings of SFT and RL.** Neither report gives the examples used, learning rates, group sizes, clipping, number of steps or computing time.
- **The teachers.** It's not known which areas they cover, which stage each comes from, how much each counts, or what the student starts from.
- **The merging.** The formula, the number of runs at a time and the number of rounds are missing.
- **The judges of open answers.** V4.1's report doesn't mention any. V4's gives the idea, but no rubric and no scale.

## Next

[Chapter 25](25-training-agents-at-scale.md) turns to the part that DeepSeek credits with nearly all of the gains: the tasks. It shows how they're made, where they run, and how training goes on while the slowest ones finish.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §2.3.2, §2.4.3, §2.4.4, §3.2.2, §5.1, §5.1.1, §5.1.2, §5.1.4, §5.2.4, Appendix B.2, Appendix B.3, Appendix C, Table 2 | The three stages, merging, effort and the final distillation | `deepseek2026v41` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.1, §5.1.1, §5.1.2, §5.2.1, §5.2.2 | Specialists, the model as judge, and distillation from the whole vocabulary | `deepseek2026v4` |
| [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556), §3, §3.1 | The areas, and the recipe that came before | `deepseek2025v32` |
| [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), §2.1, §3.2.1, Appendix B.4.2 | Comparable settings for SFT and RL | `deepseek2025r1` |
| [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495), §3.1, §4 | How a judge that reasons works | `liu2025grm` |
| [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763), §3.2, §3.5 | Comparable settings, and distillation from one token | `zeng2026glm5` |
| [Olmo 3](https://arxiv.org/abs/2512.13961), §4.2.2, §4.4.1, Table 47, Table 49 | Comparable settings, and an average of two runs | `olmo2025olmo3` |
| [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476), §3.1 | Clipping that leaves more room to rise | `yu2025dapo` |
| [DeepSeek-V4.1 Flash (Miles documentation)](https://miles.radixark.com/docs/models/deepseek/deepseek-v4-1-flash) | A working RL setup for V4.1-Flash | `radixark2026miles` |
| [SLAI T-Rex: Full-Parameter Post-training of the DeepSeek-V4 Family on Ascend SuperPOD](https://arxiv.org/abs/2607.20145), Table 19 | SFT settings for V4-Flash | `li2026trex` |
| [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) | What on-policy distillation costs next to RL | `lu2025opd` |
