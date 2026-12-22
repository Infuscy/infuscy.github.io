# 23. Learning from rewards

*Part V, Post-training. First draft, 21 December 2026. [The outline](../outline.md) has a longer summary of every chapter.*

[Chapter 22](22-what-the-model-reads-and-writes.md) showed how a chat is written down. A model that has only read text doesn't use that format well. It continues the text where it should answer. This chapter explains how a model learns to answer: first from examples, then from scores, and last from other models. V4.1's training after the main run has the same three stages, so [chapter 24](24-post-training-v41.md) builds on all of them.

**Can you skip this chapter?** Yes, if you can answer these three questions:

1. Four answers to one question score 1, 0, 0 and 0. Which way does GRPO push each of them, and how hard? ([GRPO](#grpo-compare-answers-to-the-same-question))
2. Why does PPO stop pushing a token once its probability has moved by about a fifth? ([PPO](#ppo-small-steps))
3. When a model learns from a teacher, what changes if the student writes the text and not the teacher? ([Learning from a teacher](#learning-from-a-teacher))

## The problem

Give a base model the line *What is the capital of France?* It may well continue with a question about Spain, because on the web such questions often stand in lists. The model knows the answer. What it lacks is the habit of giving it.

There are two ways to teach a habit. One is to show good answers. That takes someone who can write them, and for a hard proof or a large program few people can. The other is to let the model try, and to score what it writes. That's often much easier. A program can compare a result with the right one, or run tests on code, without knowing how to solve the task.

But a score is a poor teacher in two ways:

- **It comes once, at the end.** An answer can be thousands of tokens long, and one number doesn't say which of them were good.
- **It comes from outside.** Training follows slopes, as [chapter 2](02-networks-that-learn.md) explains. A program that checks answers has no slope that leads back into the model.

So how can one number, from a program that knows nothing about the model, improve billions of parameters?

## How it works

This section begins with examples. It then builds up learning from scores piece by piece, until it reaches GRPO, the method behind DeepSeek-R1 and V4 ([V4 report, §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1.SSS1)). Figure 23.1 shows one round of GRPO, and the parts after it explain why each step is there. The last two parts look at what R1 showed, and at learning from a teacher.

![Figure 23.1. Four steps from left to right, for the question what 17 times 24 is. Step 1, write: the model gives four answers, 408, 398, 364 and 238. Step 2, score: a program checks them, and only 408 gets a 1, the others get 0. Step 3, compare: each score is measured against the group's average of 0.25 and divided by the group's spread. The right answer gets an advantage of plus 1.73, shown as a long bar to the right. Each wrong one gets minus 0.58, a short bar to the left. Step 4, push: every token of the right answer becomes more likely, and every token of a wrong answer a little less likely. An arrow leads back to the start, where the changed model gets a new question.](figures/23-1-one-grpo-round.svg)

*Figure 23.1. One round of GRPO: write, score, compare, push.*

### Learning from examples

**Supervised fine-tuning**, or SFT, is ordinary training on special texts: chats with answers worth imitating. One thing is different. Only the tokens that the model should write count towards the loss. The question is read, but the model isn't trained to predict it ([Lambert's book](https://rlhfbook.com/c/04-instruction-tuning)). In the chat of [chapter 22's check](22-what-the-model-reads-and-writes.md#the-readers-check), 18 of the 40 tokens count: the two answers and their closing marks (calculated).

SFT is short. For R1, DeepSeek went through its examples two or three times, with a learning rate that fell from 5 × 10⁻⁵ to 5 × 10⁻⁶ ([R1, Appendix B.4.2](https://arxiv.org/html/2501.12948v2#A2.SS4.SSS2)). It also takes little data. For InstructGPT, in 2022, people wrote answers to about 13,000 prompts ([InstructGPT, §3.2](https://arxiv.org/html/2203.02155v1#S3.SS2)). Together with the scores explained below, that changed a lot. People preferred the answers of a model with 1.3 billion parameters to those of GPT-3, which has 175 billion ([§1](https://arxiv.org/html/2203.02155v1#S1)).

The limits are those of imitation. The model can't become better than its examples. It also never finds out where its own mistakes lead, because every text it learns from is somebody else's.

### Learning from a score

Learning from scores is called **reinforcement learning**, or RL. The field has its own words for familiar things. The model is the **policy**, because it decides what to do next. The score is the **reward**.

The idea is simple. Let the model write an answer, and score it. Then make every token of a good answer a little more likely, and every token of a bad one a little less likely:

```text
push on a token = score × slope of the log of its probability
```

This solves the second half of the problem. A token's probability comes from the model, so it has a slope. The score is only a number in front of that slope. It can come from a program, a person or another model.

The slope has a simple form. [Chapter 3](03-predicting-the-next-token.md) explains how the model gives every token a number, its logit, and how all logits together become probabilities. Say the chosen token had a probability of 0.2. The push raises its logit in proportion to 1 − 0.2 = 0.8. It lowers every other token's logit in proportion to that token's own probability. So a surprising token that turns out well is pushed hard, and one that the model was sure of anyway is hardly pushed at all.

The first half looks unsolved. Every token of an answer gets the same push, whether it helped or not. The numbers take care of this. Over thousands of answers, a token that helps stands in good answers more often than in bad ones, so its pushes add up. A token that makes no difference is pushed up about as often as down.

### Better than what?

Say a right answer scores 6 and a wrong one 5. Every score is positive, so every answer is pushed up, the wrong ones almost as hard. Probabilities always add up to 1, so if all answers were pushed equally, nothing would change. On average the right answer still gains, because its push is a little harder. But a round has only a few answers, and chance decides which ones. Whatever the model happens to write most is pushed most, right or wrong.

The cure is to compare. Before pushing, take the average score off each score. What's left is the **advantage**. An answer better than the average is pushed up, and a worse one is pushed down. The number taken off is called the **baseline**. It doesn't change where the pushes lead on average. It only takes out much of the chance ([Lambert's book](https://rlhfbook.com/c/06-policy-gradients)).

Figure 23.2 shows how much this matters. Its model is tiny. It has only four possible answers, and the right one starts with a probability of 10%. In each round it writes 16 answers. With the average taken off, all 400 simulated runs end with the right answer above 90%. With the plain scores, it ends below 50% in 129 of the 400.

![Figure 23.2. Two line charts of a simulation, with 40 of 400 runs in each. The horizontal axis counts 60 rounds, and the vertical axis shows the chance that a tiny model with four possible answers gives the right one. All runs start at 10%. On the left, answers are pushed by their plain scores, 6 if right and 5 if wrong. The lines jump up and down and spread out. Many rise to the top, but 129 of all 400 runs end below 50%, some of them near zero. On the right, the average of the group is taken off each score first. The lines stay close together, rise steadily, and all 400 runs end above 90%.](figures/23-2-baseline.svg)

*Figure 23.2. The same tiny model and the same scores, without a baseline and with one. Simulated.*

### Where scores come from

There are three kinds of judge:

- **A program**, where a right answer can be recognised. R1's rule for maths was 1 if the result matches the known one, and 0 if not ([R1, Appendix B.3.1](https://arxiv.org/html/2501.12948v2#A2.SS3.SSS1)).
- **A reward model**, where it takes judgement. People compare several answers to the same question. A second model learns to predict which one they'd prefer, and its prediction is the score ([InstructGPT, §3.5](https://arxiv.org/html/2203.02155v1#S3.SS5)).
- **A model that reasons before it scores.** It writes its judgement first and can follow a list of criteria. [Chapter 24](24-post-training-v41.md) shows how V4 trains one.

A reward model learns from choices, and not from marks out of ten. The difference between the scores of two answers stands for the chance that people prefer the first:

```text
chance that A is preferred = sigmoid(score of A − score of B)
```

The sigmoid turns any number into one between 0 and 1. If A scores one point more than B, the chance is 73%. Training moves the scores until these chances fit the choices people made.

Every judge can be fooled, because training finds whatever scores well, and not what was meant. This is known as **reward hacking**. DeepSeek met it while training R1 with a reward model for helpfulness. The reward kept rising while the model got worse at programming contests ([R1, Appendix B.5](https://arxiv.org/html/2501.12948v2#A2.SS5)).

### PPO: small steps

Writing answers is slow, since it goes one token at a time. So each batch of answers should serve for more than one step of training. But after the first step the model has changed, and the answers were written by its older self. The push needs a correction, the **ratio** between a token's probability now and its probability when it was written.

**Proximal Policy Optimization**, or PPO, puts a limit on this ratio ([PPO](https://arxiv.org/abs/1707.06347)). Once it leaves a band around 1, usually from 0.8 to 1.2, the token isn't pushed any further in that direction ([Lambert's book](https://rlhfbook.com/c/06-policy-gradients)). This is called **clipping**. The reason is that the advantage was measured with the older model. The further the new one moves away, the less that measurement is worth.

PPO as used for language models has two more parts:

- **A critic.** This second network reads an unfinished answer and predicts its final score, which serves as a baseline for every token. It's usually about as large as the model itself, so it costs a lot of memory and time ([GRPO paper, §4.1.1](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)). Its job is also hard. In a long chain of thought, the model may still take back what it has just written ([R1, Appendix A.3](https://arxiv.org/html/2501.12948v2#A1.SS3)).
- **A leash.** Training also measures how far the model has moved from a fixed earlier version of itself, the **reference**, and charges for the distance. That keeps the model from forgetting how to write while it chases the score.

### GRPO: compare answers to the same question

**Group Relative Policy Optimization**, or GRPO, was published by DeepSeek in 2024. It has no critic. For each question, the model writes a whole group of answers, and the group's own average is the baseline:

```text
advantage = (score − average of the group) / spread of the group
```

The spread is the standard deviation, the usual measure of how far values lie from their average. Every token of an answer gets the same advantage ([GRPO paper, §4.1.2](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS2)). In Figure 23.1, one right answer out of four gets 1.73, and each wrong one −0.58.

The formula has three effects worth knowing:

- **Only mixed groups teach.** If all answers are right, or all are wrong, every score equals the average and nothing is pushed. So the questions must be neither too easy nor too hard for the model as it is now.
- **Rare results count most.** If one answer in 16 is right, its advantage is 3.87 and each wrong one's is −0.26 (calculated).
- **No second network has to be kept or trained.** That was the point of the change.

Clipping stays, and so does the leash. For every token, the goal is then:

```text
ratio = probability now / probability when written
gain  = the smaller of  ratio × advantage  and  clipped ratio × advantage
goal  = average gain − β × distance from the reference
```

The clipped ratio is kept between 1 − ε and 1 + ε. The last part of this section explains how the [distance](#learning-from-a-teacher) is measured. R1-Zero replaced its reference with the current model every 400 steps. DeepSeek has published these settings:

| | DeepSeekMath, 7B | R1-Zero, 671B |
|---|---|---|
| Answers for each question | 64 | 16 |
| Questions in each step | 16 | 32 |
| Longest answer, in tokens | 1,024 | 32,768, later 65,536 |
| Learning rate | 10⁻⁶ | 3 × 10⁻⁶ |
| β, the price of distance | 0.04 | 0.001 |

*Reported in the [GRPO paper, §4.2](https://arxiv.org/html/2402.03300v3#S4.SS2), and [R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1). The 16 questions are calculated, from a batch of 1,024 answers.*

For R1, ε was 10 ([R1, §3.2.1](https://arxiv.org/html/2501.12948v2#S3.SS2.SSS1)), which is a very loose limit. A token may become eleven times more likely before its push stops. A falling probability has no limit at all, because 1 − 10 is below zero and a ratio never is.

### How a round runs

Each round asks two different jobs of the same GPUs. First the model writes, one token at a time, as it would for users. Then it learns, as in the main run. In between, the judges do their work.

For R1, DeepSeek split a round into four modules ([R1, Appendix B.1](https://arxiv.org/html/2501.12948v2#A2.SS1)):

1. **Write.** Many copies of the model answer the questions, with fast software made for serving.
2. **Judge with models.** The reward model scores the answers, and the reference gives its probabilities.
3. **Judge with rules.** Programs compare results and run tests. This needs no GPU but takes time, so it runs alongside the first two.
4. **Learn.** The model takes its training steps.

After each job that needs a GPU, the models it used leave the GPU's memory to make room for the next. All the while, short answers wait for the longest one in the batch. For answers that take minutes that's bearable. For tasks that take hours it isn't, which is the subject of [chapter 25](25-training-agents-at-scale.md).

### What DeepSeek-R1 showed

In January 2025, DeepSeek applied GRPO to a large model without giving it any examples first. R1-Zero started from the base model of DeepSeek-V3. It had two rules: the result must be right, and the thinking must stand between `<think>` and `</think>` ([R1, §2.2](https://arxiv.org/html/2501.12948v2#S2.SS2)). It needed no written solutions, only questions whose results can be checked.

On AIME 2024, a set of hard maths problems, its success rate rose from 15.6% to 77.9%. Its answers grew longer by themselves. It began to check its steps, and to go back when something didn't fit. Nobody had shown it how to do that. In DeepSeek's words, "we simply provide it with the right incentives" ([R1, §2.3](https://arxiv.org/html/2501.12948v2#S2.SS3)).

R1-Zero was hard to read, though, and it mixed languages. So R1 itself was trained in four stages that use both ways of learning ([R1, §3](https://arxiv.org/html/2501.12948v2#S3)):

1. SFT on thousands of examples of readable thinking.
2. RL on about 80,000 questions in maths, code, science and logic.
3. SFT on about 800,000 samples. Most of them came from the model itself, which wrote several answers to each question. Only the right ones were kept, which is called **rejection sampling**.
4. RL again, now also on 66,000 general questions, with reward models as judges.

This was cheap next to the base model. R1-Zero and R1 took 147,000 GPU hours together ([R1, Appendix B.4.4](https://arxiv.org/html/2501.12948v2#A2.SS4.SSS4)). DeepSeek-V3 had taken 2.788 million ([V3 report, §1](https://arxiv.org/html/2412.19437v2#S1)).

### Learning from a teacher

A strong model can teach another one. This is called **distillation**. In its simplest form it's SFT: the teacher writes the answers, and the student imitates them. That works well. A model with 32 billion parameters that learned from R1's answers solved 72.6% of AIME 2024. The same model with its own RL instead reached 47.0% ([R1, Appendix F.1](https://arxiv.org/html/2501.12948v2#A6.SS1)).

But this is imitation again, with the old weakness. The student practises on the teacher's texts, and never in the places where its own mistakes lead. **On-policy distillation** swaps the roles. The student writes, and the teacher reads along. For every token, the teacher says which probabilities it would have given. So the student gets feedback on its own writing, as in RL, but on every token ([Lu's introduction](https://thinkingmachines.ai/blog/on-policy-distillation)):

| | Who writes | Feedback |
|---|---|---|
| SFT on a teacher's answers | The teacher | On every token |
| RL | The student | One score for the whole answer |
| On-policy distillation | The student | On every token |

What's compared are two lists of probabilities, the student's and the teacher's. The usual measure of the difference is the **KL divergence**. It's zero when both agree. It can be taken in two directions, and they teach different things:

- **Forward** follows what the teacher would write, and charges the student for giving too little probability to any of it. So the student spreads out to cover everything, and ends up with poor answers in between.
- **Reverse** follows what the student writes, and charges it for anything the teacher would hardly write. So the student can pick one good way and leave out the rest.

```text
forward = average over the teacher's tokens of log(teacher's / student's probability)
reverse = average over the student's tokens of log(student's / teacher's probability)
```

The two can disagree about which student is better. Take a teacher that uses two tokens about equally and avoids a third:

| | Token 1 | Token 2 | Token 3 | Forward | Reverse |
|---|---|---|---|---|---|
| Teacher | 50% | 49% | 1% | | |
| Student A picks one | 98% | 1% | 1% | 1.57 | 0.62 |
| Student B spreads out | 34% | 33% | 33% | 0.35 | 0.89 |

*Calculated. A smaller number means closer to the teacher.*

Forward prefers B, although a third of its tokens are ones the teacher avoids. Reverse prefers A, which does one of the two right things and nothing else.

Figure 23.3 shows the same for whole answers. The teacher has two good ways to answer, and the student has room for only one. In the forward case, 30% of the student's answers are ones the teacher would hardly ever give. In the reverse case, 2% are (calculated).

![Figure 23.3. Two panels with the same grey teacher curve, which has two humps, the left one a little larger. They stand for two good ways to answer. In each panel a blue curve with a single hump shows the student. On the left, the student learned by the forward direction, which charges it for what it leaves out. Its hump is low and wide, covers both good ways, and has its peak over the gap between them, marked as poor answers in between. On the right, it learned by the reverse direction, which charges it for what it adds. Its hump sits almost exactly on the teacher's larger one and leaves out the other, marked as one good way, done well.](figures/23-3-forward-and-reverse.svg)

*Figure 23.3. What a simple student learns from a richer teacher, in each direction.*

On-policy distillation takes the reverse direction, since it begins with the student's own text ([MiniLLM, §2.1](https://arxiv.org/html/2306.08543v6#S2.SS1)).

There's more to all of this than one chapter can hold. [Raschka's book](https://www.manning.com/books/build-a-reasoning-model-from-scratch) builds GRPO and distillation step by step in code. Lambert's also covers methods that learn from pairs of answers directly, with neither a reward model nor RL ([direct alignment](https://rlhfbook.com/c/08-direct-alignment)).

## Where V4.1 uses this

The report says it adds no new algorithm to those in this chapter. It credits nearly all gains to more, better and more varied tasks ([V4.1 report, §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)).

| Idea | In V4.1 | Chapter |
|---|---|---|
| SFT | The first stage after the main run | [24](24-post-training-v41.md) |
| Groups of answers | A group shares one question and one effort level | [24](24-post-training-v41.md) |
| Judges | Programs that check results, and models that reason before they score | [24](24-post-training-v41.md) |
| RL on long tasks | Answers that call tools, run in millions of sandboxes | [25](25-training-agents-at-scale.md) |
| On-policy distillation | The last stage, with more than 40 teachers and one student | [24](24-post-training-v41.md) |

## The reader's check

This check works out one round of GRPO by hand.

You need:

- one question with four answers, which score 1, 0, 0 and 0
- a token of the first answer, with a probability of 0.20 when it was written and 0.23 now
- PPO's usual band, from 0.8 to 1.2

1. Work out the group's average and spread, then the advantage of each answer.
2. Is the token still pushed up?

Try it before reading on.

1. The average is 0.25. One score lies 0.75 above it and three lie 0.25 below, so the spread is √((0.75² + 3 × 0.25²) ÷ 4) = 0.433. The right answer's advantage is 0.75 ÷ 0.433 = 1.73. Each wrong one's is −0.25 ÷ 0.433 = −0.58. Together they add up to 0.
2. The ratio is 0.23 ÷ 0.20 = 1.15. That's inside the band, so the token is still pushed up. The push ends at 1.2, when the probability reaches 0.24.

**A second check.** R1-Zero used 32 questions in each step, with 16 answers each, for 10,400 steps ([R1, §2.1](https://arxiv.org/html/2501.12948v2#S2.SS1)). How many answers is that? A step has 32 × 16 = 512, the batch size DeepSeek reports, and the whole run has 5.3 million. The run took 512 GPUs for about 198 hours ([R1, Appendix B.4.4](https://arxiv.org/html/2501.12948v2#A2.SS4.SSS4)). That's 69 seconds on one GPU for each answer, with the writing, scoring and learning all included.

## Next

[Chapter 24](24-post-training-v41.md) puts these pieces together. It follows V4.1 through SFT, RL and distillation, and shows how one number teaches the model to think more or less.

## Sources

Keys refer to [the catalogue](../sources/catalogue.md) and [references.bib](../sources/references.bib).

| Source | Used for | Key |
|---|---|---|
| [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), §4.1.1, §4.1.2, §4.2 | GRPO, and its first settings | `shao2024grpo` |
| [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), §2.1, §2.2, §2.3, §3, §3.2.1, Appendix A.3, Appendix B.1, Appendix B.3.1, Appendix B.4.2, Appendix B.4.4, Appendix B.5, Appendix F.1 | R1-Zero, R1's four stages, its settings, costs and failures | `deepseek2025r1` |
| [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), §1, §3.2, §3.5 | SFT and reward models from people's choices | `ouyang2022instructgpt` |
| [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | Clipping | `schulman2017ppo` |
| [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543), §2.1 | Why the reverse direction suits text | `gu2023minillm` |
| [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) | On-policy distillation, explained | `lu2025opd` |
| [Reinforcement Learning from Human Feedback](https://rlhfbook.com/) | Masking, baselines and PPO's usual band | `lambert2026rlhf` |
| [Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch) | GRPO and distillation in code | `raschka2026reasoning` |
| [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), §1 | The cost of the model under R1 | `deepseek2024v3` |
| [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348), §5.1.1 | GRPO as V4's method | `deepseek2026v4` |
| [DeepSeek-V4.1 report](https://arxiv.org/abs/2609.19969), §5.1 | The stages V4.1 uses | `deepseek2026v41` |
